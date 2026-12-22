use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use rinex::prelude::*;
use polars::prelude::*;
use std::path::Path;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use flate2::read::GzDecoder;

/// Constant offset between J1900 (hifitime default) and Unix Epoch (1970) in microseconds,
/// including the 19s constant offset between TAI and GPST.
/// This ensures RINEX epochs align with the "round" 00/30s grid in Polars/Unix time.
const UNIX_GPST_OFFSET_MICROS: i64 = 2_208_988_819_000_000;

const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Rewrite a CRINEX date's month as rinex 0.24 expects it ("Jan"): some writers use
/// "22-01-26 00:00" (RNX2CRX builds) or "22-JAN-26 00:05:27" (Alloy firmware), which
/// fail the whole file with "datime parsing". Returns None when the line needs no change.
fn _fix_crinex_date(line: &[u8]) -> Option<Vec<u8>> {
    let field = std::str::from_utf8(line.get(40..60)?).ok()?;
    let mut parts = field.trim().splitn(3, '-');
    let (day, month, rest) = (parts.next()?, parts.next()?, parts.next()?);
    let index = match month.parse::<usize>() {
        Ok(n) => n.checked_sub(1)?,
        Err(_) => MONTHS.iter().position(|m| m.eq_ignore_ascii_case(month))?,
    };
    let name = MONTHS.get(index)?;
    if *name == month {
        return None;
    }
    let fixed = format!("{:<20}", format!("{day}-{name}-{rest}"));
    if fixed.len() != 20 {
        return None; // would push the label off column 61
    }
    Some([&line[..40], fixed.as_bytes(), &line[60..]].concat())
}

/// Decompress Unix `compress` (.Z, LZW) data, following Mark Adler's unlzw.
fn _unlzw(data: &[u8]) -> Result<Vec<u8>, String> {
    let err = |msg: &str| Err(format!("invalid .Z data: {msg}"));
    if data.len() < 3 || data[0] != 0x1f || data[1] != 0x9d {
        return err("bad magic");
    }
    let block_mode = data[2] & 0x80 != 0;
    let mut max_bits = (data[2] & 0x1f) as u32;
    if !(9..=16).contains(&max_bits) {
        return err("bad max code size");
    }
    if max_bits == 9 {
        max_bits = 10; // compress treats 9 as 10
    }
    let mut prefix = vec![0u16; 1 << 16];
    let mut suffix = vec![0u8; 1 << 16];
    let mut stack = Vec::new();
    let mut out = Vec::with_capacity(data.len() * 4);
    let (mut bits, mut mask, mut end) = (9u32, 0x1ffu32, if block_mode { 256u32 } else { 255 });
    let (mut buf, mut left, mut next, mut mark) = (0u32, 0u32, 3usize, 3usize);
    let (mut prev, mut last): (Option<u32>, u8) = (None, 0);
    // Codes come in groups of 8; a code-size change skips the rest of the group
    let flush = |next: usize, mark: usize, bits: u32| next + (bits as usize - (next - mark) % bits as usize) % bits as usize;
    loop {
        if end >= mask && bits < max_bits {
            next = flush(next, mark, bits);
            (buf, left, mark) = (0, 0, next);
            bits += 1;
            mask = (mask << 1) | 1;
        }
        while left < bits {
            match data.get(next) {
                Some(&b) => buf |= (b as u32) << left,
                None => return Ok(out),
            }
            next += 1;
            left += 8;
        }
        let code = buf & mask;
        buf >>= bits;
        left -= bits;
        if code == 256 && block_mode {
            next = flush(next, mark, bits);
            (buf, left, mark) = (0, 0, next);
            (bits, mask, end, prev) = (9, 0x1ff, 256, None);
            continue;
        }
        let Some(p) = prev else {
            if code > 255 {
                return err("first code is not a literal");
            }
            last = code as u8;
            out.push(last);
            prev = Some(code);
            continue;
        };
        let mut c = code;
        if c > end {
            if c != end + 1 {
                return err("code out of range");
            }
            stack.push(last); // KwKwK: string is prev + its own first byte
            c = p;
        }
        while c >= 256 {
            stack.push(suffix[c as usize]);
            c = prefix[c as usize] as u32;
        }
        last = c as u8;
        out.push(last);
        out.extend(stack.drain(..).rev());
        if end < mask {
            end += 1;
            prefix[end as usize] = p as u16;
            suffix[end as usize] = last;
        }
        prev = Some(code);
    }
}

/// Decompress a .Z file; used by the Python side to read RINEX headers.
#[pyfunction]
fn _decompress_z<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let data = std::fs::read(path)?;
    let out = _unlzw(&data).map_err(PyErr::new::<pyo3::exceptions::PyIOError, _>)?;
    Ok(pyo3::types::PyBytes::new(py, &out))
}

/// Parse a RINEX stream after cleaning two header lines that rinex 0.24 cannot handle,
/// neither of which pytecgg uses:
/// - LEAP SECONDS is dropped: short lines (e.g. "    18  2326     7") panic the parser
///   (nav leap seconds come from read_rinex_nav_header);
/// - a numeric-month CRINEX PROG / DATE is rewritten (see _fix_crinex_date).
fn _parse_reader<R: Read>(reader: R) -> Result<Rinex, ParsingError> {
    let mut reader = BufReader::new(reader);
    let mut header = Vec::new();
    let mut line = Vec::new();
    while reader.read_until(b'\n', &mut line)? > 0 {
        let label = line.get(60..).unwrap_or_default();
        let end = label.starts_with(b"END OF HEADER");
        if label.starts_with(b"LEAP SECONDS") {
            // dropped
        } else if let Some(fixed) = label
            .starts_with(b"CRINEX PROG / DATE")
            .then(|| _fix_crinex_date(&line))
            .flatten()
        {
            header.extend_from_slice(&fixed);
        } else {
            header.extend_from_slice(&line);
        }
        line.clear();
        if end {
            break;
        }
    }
    Rinex::parse(&mut BufReader::new(Cursor::new(header).chain(reader)))
}

/// Helper function to read a RINEX file (regular, Hatanaka, .gz or .Z)
fn _parse_file<P: AsRef<Path>>(path: P) -> Result<Rinex, String> {
    let path = path.as_ref();
    // A crate panic would surface as a BaseException that `except Exception` misses
    std::panic::catch_unwind(|| {
        // 1. Try with gzip, if file has .gz extension
        if path.extension().map_or(false, |ext| ext == "gz") {
            if let Ok(rinex) = _parse_reader(GzDecoder::new(File::open(path)?)) {
                return Ok(rinex);
            }
            // If gzip fails, continue to try regular parsing
        }
        if path.extension().map_or(false, |ext| ext == "Z") {
            let data = _unlzw(&std::fs::read(path)?)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
            return _parse_reader(Cursor::new(data));
        }

        // 2. Try regular file parsing (works for both .rnx and .crx)
        _parse_reader(File::open(path)?)
    })
    .map_err(|_| "the rinex crate panicked while parsing this file".to_string())?
    .map_err(|e| e.to_string())
}


/// Parses a RINEX observation file and returns the extracted observation data as a DataFrame
///
/// Parameters:
///     path (str): Path to the RINEX observation file
///
/// Returns:
///     tuple:
///         - PyDataFrame: A DataFrame with columns 'epoch', 'sv', 'observable', 'value'
///         - tuple[float, float, float]: Receiver's position in ECEF coordinates (in meters)
///         - str: RINEX version
#[pyfunction]
#[pyo3(text_signature = "(path, /)")]
fn read_rinex_obs(path: &str) -> PyResult<(PyDataFrame, (f64, f64, f64), String)> {
    let path = Path::new(path);
    
    if !path.exists() {
        return Err(PyErr::new::<pyo3::exceptions::PyFileNotFoundError, _>(
            format!("File not found: {}", path.display())
        ));
    }

    let rinex = _parse_file(path)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(
            format!("RINEX parsing error: {}", e)
        ))?;

    if !rinex.is_observation_rinex() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Not an OBS file"));
    }

    let (x, y, z) = rinex.header.rx_position.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
    let version = rinex.header.version.to_string();

    let (epochs, prns, codes, values) = match &rinex.record {
        Record::ObsRecord(obs_data) => {
            let n: usize = obs_data.values().map(|o| o.signals.len()).sum();
            let mut epochs = Vec::with_capacity(n);
            let mut prns = StringChunkedBuilder::new("sv".into(), n);
            let mut codes = StringChunkedBuilder::new("observable".into(), n);
            let mut values = Vec::with_capacity(n);
            // Each satellite and observable name is written once and then reused
            let mut sv_names = HashMap::new();
            let mut code_names = HashMap::new();

            for (obs_key, observations) in obs_data.iter() {
                // Bypass UTC leap second adjustments to preserve original GPST grid.
                let total_micros = (obs_key.epoch.to_duration_since_j1900().to_seconds() * 1_000_000.0) as i64;
                let ts = total_micros - UNIX_GPST_OFFSET_MICROS;

                for signal in &observations.signals {
                    epochs.push(ts);
                    // {:x} is always "S23"-style; Display names SBAS vehicles ("ASTRA-5B")
                    prns.append_value(
                        sv_names.entry(signal.sv).or_insert_with(|| format!("{:x}", signal.sv)).as_str(),
                    );
                    codes.append_value(
                        code_names
                            .entry(&signal.observable)
                            .or_insert_with(|| signal.observable.to_string())
                            .as_str(),
                    );
                    values.push(signal.value);
                }
            }
            (epochs, prns.finish(), codes.finish(), values)
        },
        _ => return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("No obs data")),
    };

    let epoch_series = Series::new("epoch".into(), epochs)
        .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

    let df = DataFrame::new(vec![
        epoch_series.into(),
        prns.into_series().into(),
        codes.into_series().into(),
        Series::new("value".into(), values).into(),
    ])
    .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

    Ok((PyDataFrame(df), (x, y, z), version))
}


/// Parses a RINEX navigation file and returns a dictionary of DataFrames,
/// one per GNSS constellation
///
/// Parameters:
///     path (str): Path to the RINEX navigation file
///
/// Returns:
///     dict[str, PyDataFrame]: A dictionary where keys are GNSS constellation names
///     (e.g., "GPS", "Galileo") and values are DataFrames containing navigation parameters
#[pyfunction]
#[pyo3(text_signature = "(path, /)")]
fn read_rinex_nav(path: &str) -> PyResult<BTreeMap<String, PyDataFrame>> {
    let path_obj = Path::new(path);
    let rinex = _parse_file(path_obj).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(format!("{}", e)))?;

    let mut storage: BTreeMap<String, BTreeMap<String, Vec<Option<f64>>>> = BTreeMap::new();
    let mut constellation_times: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut constellation_svs: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (nav_key, ephemeris) in rinex.nav_ephemeris_frames_iter() {
        let constel = match nav_key.sv.constellation {
            Constellation::GPS => "GPS",
            Constellation::Glonass => "GLONASS",
            Constellation::Galileo => "GALILEO",
            Constellation::BeiDou => "BEIDOU",
            Constellation::QZSS => "QZSS",
            // Constellation::IRNSS => "IRNSS",
            // Constellation::SBAS => "SBAS",
            // _ => "OTHER", // Uncomment to include other constellations
            _ => continue, // Skip unsupported constellations
        }.to_string();
        
        let (y, m, d, hh, mm, ss, ns) = nav_key.epoch.to_gregorian(nav_key.epoch.time_scale);
        let forced_epoch = Epoch::from_gregorian(y, m, d, hh, mm, ss, ns, TimeScale::GPST);
        let total_micros = (forced_epoch.to_duration_since_j1900().to_seconds() * 1_000_000.0) as i64;
        let ts = total_micros - UNIX_GPST_OFFSET_MICROS;

        let times = constellation_times.entry(constel.clone()).or_default();
        times.push(ts);
        let current_len = times.len();
        constellation_svs.entry(constel.clone()).or_default().push(nav_key.sv.prn.to_string());

        let params_map = storage.entry(constel.clone()).or_default();
        // A column first seen at this record starts with nulls for all earlier records
        let mut push = |key: String, value: f64| {
            params_map.entry(key).or_insert_with(|| vec![None; current_len - 1]).push(Some(value));
        };

        push("clock_bias".into(), ephemeris.clock_bias);
        push("clock_drift".into(), ephemeris.clock_drift);
        push("clock_drift_rate".into(), ephemeris.clock_drift_rate);

        for (key, value) in &ephemeris.orbits {
            push(key.to_string(), value.as_f64());
        }

        for vec in params_map.values_mut() {
            if vec.len() < current_len {
                vec.push(None);
            }
        }
    }

    let mut result = BTreeMap::new();
    for (constel, columns) in storage {
        let times = constellation_times.remove(&constel).unwrap();
        let svs = constellation_svs.remove(&constel).unwrap();

        let epoch_series = Series::new("epoch".into(), times)
            .cast(&DataType::Datetime(TimeUnit::Microseconds, None))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        
        let mut df = DataFrame::new(vec![
            epoch_series.into(),
            Series::new("sv".into(), svs).into(),
        ]).map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;

        for (name, values) in columns {
            let mut final_values = values;
            while final_values.len() < df.height() {
                final_values.push(None);
            }
            let s = Series::new(name.into(), final_values);
            df.with_column(s).map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        }

        result.insert(constel, PyDataFrame(df));
    }

    Ok(result)
}


#[pymodule]
fn pytecgg(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_rinex_obs, m)?)?;
    m.add_function(wrap_pyfunction!(read_rinex_nav, m)?)?;
    m.add_function(wrap_pyfunction!(_decompress_z, m)?)?;
    Ok(())
}
