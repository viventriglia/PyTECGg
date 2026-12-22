# Preprocessing & Geometry 🛰️

This stage transforms raw observations into high-quality, geometrically-referenced time series, determining exactly where the ionospheric observations took place.

## Ephemeris Preparation 📐

The first step is filtering global navigation messages and preparing ephemerides. Beyond preparing data for orbital propagation, this function enriches the `GNSSContext` with GLONASS `glonass_channels` (if `R` is among the requested constellations).

```python
from pytecgg.satellites import prepare_ephemeris

ephem_dict = prepare_ephemeris(nav_dict, ctx=ctx)
```

## Signal Processing 🔎

Starting from the basic observables and given a `GNSSContext`, `PyTECGg` can compute the following [linear combinations](https://gssc.esa.int/navipedia/index.php/Combination_of_GNSS_Measurements), useful for removing biases or isolating physical effects:

- [Geometry-Free](https://gssc.esa.int/navipedia/index.php/Detector_based_in_carrier_phase_data:_The_geometry-free_combination) Linear Combination (GFLC), sensitive to ionospheric effects.
- [Ionosphere-Free](https://gssc.esa.int/navipedia/index.php/Ionosphere-free_Combination_for_Dual_Frequency_Receivers) Linear Combination (IFLC), used to eliminate the ionospheric delay; both `iflc_phase` and `iflc_code` are in metres. `extract_arcs` leaves `iflc_phase` as it is (no slip repair).
- [Melbourne-Wübbena](https://gssc.esa.int/navipedia/index.php/Detector_based_in_code_and_carrier_phase_data:_The_Melbourne-W%C3%BCbbena_combination) (MW) combination, useful for cycle-slip detection and ambiguity resolution.

!!! info "BeiDou Selection Is Now Per Satellite"
    GPS, Galileo, and GLONASS still use one selected dual-frequency pair per constellation, but BeiDou is handled satellite by satellite. This lets mixed BDS-2/BDS-3 observation files keep the best valid pair for each `Cxx` satellite instead of forcing one pair across the whole constellation.

```python
from pytecgg.linear_combinations import calculate_linear_combinations

# Compute selected linear combinations
df_lc = calculate_linear_combinations(
    df_obs,
    ctx=ctx,
    combinations=["gflc_phase", "gflc_code", "mw"],
    selection_mode="quality",
    band_overrides={"G": ("L1", "L5")},
)
```

Processing parameters and options:

- `selection_mode`: ranking policy for automatic dual-frequency selection, applied per satellite in every constellation. Use `quality` to prefer higher-quality band pairs when coverage is comparable, `availability` to maximise complete observations, or `legacy` to keep legacy-style priorities. Except with `availability`, channels within a band are ranked by priority among the observables with at least 95% of the best coverage, so a few missing epochs do not change the choice; on GPS L2 the semi-codeless W is preferred to L2C.
- `band_overrides`: optional per-system override for the selected band pair, for example `{"G": ("L1", "L5")}` or `{"BEIDOU": ("L1", "L7")}`. The override is evaluated per satellite, so satellites without that pair are skipped. Mutually exclusive with `obs_overrides`.
- `obs_overrides`: optional per-satellite observable pins, for example `{"C06": {"phase": ("L1P", "L2X"), "code": ("C1X", "C2P")}}`. Keys are satellite ids; values fully specify the phase and/or code observables to use. Pinned satellites use the forced observables (and are skipped if any are missing) while the rest fall back to normal selection. Mutually exclusive with `band_overrides`.
- `combinations`: defines which signals to compute. Options include GFLC (`gflc_phase`, `gflc_code`), IFLC (`iflc_phase`, `iflc_code`), and MW (`mw`). When `gflc_code` is requested, the output also contains a `gflc_code_obs_used` column with the two code observable names (e.g. `"C1C,C2W"`) used to compute it; likewise `gflc_phase` adds a `gflc_phase_obs_used` column with the two phase observable names (e.g. `"L1C,L2W"`). These values can vary between satellites of the same constellation.


## Orbital Propagation 🌍

To locate the ionospheric samples, we must first compute the satellite positions in the ECEF frame.

```python
from pytecgg.satellites import satellite_coordinates

# Compute satellites' ECEF coordinates
df_coords = satellite_coordinates(
    sv_ids=df_lc["sv"],
    epochs=df_lc["epoch"],
    ephem_dict=ephem_dict
)

# Join coordinates with the observation data
df_geom = df_lc.join(df_coords, on=["sv", "epoch"], how="left")
```

`satellite_coordinates` provides the ECEF positions (`sat_x`, `sat_y`, `sat_z`, in metres) of each satellite for every observed epoch.

## Ionospheric Pierce Point (IPP) 📌

The IPP is the theoretical intersection between the satellite–receiver line of sight and a thin-shell ionospheric model at the altitude defined in the `GNSSContext` (default: 450 km).

```python
from pytecgg.satellites import calculate_ipp

df_ipp = calculate_ipp(df_geom, ctx=ctx, min_elevation=20)
```

This function appends the geographic IPP coordinates (`lat_ipp`, `lon_ipp`) and the satellite azimuth and elevation seen from the receiver (`azi`, `ele`, in degrees) to the Polars `DataFrame`. The `min_elevation` argument sets a cut-off angle (in degrees) to filter satellite elevation.

!!! info "Elevation Masking"
    Filtering out elevations below 20° is highly recommended to feed cleaner data to the calibration model, as low-elevation signals are more susceptible to multipath and noise.

## Arc Extraction & Levelling ✂️

Arcs are extracted after the elevation cut, so that arc lengths and the phase-to-code levelling offset only use samples above `min_elevation`.

!!! note "Run `calculate_ipp` before `extract_arcs`"
    `extract_arcs` needs the satellite elevation (`ele`) that `calculate_ipp` adds, because the levelling weights each sample by sin²(elevation). Called without it, `extract_arcs` stops with a `ValueError`.

```python
from pytecgg.tec_calibration import extract_arcs

# Identify continuous arcs, detect cycle slips
# and loss-of-lock events, level phase to code
df_final = extract_arcs(
    df=df_ipp,
    ctx=ctx,
    threshold_abs=1,
    threshold_std=5,
    threshold_jump=10,
)
```

- `extract_arcs`: outputs a Polars `DataFrame` containing unique arc identifiers (`id_arc_valid`) and arc-levelled GFLC values, essential for accurate bias estimation.
- `threshold_abs` & `threshold_std`: absolute (metres, default 1) and standard deviation (default 5) thresholds on the Melbourne-Wübbena combination to detect cycle slips. A slip is flagged only when the MW jump exceeds both; 1 m is about one GPS wide-lane cycle, so slips of two or more wide-lane cycles are caught. The mean and standard deviation of the MW combination run along the arc: after a slip the standard deviation carries over rather than starting again from half a wide-lane wavelength, so a second slip a few epochs later is not hidden, and isolated outliers are left out of both so they do not widen the band.
- Small slips: slips below those thresholds, typical of plasma bubbles, are found from the level they leave behind. The median MW of the 10 epochs before and after each point must differ by a whole number of wide-lane cycles, and the phase GFLC must step at the same place by the size of a slip on one frequency, which code multipath does not do. The windows are in epochs and were chosen on 30 s data.
- Slip bursts: when several small slips follow each other their total size cannot be recovered reliably, so the arc is cut there and the epochs of the burst are left out.
- Slip repair: any other cycle slip does not split the arc. Its size is the step between two straight lines fitted on the 4 epochs before and the 4 after it, so the real TEC change over that epoch is kept; near the arc ends, across uneven epochs or next to another jump, the plain epoch difference is used instead.
- `threshold_jump`: a change in GFLC between consecutive epochs larger than this (TECu, default 10) is removed as a jump even when the MW combination did not flag a slip.
- `min_arc_duration`: minimum time span of an arc, as a `timedelta` (default 30 minutes), so the same setting holds at any sampling rate; shorter arcs get no `id_arc_valid`. It replaces `min_arc_length` (a number of epochs), which still works but is deprecated.
- `max_gap`: can be explicitly set or automatically inferred from the data; if the time gap between consecutive epochs becomes too large, a loss-of-lock is declared.
- Levelling: each arc's phase is shifted onto its code by the mean of phase − code weighted by sin²(elevation), so noisy low-elevation code counts less. This needs the `ele` column from `calculate_ipp`. The old `level_weighting` argument is deprecated and ignored.

## Wrapping up 🏁

After completing all the preprocessing steps, your `DataFrame` is ready for the calibration engine: it now contains a rich set of features, that you can inspect using Polars selection methods.

As an example, we may want to inspect arc metadata, like the unique identifier for each continuous observation sequence (`id_arc_valid`); the corrected and levelled GFLC (`gflc_levelled`, in TECu); and some geometric features, like the geographic IPP location (`lat_ipp`, `lon_ipp`) and the viewing geometry from the station (`azi`, `ele`).

=== "Code"
    ```python
    import polars as pl

    df_final.filter(
        pl.col("id_arc_valid").is_not_null()
    ).select(
        [
            "epoch",
            "sv",
            "id_arc_valid",
            "gflc_levelled",
            "lat_ipp",
            "lon_ipp",
            "azi",
            "ele",
        ]
    ).head()
    ```
=== "Example Output"
    | epoch | sv | id_arc_valid | gflc_levelled | lat_ipp | lon_ipp | azi | ele |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | 00:00:00 | E02 | "bneu_e02_001" | 42.39 | 20.40 | 96.31 | 257.73 | 26.55 |
    | 00:00:00 | E03 | "bneu_e03_001" | 42.11 | 23.51 | 99.84 | 314.36 | 47.16 |
    | 00:00:00 | E05 | "bneu_e05_001" | 44.97 | 20.75 | 101.93 | 179.50 | 73.10 |
    | 00:00:00 | E16 | "bneu_e16_001" | 11.03 | 23.88 | 102.24 | 27.57 | 52.26 |
    | 00:00:00 | E25 | "bneu_e25_001" | 34.64 | 22.97 | 100.76 | 321.15 | 59.68 |


--8<-- "includes/abbreviations.md"
