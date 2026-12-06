"""Tests for ``read_rinex_nav_header`` — the pure-Python header scanner."""

import gzip

from pytecgg.parsing import read_rinex_nav_header
from pytecgg.pytecgg import _decompress_z

# Minimal RINEX 3 nav header. Column 60-80 carries the label.
_HEADER_WITH_LEAP = (
    "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n"
    "ConvBin 0.1.0       AC                  20250328 000000 UTC PGM / RUN BY / DATE\n"
    "    18    18  2185     7                                    LEAP SECONDS\n"
    "                                                            END OF HEADER\n"
    "G01 2025 03 28 00 00 00 1.0e-04 0.0 0.0\n"  # one fake nav record after header
)

_HEADER_WITHOUT_LEAP = (
    "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n"
    "ConvBin 0.1.0       AC                  20250328 000000 UTC PGM / RUN BY / DATE\n"
    "                                                            END OF HEADER\n"
)


def test_read_rinex_nav_header_extracts_leap_seconds(tmp_path):
    nav_file = tmp_path / "fake.rnx"
    nav_file.write_text(_HEADER_WITH_LEAP, encoding="ascii")

    header = read_rinex_nav_header(nav_file)

    assert header == {"leap_seconds": 18}


def test_read_rinex_nav_header_returns_none_when_field_absent(tmp_path):
    nav_file = tmp_path / "no_leap.rnx"
    nav_file.write_text(_HEADER_WITHOUT_LEAP, encoding="ascii")

    header = read_rinex_nav_header(nav_file)

    assert header == {"leap_seconds": None}


def test_read_rinex_nav_header_handles_gzipped_input(tmp_path):
    nav_file = tmp_path / "fake.rnx.gz"
    with gzip.open(nav_file, "wt", encoding="ascii") as fh:
        fh.write(_HEADER_WITH_LEAP)

    header = read_rinex_nav_header(nav_file)

    assert header == {"leap_seconds": 18}


def _compress_z(data: bytes) -> bytes:
    """Minimal Unix compress (.Z) encoder: block mode, 9-bit codes, short input only."""
    table = {bytes([i]): i for i in range(256)}
    next_code, w, codes = 257, b"", []
    for c in data:
        if w + bytes([c]) in table:
            w += bytes([c])
        else:
            codes.append(table[w])
            table[w + bytes([c])] = next_code
            next_code += 1
            w = bytes([c])
    codes.append(table[w])
    assert next_code <= 512
    packed = sum(code << (9 * i) for i, code in enumerate(codes))
    return b"\x1f\x9d\x90" + packed.to_bytes((9 * len(codes) + 7) // 8, "little")


def test_decompress_z_matches_gzip_reference(tmp_path):
    """Bytes checked with `gzip -dc`; the 'aaaa' run exercises the KwKwK case."""
    data = b"TOBEORNOTTOBEORTOBEORNOT aaaaaaaaaa\n"
    z = bytes.fromhex("1f9d90549e0829f2448a932754020e2ca890a0418420c2489c485101")
    assert _compress_z(data) == z
    z_file = tmp_path / "tiny.Z"
    z_file.write_bytes(z)
    assert _decompress_z(str(z_file)) == data


def test_read_rinex_nav_header_handles_z_input(tmp_path):
    nav_file = tmp_path / "fake.25n.Z"
    nav_file.write_bytes(_compress_z(_HEADER_WITH_LEAP.encode("ascii")))

    header = read_rinex_nav_header(nav_file)

    assert header == {"leap_seconds": 18}


def test_read_rinex_nav_header_stops_at_end_of_header(tmp_path):
    """Body lines containing 'LEAP SECONDS' must not be parsed after END OF HEADER."""
    nav_file = tmp_path / "stop.rnx"
    body = (
        "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
        # If the scanner kept reading, the line below would set leap_seconds=99.
        "    99    18  2185     7                                    LEAP SECONDS\n"
    )
    nav_file.write_text(body, encoding="ascii")

    header = read_rinex_nav_header(nav_file)

    assert header == {"leap_seconds": None}
