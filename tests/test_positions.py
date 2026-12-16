import datetime

import numpy as np
import pytest
import polars as pl
from scipy.integrate import solve_ivp

from pytecgg.satellites.kepler.orbits import _apply_geo_correction, _compute_anomalies
from pytecgg.satellites import GNSS_CONSTANTS
from pytecgg.satellites import positions as positions_module
from pytecgg.context import GNSSContext
from pytecgg.parsing import read_rinex_obs, read_rinex_nav
from pytecgg.satellites import prepare_ephemeris, satellite_coordinates
from pytecgg.satellites.state_vector import coordinates as state_vector
from pytecgg.satellites.state_vector.orbits import _glonass_acceleration


def test_compute_anomalies():
    """Test the computation of mean, eccentric, and true anomalies"""
    ecc = 0.01
    M0 = 1.0
    n = 0.0001
    tk = 1_000
    Mk, Ek, vk = _compute_anomalies(ecc, M0, n, tk)

    assert 0 <= Mk < 2 * np.pi
    assert 0 <= Ek < 2 * np.pi
    assert 0 <= vk < 2 * np.pi
    assert isinstance(Mk, float)
    assert isinstance(Ek, float)
    assert isinstance(vk, float)


def test_apply_geo_correction():
    """
    Test the transformation of coordinates for GEO satellites
    This test checks if the transformation correctly rotates a point on the X-axis
    """
    we = GNSS_CONSTANTS["GPS"].we
    Xk, Yk, Zk = 1.0, 0.0, 0.0
    tk = np.pi / (2 * we)

    X, Y, Z = _apply_geo_correction(Xk, Yk, Zk, tk, we)
    # After 90° rotation, the point should be on the Y-axis
    assert np.allclose([X, Y, Z], [0.0, -1.0, 0.0], atol=1e-6)


def test_glonass_ephemeris_schema_preserves_string_fields(monkeypatch):
    captured = {}

    def fake_state_vector_coordinates(df_joined, **kwargs):
        captured["schema"] = df_joined.schema
        return df_joined.select("sv", "epoch").with_columns(
            sat_x=pl.lit(0.0), sat_y=pl.lit(0.0), sat_z=pl.lit(0.0)
        )

    monkeypatch.setattr(
        positions_module, "_state_vector_coordinates", fake_state_vector_coordinates
    )

    epoch = pl.datetime(2023, 1, 1, 0, 0, 0, time_unit="us")
    obs_epoch = pl.select(epoch.alias("epoch")).item()
    sv_ids = pl.Series("sv", ["R01"])
    epochs = pl.Series("epoch", [obs_epoch])
    ephem_dict = {
        "R01": [
            {
                "constellation": "GLONASS",
                "sv": "R01",
                "datetime": obs_epoch,
                "gps_week": 0,
                "gps_seconds": 0.0,
                "satPosX": 1.0,
                "satPosY": 2.0,
                "satPosZ": 3.0,
                "velX": 0.1,
                "velY": 0.2,
                "velZ": 0.3,
                "accelX": 0.0,
                "accelY": 0.0,
                "accelZ": 0.0,
            }
        ]
    }

    result = positions_module.satellite_coordinates(sv_ids, epochs, ephem_dict)

    assert not result.is_empty()
    assert captured["schema"]["constellation"] == pl.String


# Choice of the broadcast record


def test_satellite_coordinates_rejects_stale_records(nav_v3_file):
    """This 2025 nav file holds only 2019 records for BeiDou C01; using them
    put the satellite hundreds of km off, so it must get NaN instead."""
    ctx = GNSSContext(receiver_pos=(0.0, 0.0, 0.0), receiver_name="test", rinex_version="3.04", systems=["C"])
    ephem = prepare_ephemeris(read_rinex_nav(nav_v3_file), ctx)
    assert max(r["datetime"] for r in ephem["C01"]).year == 2019

    epoch = datetime.datetime(2025, 3, 28, 12, tzinfo=datetime.timezone.utc)
    with pytest.warns(RuntimeWarning, match="C01"):
        coords = satellite_coordinates(pl.Series(["C01"]), pl.Series([epoch]), ephem)
    assert coords["sat_x"].is_nan().all()


def test_satellite_coordinates_uses_nearest_record(nav_v3_file):
    """Propagating from the record next to the epoch must match propagating
    from that record alone."""
    ctx = GNSSContext(receiver_pos=(0.0, 0.0, 0.0), receiver_name="test", rinex_version="3.04", systems=["G"])
    ephem = prepare_ephemeris(read_rinex_nav(nav_v3_file), ctx)
    sv = next(sv for sv, records in ephem.items() if len(records) >= 3)
    nearest = ephem[sv][1]
    epoch = nearest["datetime"] + datetime.timedelta(minutes=10)

    from_all = satellite_coordinates(pl.Series([sv]), pl.Series([epoch]), ephem)
    from_one = satellite_coordinates(pl.Series([sv]), pl.Series([epoch]), {sv: [nearest]})
    assert from_all.select("sat_x", "sat_y", "sat_z").equals(from_one.select("sat_x", "sat_y", "sat_z"))


# Real-data check: geometry must match measured pseudoranges

_C = 299_792_458.0


@pytest.mark.parametrize(
    "obs_file, nav_file, system, code, epoch",
    [
        ("GROT00ITA_R_20250950000_01D_30S_MO.crx", "BRDC00IGS_R_20250950000_01D_MN.rnx", "G", "C1C", "2025-04-05 05:00"),
        ("GROT00ITA_R_20250950000_01D_30S_MO.crx", "BRDC00IGS_R_20250950000_01D_MN.rnx", "E", "C1C", "2025-04-05 05:00"),
        ("GROT00ITA_R_20250950000_01D_30S_MO.crx", "BRDC00IGS_R_20250950000_01D_MN.rnx", "C", "C2I", "2025-04-05 05:00"),
        ("BNEU00LAO_R_20250870000_01D_30S_MO.rnx", "BRDC00WRD_R_20250870000_01D_MN.rnx", "R", "C1C", "2025-03-28 08:00"),
    ],
)
def test_positions_match_pseudoranges(test_data_dir, obs_file, nav_file, system, code, epoch):
    """Pseudorange - range + sat clock is the receiver clock, common to all
    satellites: its spread is tens of metres with correct geometry, while an
    18 s time-scale error spreads it by several km."""
    obs, rec_pos, version = read_rinex_obs(test_data_dir / "v3" / "obs" / obs_file)
    nav = read_rinex_nav(test_data_dir / "v3" / "nav" / nav_file)
    ctx = GNSSContext(receiver_pos=rec_pos, receiver_name="test", rinex_version=version, systems=[system])
    ephem = prepare_ephemeris(nav, ctx)

    t = datetime.datetime.fromisoformat(epoch).replace(tzinfo=datetime.timezone.utc)
    obs_t = obs.filter(
        (pl.col("epoch") == t) & pl.col("sv").str.starts_with(system) & (pl.col("observable") == code)
    ).drop_nulls("value")
    coords = satellite_coordinates(obs_t["sv"], obs_t["epoch"], ephem)
    df = obs_t.join(coords, on=["sv", "epoch"])
    df = df.filter(pl.col("sat_x").is_not_nan())
    assert df.height >= 4

    residuals = []
    for row in df.iter_rows(named=True):
        rec = min(ephem[row["sv"]], key=lambda r: abs(r["datetime"] - t))
        sat_clock = rec["clock_bias"] + rec["clock_drift"] * (t - rec["datetime"]).total_seconds()
        rng = np.linalg.norm(np.array([row["sat_x"], row["sat_y"], row["sat_z"]]) - rec_pos)
        residuals.append(row["value"] - rng + _C * sat_clock)

    assert np.std(residuals) < 200


def test_satellite_coordinates_empty_result_keeps_epoch_dtype():
    """With no supported satellites the result is empty, but it must still
    join on ["sv", "epoch"] with the observations."""
    obs = pl.DataFrame(
        {"sv": ["S23"], "epoch": [datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)]}
    )
    coords = satellite_coordinates(obs["sv"], obs["epoch"], {})
    assert coords.is_empty()
    assert obs.join(coords, on=["sv", "epoch"], how="left").height == 1


# GLONASS state-vector propagation


@pytest.fixture(scope="module")
def glonass_ephem(test_data_dir):
    ctx = GNSSContext(receiver_pos=(0.0, 0.0, 0.0), receiver_name="test", rinex_version="3.04", systems=["R"])
    nav = read_rinex_nav(test_data_dir / "v3" / "nav" / "BRDC00WRD_R_20250870000_01D_MN.rnx")
    return prepare_ephemeris(nav, ctx)


@pytest.mark.parametrize("minutes", [-45, -10, 0, 15, 45])
def test_glonass_integration_matches_tight_tolerance_solver(glonass_ephem, minutes):
    """The fixed-step integration must agree with a much tighter adaptive one
    over the whole span allowed between record and observation."""
    const = GNSS_CONSTANTS["GLONASS"]
    records = [r[0] for r in list(glonass_ephem.values())[:5]]
    pos, vel, acc = (
        np.array([[r[f"{name}{axis}"] for r in records] for axis in "XYZ"]) * 1000
        for name in ("satPos", "vel", "accel")
    )
    eph_unix_s = np.array([r["datetime"].timestamp() for r in records])
    delta_s = np.full(len(records), minutes * 60.0)

    got = state_vector._state_vector_satellite_coordinates(pos, vel, acc, eph_unix_s, delta_s)

    theta = state_vector._get_gmst(eph_unix_s) + const.we * (eph_unix_s % 86400)
    r0 = state_vector._rotate_z(pos, theta)
    v0 = state_vector._rotate_z(vel, theta) + const.we * np.array([-r0[1], r0[0], 0 * r0[0]])
    acc0 = state_vector._rotate_z(acc, theta)
    for i in range(len(records)):

        def rhs(_, y):
            a = _glonass_acceleration(y[:3, None], acc0[:, [i]], const.gm, const.c20, const.a)
            return np.concatenate([y[3:], a[:, 0]])

        sol = solve_ivp(
            rhs, (0, delta_s[i]), np.concatenate([r0[:, i], v0[:, i]]), method="DOP853", rtol=1e-12, atol=1e-6
        )
        expected = state_vector._rotate_z(sol.y[:3, -1:], -(theta[[i]] + const.we * delta_s[i]))[:, 0]
        assert np.linalg.norm(got[i] - expected) < 0.05


def test_glonass_propagation_meets_next_record(glonass_ephem):
    """Propagating a record onto the next one, 30 min later, must land within a
    few metres: adding the lunisolar term without rotating it to the inertial
    frame triples the typical mismatch."""
    errors = []
    for sv, records in glonass_ephem.items():
        for rec, following in zip(records, records[1:]):
            if following["datetime"] - rec["datetime"] != datetime.timedelta(minutes=30):
                continue
            gpst = following["datetime"] + datetime.timedelta(seconds=following["leap_seconds"])
            coords = satellite_coordinates(pl.Series([sv]), pl.Series([gpst]), {sv: [rec]})
            expected = np.array([following[f"satPos{axis}"] for axis in "XYZ"]) * 1000
            errors.append(np.linalg.norm(coords.select("sat_x", "sat_y", "sat_z").to_numpy()[0] - expected))
    assert len(errors) > 100
    assert np.median(errors) < 3.5


def test_glonass_invalid_and_missing_records(glonass_ephem):
    """A record without velocity gives NaN with a warning, one without
    lunisolar acceleration still works, and no record at all gives NaN."""
    sv, records = next((sv, r) for sv, r in glonass_ephem.items() if len(r) > 3)
    record = records[2]
    epoch = pl.Series([record["datetime"] + datetime.timedelta(minutes=5)])

    def position(**changes):
        coords = satellite_coordinates(pl.Series([sv]), epoch, {sv: [{**record, **changes}]})
        return coords.select("sat_x", "sat_y", "sat_z").to_numpy()[0]

    full = position()
    assert np.isfinite(full).all()
    assert 0 < np.linalg.norm(position(accelX=None, accelY=None, accelZ=None) - full) < 10
    with pytest.warns(RuntimeWarning, match=f"Calculation failed for {sv}"):
        assert np.isnan(position(velX=None)).all()
    with pytest.warns(RuntimeWarning, match=f"missing for {sv}"):
        coords = satellite_coordinates(pl.Series([sv]), epoch, {})
    assert coords["sat_x"].is_nan().all()


def test_glonass_solver_options_are_deprecated_and_ignored(glonass_ephem):
    sv, records = next(iter(glonass_ephem.items()))
    args = (pl.Series([sv]), pl.Series([records[0]["datetime"]]), glonass_ephem)
    expected = satellite_coordinates(*args)
    for option in ({"t_res": 30.0}, {"error_estimate": "fine"}):
        with pytest.warns(DeprecationWarning, match=next(iter(option))):
            assert satellite_coordinates(*args, **option).equals(expected)
