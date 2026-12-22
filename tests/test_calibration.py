import numpy as np
import pytest

from pytecgg.tec_calibration.calibration_preprocessing import _polynomial_expansion


def test_polynomial_expansion_wraps_longitude_across_dateline():
    """A pierce point at 179°W seen from a station at 179°E is 2° east,
    not 358° west."""
    terms = _polynomial_expansion(
        modip_ipp=np.array([10.0]),
        modip_rec=np.array([10.0]),
        lat_ipp=np.array([0.0]),
        lat_rec=np.array([0.0]),
        lon_ipp=np.array([-179.0]),
        lon_rec=np.array([179.0]),
        max_degree=3,
    )
    assert terms[0, 1] == pytest.approx(2.0)


def test_polynomial_expansion_is_plain_polynomial():
    """Terms are [1, east, Δmodip, ..., Δmodip^n] with no distance damping
    (at the equator the east offset is Δlon)."""
    terms = _polynomial_expansion(
        modip_ipp=np.array([0.9]),
        modip_rec=np.array([0.4]),
        lat_ipp=np.array([0.0]),
        lat_rec=np.array([0.0]),
        lon_ipp=np.array([15.0]),
        lon_rec=np.array([12.0]),
        max_degree=4,
    )
    np.testing.assert_allclose(terms[0], [1.0, 3.0, 0.5, 0.25, 0.125, 0.0625])


def test_polynomial_expansion_east_offset_at_high_latitude():
    """Near the receiver the east term is Δlon·cos(lat); a pierce point just
    beyond the pole is due north (east 0), not 180° away in longitude."""
    terms = _polynomial_expansion(
        modip_ipp=np.array([1.0, 1.0]),
        modip_rec=np.array([1.0, 1.0]),
        lat_ipp=np.array([60.0, 85.0]),
        lat_rec=np.array([60.0, 85.0]),
        lon_ipp=np.array([0.2, 180.0]),
        lon_rec=np.array([0.0, 0.0]),
        max_degree=1,
    )
    assert terms[0, 1] == pytest.approx(0.1, rel=1e-3)
    assert terms[1, 1] == pytest.approx(0.0, abs=1e-9)


def test_veq_nodes_recover_zenith_tec_with_gradients():
    """With vTEC linear in time plus spatial gradients, the node fit returns
    the exact zenith value at every node."""
    import datetime

    import polars as pl

    from pytecgg.tec_calibration.calibration import _estimate_veq_nodes

    rng = np.random.default_rng(0)
    n = 4000
    t_s = np.sort(rng.uniform(0, 3 * 3600, n))
    d_lon = rng.uniform(-8, 8, n)
    d_modip = rng.uniform(-0.1, 0.1, n)
    vtec = 10 + 0.002 * t_s + 0.3 * d_lon + 20 * d_modip
    t0 = datetime.datetime(2025, 4, 5)
    df = pl.DataFrame(
        {
            "epoch": [t0 + datetime.timedelta(seconds=float(s)) for s in t_s],
            "modip_ipp": 0.8 + d_modip,
            "modip_rec": np.full(n, 0.8),
            "lat_ipp": np.zeros(n),
            "lat_rec": np.zeros(n),
            "lon_ipp": 12 + d_lon,
            "lon_rec": np.full(n, 12.0),
            "stec": vtec / 0.5,
            "mapping": np.full(n, 0.5),
        }
    )
    node_t, node_veq = _estimate_veq_nodes(df, max_degree=4, batch_length_mins=30)
    first = df["epoch"].min()
    expected = 10 + 0.002 * ((first - t0).total_seconds() + node_t)
    np.testing.assert_allclose(node_veq, expected, atol=1e-6)


def test_modip_is_radians_and_unrounded():
    """MoDip stays within ±π/2 near the poles and resolves small latitude steps."""
    from pytecgg.tec_calibration.modip import extract_modip

    polar = extract_modip(
        coords=(np.array([0.0, 0.0]), np.array([89.5, -89.5])),
        year=2024,
        coord_type="geo",
    )
    assert np.all(np.abs(polar) <= np.pi / 2)

    rome = extract_modip(
        coords=(np.array([12.5, 12.5]), np.array([41.9, 42.0])),
        year=2024,
        coord_type="geo",
    )
    assert rome[1] > rome[0]


@pytest.mark.parametrize("exclude, geo_bias", [(True, None), (False, 1.0)])
def test_calculate_tec_bds_geo_flag(monkeypatch, exclude, geo_bias):
    """BeiDou GEO arcs stay out of the fit by default and keep null bias."""
    import datetime

    import polars as pl

    from pytecgg.tec_calibration import calibration

    monkeypatch.setattr(calibration, "_preprocessing", lambda df, **_: df)
    monkeypatch.setattr(
        calibration,
        "_gg_calibration",
        lambda df, **_: {arc: 1.0 for arc in df["id_arc_valid"].unique()},
    )
    df = pl.DataFrame(
        {
            "epoch": [datetime.datetime(2024, 5, 1)] * 2,
            "sv": ["C01", "G05"],
            "id_arc_valid": ["C01_a", "G05_a"],
            "gflc_levelled": [20.0, 20.0],
            "ele": [45.0, 45.0],
        }
    )
    ctx = type("Ctx", (), {"receiver_pos": (0, 0, 0), "h_ipp": 350_000})()
    out = calibration.calculate_tec(df, ctx, exclude_bds_geo=exclude)
    assert out.filter(pl.col("sv") == "C01")["bias"][0] == geo_bias
    assert out.filter(pl.col("sv") == "G05")["bias"][0] == 1.0


def test_calculate_tec_batch_duration_and_deprecated_batch_size(monkeypatch):
    """batch_duration reaches the fit in minutes; batch_size_epochs still
    works (as minutes) with a DeprecationWarning."""
    import datetime

    import polars as pl

    from pytecgg.tec_calibration import calibration

    seen = []
    monkeypatch.setattr(calibration, "_preprocessing", lambda df, **_: df)
    monkeypatch.setattr(
        calibration,
        "_gg_calibration",
        lambda df, batch_length_mins, **_: seen.append(batch_length_mins) or {"a": 0.0},
    )
    df = pl.DataFrame(
        {
            "epoch": [datetime.datetime(2024, 5, 1)],
            "sv": ["G05"],
            "id_arc_valid": ["a"],
            "gflc_levelled": [20.0],
            "ele": [45.0],
        }
    )
    ctx = type("Ctx", (), {"receiver_pos": (0, 0, 0), "h_ipp": 350_000})()
    calibration.calculate_tec(df, ctx, batch_duration=datetime.timedelta(minutes=7.5))
    with pytest.warns(DeprecationWarning, match="batch_size_epochs"):
        calibration.calculate_tec(df, ctx, batch_size_epochs=15)
    assert seen == [7.5, 15.0]
    with pytest.raises(ValueError):
        calibration.calculate_tec(df, ctx, batch_duration=datetime.timedelta(0))


def _two_arcs_per_satellite(noise=0.0, seed=0):
    """4 satellites x 2 arcs over 2 hours: vTEC = smooth field + mapping * arc bias.
    Arcs of one satellite share a bias of 5 * index, plus +-0.5 levelling error."""
    import datetime

    import polars as pl

    rng = np.random.default_rng(seed)
    t0 = datetime.datetime(2024, 5, 1)
    rows, true = [], {}
    for k, sv in enumerate(["G01", "G02", "E03", "E04"]):
        for j, (start, end) in enumerate([(0, 3600), (3600, 7200)]):
            arc = f"{sv}_{j}"
            true[arc] = 5.0 * k + (0.5 if j else -0.5)
            for s in range(start, end, 30):
                ph = s / 7200 * np.pi + k
                d_lon, d_modip = 6 * np.sin(ph + k), 0.08 * np.cos(1.3 * ph + k)
                mapping = 0.6 + 0.35 * np.sin(ph + 0.5 * k) ** 2
                vert = 10 + 0.2 * d_lon + 30 * d_modip + mapping * true[arc]
                rows.append(
                    {
                        "epoch": t0 + datetime.timedelta(seconds=s),
                        "sv": sv,
                        "id_arc_valid": arc,
                        "modip_ipp": 0.8 + d_modip,
                        "modip_rec": 0.8,
                        "lat_ipp": 0.0,
                        "lat_rec": 0.0,
                        "lon_ipp": 12 + d_lon,
                        "lon_rec": 12.0,
                        "mapping": mapping,
                        "gflc_vert": vert + noise * rng.standard_normal(),
                    }
                )
    return pl.DataFrame(rows), true


def test_gg_calibration_bias_models():
    """arc recovers each arc's bias; satellite gives one bias per satellite;
    hybrid lies in between, pulling the arcs of a satellite together."""
    from pytecgg.tec_calibration.calibration import _gg_calibration

    df, true = _two_arcs_per_satellite()
    arc = _gg_calibration(df, batch_length_mins=30, max_degree=4, bias_model="arc")
    # arc biases are defined up to a common constant shared with the field
    shift = np.mean([arc[a] - true[a] for a in true])
    assert max(abs(arc[a] - true[a] - shift) for a in true) < 1e-6

    noisy, _ = _two_arcs_per_satellite(noise=0.3)
    fits = {
        m: _gg_calibration(noisy, batch_length_mins=30, max_degree=4, bias_model=m)
        for m in ("arc", "hybrid", "satellite")
    }
    spread = {
        m: np.mean([abs(b[f"{sv}_1"] - b[f"{sv}_0"]) for sv in ("G01", "G02", "E03", "E04")])
        for m, b in fits.items()
    }
    assert spread["satellite"] == 0.0
    assert 0.0 < spread["hybrid"] < spread["arc"]


@pytest.mark.parametrize("bias_model", ["arc", "satellite", "hybrid"])
def test_gg_calibration_warns_when_underdetermined(bias_model):
    """Two epochs cannot fix the polynomial and the biases: warn, and still
    return a bias for every arc."""
    from pytecgg.tec_calibration.calibration import _gg_calibration

    df, _ = _two_arcs_per_satellite()
    short = df.filter(df["epoch"].is_in(df["epoch"].unique().sort()[:2].implode()))
    with pytest.warns(UserWarning, match="Not enough data"):
        bias = _gg_calibration(short, bias_model=bias_model)
    assert set(bias) == set(short["id_arc_valid"])


def test_calculate_tec_rejects_unknown_bias_model():
    import polars as pl

    from pytecgg.tec_calibration import calibration

    with pytest.raises(ValueError, match="bias_model"):
        calibration.calculate_tec(pl.DataFrame(), None, bias_model="sat")


def test_full_chain_on_a_real_station(test_data_dir):
    """RINEX to vTEC and vEq with nothing mocked: a day at Grottaminarda (GROT),
    against values stored from develop after 1.7.0. An intended change of the algorithm may move
    them: check it, then update the numbers."""
    import polars as pl

    from pytecgg import GNSSContext
    from pytecgg.linear_combinations import calculate_linear_combinations
    from pytecgg.parsing import read_rinex_nav, read_rinex_obs
    from pytecgg.satellites import (
        calculate_ipp,
        prepare_ephemeris,
        satellite_coordinates,
    )
    from pytecgg.tec_calibration import (
        calculate_tec,
        calculate_vertical_equivalent,
        extract_arcs,
    )
    from pytecgg.tec_calibration.constants import BDS_GEO

    v3 = test_data_dir / "v3"
    df_obs, rec_pos, version = read_rinex_obs(
        v3 / "obs" / "GROT00ITA_R_20250950000_01D_30S_MO.crx"
    )
    nav = read_rinex_nav(v3 / "nav" / "BRDC00IGS_R_20250950000_01D_MN.rnx")
    ctx = GNSSContext(
        receiver_pos=rec_pos,
        receiver_name="grot",
        rinex_version=version,
        h_ipp=450_000,
        systems=["G", "E", "R", "C"],
    )
    ephem = prepare_ephemeris(nav, ctx=ctx)  # first: it sets the GLONASS channels
    df_lc = calculate_linear_combinations(df_obs, ctx=ctx)
    coords = satellite_coordinates(df_lc["sv"], df_lc["epoch"], ephem)
    df_ipp = calculate_ipp(
        df_lc.join(coords, on=["sv", "epoch"], how="left"), ctx=ctx, min_elevation=20
    )
    df_arcs = extract_arcs(df_ipp, ctx=ctx)
    out = calculate_vertical_equivalent(calculate_tec(df_arcs, ctx=ctx), ctx=ctx)

    assert out.height == df_arcs.height
    geo = out.filter(pl.col("sv").is_in(BDS_GEO))
    assert geo.height > 0 and geo["vtec"].null_count() == geo.height

    valid = out.filter(pl.col("vtec").is_not_null())
    assert set(valid["sv"].str.head(1).unique()) == {"G", "E", "R", "C"}
    assert valid["vtec"].min() > 0

    hourly = (
        valid.group_by(pl.col("epoch").dt.hour().alias("hour"))
        .agg(pl.col("vtec", "veq").median())
        .filter(pl.col("hour").is_in([0, 3, 6, 9, 12, 15, 18, 21]))
        .sort("hour")
    )
    # TECU; wide enough for platform and library differences
    np.testing.assert_allclose(
        hourly["vtec"], [11.4, 8.5, 15.3, 24.8, 28.2, 28.0, 21.0, 14.5], atol=1.0
    )
    np.testing.assert_allclose(
        hourly["veq"], [11.6, 8.4, 15.8, 25.0, 29.1, 29.5, 21.2, 15.1], atol=1.0
    )
