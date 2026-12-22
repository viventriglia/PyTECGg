from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from pytecgg.context import GNSSContext
from pytecgg.linear_combinations.mw import _calculate_melbourne_wubbena
from pytecgg.linear_combinations.gflc import _calculate_gflc_phase
from pytecgg.linear_combinations.iflc import _calculate_iflc_phase
from pytecgg.linear_combinations.cs_lol_detection import detect_cs_lol
from pytecgg.linear_combinations.lc_calculation import calculate_linear_combinations
from pytecgg.tec_calibration import extract_arcs
from pytecgg.tec_calibration.arcs import _remove_cs_jumps


def test_mw_cycle_slip():
    """Test MW sensitivity to cycle slips"""
    freq1 = 1575.42e6
    freq2 = 1227.60e6

    # No cycle slip
    df_no_slip = pl.DataFrame(
        {
            "phase1": [1000.0, 1000.1, 1000.2],
            "phase2": [800.0, 800.08, 800.16],
            "code1": [20000000.0, 20000000.1, 20000000.2],
            "code2": [20000000.0, 20000000.1, 20000000.2],
        }
    )

    # 1 wide-lane cycle slip on L1
    df_slip = pl.DataFrame(
        {
            "phase1": [1000.0, 1000.1, 1001.1],  # slip of 1 cycle on L1
            "phase2": [800.0, 800.08, 800.08],  # no slip on L2
            "code1": [20000000.0, 20000000.1, 20000000.2],
            "code2": [20000000.0, 20000000.1, 20000000.2],
        }
    )

    mw_no_slip = df_no_slip.with_columns(
        mw=_calculate_melbourne_wubbena(
            pl.col("phase1"),
            pl.col("phase2"),
            pl.col("code1"),
            pl.col("code2"),
            freq1,
            freq2,
        )
    )["mw"]

    mw_slip = df_slip.with_columns(
        mw=_calculate_melbourne_wubbena(
            pl.col("phase1"),
            pl.col("phase2"),
            pl.col("code1"),
            pl.col("code2"),
            freq1,
            freq2,
        )
    )["mw"]

    # Stability against small changes (no slip)
    assert abs(mw_no_slip[1] - mw_no_slip[0]) < 0.1
    assert abs(mw_no_slip[2] - mw_no_slip[1]) < 0.1

    # Jump due to cycle slip
    assert abs(mw_slip[2] - mw_slip[1]) > 0.5


def test_gflc_phase_iono():
    """Test GFLC phase sensitivity to ionospheric changes"""
    freq1 = 1575.42e6  # GPS L1
    freq2 = 1227.60e6  # GPS L2

    # Data with ionospheric variation, namely a larger change on L2
    df = pl.DataFrame(
        {
            "phase1": [1000.0, 1000.5],
            "phase2": [
                800.0,
                801.0,
            ],
        }
    )

    result = df.with_columns(
        gflc=_calculate_gflc_phase(pl.col("phase1"), pl.col("phase2"), freq1, freq2)
    )["gflc"]

    # GFLC should show significant variation due to different ionospheric sensitivity
    assert abs(result[1] - result[0]) > 1  # TECu change


def test_detect_cs():
    """Test cycle slip detection"""
    # Data with a clear cycle slip at the 5th epoch
    df_mock = pl.DataFrame(
        {
            "epoch": [
                datetime(2023, 1, 1, 0, 0, 0),
                datetime(2023, 1, 1, 0, 0, 30),
                datetime(2023, 1, 1, 0, 1, 0),
                datetime(2023, 1, 1, 0, 1, 30),
                datetime(2023, 1, 1, 0, 2, 0),
                datetime(2023, 1, 1, 0, 2, 30),
            ],
            "sv": ["G01", "G01", "G01", "G01", "G01", "G01"],
            "mw": [10.0, 10.1, 10.2, 10.1, 15.5, 15.4],
        }
    )

    result = detect_cs_lol(df_mock, "G", threshold_std=5, threshold_abs=5)
    cs_detections = result.filter(pl.col("is_cycle_slip") == True)
    assert len(cs_detections) == 1
    assert cs_detections["epoch"][0] == datetime(2023, 1, 1, 0, 2, 0)


def test_detect_cs_default_floor_catches_two_wide_lane_cycles():
    """A 2 m MW jump (about 2.3 GPS wide-lane cycles) is a slip with the default 1 m floor."""
    epochs = [datetime(2023, 1, 1) + timedelta(seconds=30 * i) for i in range(8)]
    mw = [10.0, 10.05, 9.95, 10.0, 10.05, 12.0, 12.05, 11.95]
    df = pl.DataFrame({"epoch": epochs, "sv": ["G01"] * 8, "mw": mw})
    cs = detect_cs_lol(df, "G").filter(pl.col("is_cycle_slip") == True)
    assert cs["epoch"].to_list() == [epochs[5]]


def _mw_series(mw):
    epochs = [datetime(2023, 1, 1) + timedelta(seconds=30 * i) for i in range(len(mw))]
    return epochs, pl.DataFrame({"epoch": epochs, "sv": ["G01"] * len(mw), "mw": mw})


def test_detect_cs_second_slip_soon_after_the_first():
    """Sigma carries over a slip: a 1.5 m slip three epochs after a 2 m one is still caught
    (with sigma reset to half a wide-lane wavelength the band would be about 2.1 m)."""
    noise = [0.0, 0.04, -0.03, 0.02, -0.04, 0.03, -0.02, 0.04, -0.01, 0.0]
    mw = [10 + e for e in noise] + [12.0, 12.03, 11.98] + [13.5 + e for e in noise]
    epochs, df = _mw_series(mw)
    cs = detect_cs_lol(df, "G").filter(pl.col("is_cycle_slip") == True)
    assert cs["epoch"].to_list() == [epochs[10], epochs[13]]


def test_detect_cs_level_change_below_the_floor_is_not_a_slip():
    """A 0.8 m level change (below the 1 m floor) is not flagged and, left out of sigma,
    does not hide a 1.2 m slip after it (with the level inside sigma, it would)."""
    noise = [0.0, 0.03, -0.02, 0.01, -0.03, 0.02, -0.01, 0.03, -0.02, 0.0]
    mw = [10 + e for e in noise * 3] + [10.8 + e for e in noise * 2] + [12.0 + e for e in noise]
    epochs, df = _mw_series(mw)
    cs = detect_cs_lol(df, "G").filter(pl.col("is_cycle_slip") == True)
    assert cs["epoch"].to_list() == [epochs[50]]


def _arc_with_l5_slips(slips, mw_only=False, n=120):
    """A noisy L1/L5 arc with a TEC trend and one-cycle L5 slips at the given epochs."""
    f1, f5, c = 1575.42e6, 1176.45e6, 299_792_458.0
    gf_cycle = f1**2 * f5**2 / (f1**2 - f5**2) / 40.308e16 * c / f5
    rng = np.random.default_rng(1)
    cycles = np.zeros(n)
    for i in slips:
        cycles[i:] += 1
    epochs, df = _mw_series(10 + rng.normal(0, 0.15, n) + cycles * c / (f1 - f5))
    trend = 0.05 * np.arange(n) + rng.normal(0, 0.02, n)
    df = df.with_columns(gflc_phase=trend + (0 if mw_only else cycles * gf_cycle))
    return epochs, detect_cs_lol(df, "G", satellite_freq={"G01": (f1, f5)})


def test_level_shift_finds_one_cycle_slips():
    """One-cycle L5 slips (0.75 m in MW, below the 1 m floor) are found from the level change."""
    epochs, out = _arc_with_l5_slips([40, 80])
    assert out.filter(pl.col("is_cycle_slip"))["epoch"].to_list() == [epochs[40], epochs[80]]
    assert not out["is_loss_of_lock"].any()


def test_level_shift_without_a_phase_step_is_not_a_slip():
    """The same MW change without a step in the phase GFLC is code multipath."""
    _, out = _arc_with_l5_slips([40, 80], mw_only=True)
    assert not out["is_cycle_slip"].any()


def test_level_shift_cuts_the_arc_at_a_burst():
    """Slips on consecutive epochs are flagged as loss of lock from the first to the last."""
    epochs, out = _arc_with_l5_slips([58, 59, 60, 61, 62])
    lost = out.filter(pl.col("is_loss_of_lock"))["epoch"].to_list()
    assert lost and epochs[57] <= lost[0] <= epochs[59] and epochs[60] <= lost[-1] <= epochs[63]
    assert lost == epochs[epochs.index(lost[0]) : epochs.index(lost[-1]) + 1]


def test_detect_lol():
    """Test loss-of-lock detection"""
    df = pl.DataFrame(
        {
            "epoch": [
                datetime(2023, 1, 1, 0, 0, 0),
                datetime(2023, 1, 1, 0, 0, 30),
                datetime(2023, 1, 1, 0, 6, 0),
            ],
            "sv": ["G01", "G01", "G01"],
            "mw": [10.0, 10.1, 10.2],
        }
    )

    result = detect_cs_lol(df, "G", max_gap=timedelta(minutes=1))

    lol_detections = result.filter(pl.col("is_loss_of_lock") == True)
    assert len(lol_detections) == 1
    assert lol_detections["epoch"][0] == datetime(2023, 1, 1, 0, 6, 0)


def test_detect_lol_and_slip_restart_after_missing_mw():
    """A null MW and a gap are losses of lock, and detection restarts after both."""
    minutes = [0, 1, 2, 3, 4, 5, 20, 21, 22]
    mw = [10.0, 10.1, None, 50.0, 50.1, 60.0, 5.0, 5.1, 5.0]
    df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1) + timedelta(minutes=m) for m in minutes],
            "sv": ["G01"] * len(mw),
            "mw": mw,
        }
    )
    out = detect_cs_lol(df, "G", max_gap=timedelta(minutes=2)).sort("epoch")
    assert [minutes[i] for i, lol in enumerate(out["is_loss_of_lock"]) if lol] == [2, 20]
    assert [minutes[i] for i, cs in enumerate(out["is_cycle_slip"]) if cs] == [5]
    assert out["is_cycle_slip"].null_count() == 2


def test_iflc_phase_is_the_range_in_metres():
    """Phases (in cycles) with a range and a dispersive delay must give the range back."""
    f1, f2, c = 1575.42e6, 1227.60e6, 299_792_458.0
    rng, iono1 = 22_000_000.0, 5.0
    df = pl.DataFrame(
        {"p1": [(rng - iono1) * f1 / c], "p2": [(rng - iono1 * f1**2 / f2**2) * f2 / c]}
    )
    iflc = df.select(_calculate_iflc_phase(pl.col("p1"), pl.col("p2"), f1, f2))
    assert iflc.item() == pytest.approx(rng, abs=1e-5)


def test_extract_arcs_leaves_iflc_phase_untouched():
    """The satellite motion in iflc_phase is not a cycle slip to remove."""
    df, ctx = _levelling_input()
    df = df.with_columns(iflc_phase=pl.Series([2.2e7, 2.201e7, 2.202e7]))
    out = extract_arcs(df, ctx, min_arc_duration=timedelta(0), max_gap=timedelta(minutes=1))
    assert out["iflc_phase"].to_list() == df["iflc_phase"].to_list()
    assert "iflc_phase_fix" not in out.columns


@pytest.mark.parametrize(
    "slips, gap_after, left",
    [
        ([10], None, 0.0),  # clean window: the TEC trend is kept
        ([2], None, -0.3),  # too close to the arc start: one epoch of trend is lost
        ([10, 12], None, -0.6),  # two slips in one window: one epoch lost for each
        ([10], 11, -0.3),  # uneven epochs in the window
    ],
)
def test_slip_repair_keeps_the_tec_trend(slips, gap_after, left):
    """A 37 TECU slip on a TEC ramp of 0.3 TECU per epoch leaves no step in the arc."""
    n = 20
    phase = [0.3 * i + 37.0 * sum(i >= s for s in slips) for i in range(n)]
    late = [gap_after is not None and i > gap_after for i in range(n)]
    df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1) + timedelta(seconds=30 * (i + l)) for i, l in enumerate(late)],
            "sv": ["G01"] * n,
            "id_arc_valid": ["g01_001"] * n,
            "is_cycle_slip": [i in slips for i in range(n)],
            "gflc_phase": phase,
        }
    )
    fixed = _remove_cs_jumps(df)["gflc_phase_fix"]
    assert fixed[-1] - 0.3 * (n - 1) == pytest.approx(left, abs=1e-9)
    assert fixed[0] == 0.0


def test_calculate_lc_with_real_file(parsed_rinex_obs_data, real_context):
    """
    Integration test: verifies linear combinations calculation using real RINEX data.
    """
    obs_df = parsed_rinex_obs_data["obs_data"]

    df_lc = calculate_linear_combinations(
        obs_df,
        real_context,
        combinations=["gflc_phase", "gflc_code", "iflc_phase", "iflc_code", "mw"],
    )

    assert not df_lc.is_empty()

    expected_cols = {
        "epoch",
        "sv",
        "gflc_phase",
        "gflc_code",
        "iflc_phase",
        "iflc_code",
        "mw",
    }
    assert set(df_lc.columns).issuperset(expected_cols)
    assert len(real_context.freq_meta) == 3
    assert "G" in real_context.freq_meta


def test_gflc_code_obs_used_column_present_when_gflc_code_requested():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 4,
            "sv": ["G01"] * 4,
            "observable": ["L1C", "L2W", "C1C", "C2W"],
            "value": [1000.0, 800.0, 20_000_000.0, 20_000_010.0],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df, ctx, combinations=["gflc_code"]
    )

    assert "gflc_code_obs_used" in df_lc.columns
    assert df_lc["gflc_code_obs_used"].to_list() == ["C2W,C1C"]


def test_gflc_code_obs_used_column_absent_when_gflc_code_not_requested():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 4,
            "sv": ["G01"] * 4,
            "observable": ["L1C", "L2W", "C1C", "C2W"],
            "value": [1000.0, 800.0, 20_000_000.0, 20_000_010.0],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df, ctx, combinations=["gflc_phase"]
    )

    assert "gflc_code_obs_used" not in df_lc.columns


def test_selection_mode_quality_prefers_l1_l5_when_available():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 6,
            "sv": ["G01"] * 6,
            "observable": ["L1C", "L2W", "L5Q", "C1C", "C2W", "C5Q"],
            "value": [1000.0, 800.0, 750.0, 20_000_000.0, 20_000_010.0, 20_000_020.0],
        }
    )

    df_lc = calculate_linear_combinations(obs_df, ctx, selection_mode="quality")

    assert not df_lc.is_empty()
    assert ctx.freq_meta["G"] == {"G01": (1176.45, 1575.42)}


def test_selection_mode_availability_prefers_more_complete_pair():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    epochs = [
        datetime(2023, 1, 1, 0, 0, 0),
        datetime(2023, 1, 1, 0, 0, 30),
    ]
    obs_df = pl.DataFrame(
        {
            "epoch": [
                epochs[0],
                epochs[0],
                epochs[0],
                epochs[0],
                epochs[0],
                epochs[0],
                epochs[1],
                epochs[1],
                epochs[1],
                epochs[1],
            ],
            "sv": ["G01"] * 10,
            "observable": [
                "L1C",
                "L2W",
                "L5Q",
                "C1C",
                "C2W",
                "C5Q",
                "L1C",
                "L2W",
                "C1C",
                "C2W",
            ],
            "value": [
                1000.0,
                800.0,
                750.0,
                20_000_000.0,
                20_000_010.0,
                20_000_020.0,
                1000.1,
                800.1,
                20_000_000.1,
                20_000_010.1,
            ],
        }
    )

    df_lc = calculate_linear_combinations(obs_df, ctx, selection_mode="availability")

    assert not df_lc.is_empty()
    assert df_lc.height == 2
    assert ctx.freq_meta["G"] == {"G01": (1227.6, 1575.42)}


def test_band_overrides_force_user_selected_pair():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 6,
            "sv": ["G01"] * 6,
            "observable": ["L1C", "L2W", "L5Q", "C1C", "C2W", "C5Q"],
            "value": [1000.0, 800.0, 750.0, 20_000_000.0, 20_000_010.0, 20_000_020.0],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df,
        ctx,
        selection_mode="legacy",
        band_overrides={"G": ("L1", "L5")},
    )

    assert not df_lc.is_empty()
    assert ctx.freq_meta["G"] == {"G01": (1176.45, 1575.42)}


def _gps_obs(rows):
    """Long-form GPS observations from {sv: {observable: n_epochs}}, values arbitrary."""
    t0 = datetime(2023, 1, 1)
    data = [
        (t0 + timedelta(seconds=30 * i), sv, obs, 1000.0 + i)
        for sv, observables in rows.items()
        for obs, n in observables.items()
        for i in range(n)
    ]
    return pl.DataFrame(data, schema=["epoch", "sv", "observable", "value"], orient="row")


def test_gps_selection_is_per_satellite():
    """A satellite with L5 uses L1/L5 although another satellite has only L1/L2."""
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs = _gps_obs({
        "G01": {o: 40 for o in ["L1C", "C1C", "L2W", "C2W", "L5Q", "C5Q"]},
        "G02": {o: 40 for o in ["L1C", "C1C", "L2W", "C2W"]},
    })
    df_lc = calculate_linear_combinations(obs, ctx)
    used = dict(df_lc.select("sv", "gflc_phase_obs_used").unique().iter_rows())
    assert used == {"G01": "L5Q,L1C", "G02": "L2W,L1C"}
    assert ctx.freq_meta["G"] == {"G01": (1176.45, 1575.42), "G02": (1227.6, 1575.42)}


def test_channel_priority_wins_within_coverage_tolerance():
    """One missing L1C epoch out of 40 must not switch the satellite to L1L;
    selection_mode="availability" still takes the most complete observables."""
    rows = {"G01": {"L1C": 39, "C1C": 39, "L1L": 40, "C1L": 40, "L2W": 40, "C2W": 40}}
    df_q = calculate_linear_combinations(_gps_obs(rows), GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"]))
    df_a = calculate_linear_combinations(_gps_obs(rows), GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"]),
                                         selection_mode="availability")
    assert df_q["gflc_phase_obs_used"][0] == "L2W,L1C"
    assert df_a["gflc_phase_obs_used"][0] == "L2W,L1L"


def test_gps_l2_prefers_w_over_l2c():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs = _gps_obs({"G01": {o: 40 for o in ["L1C", "C1C", "L2W", "C2W", "L2X", "C2X"]}})
    df_lc = calculate_linear_combinations(obs, ctx)
    assert df_lc["gflc_phase_obs_used"][0] == "L2W,L1C"
    assert df_lc["gflc_code_obs_used"][0] == "C2W,C1C"


def test_beidou_selection_is_per_satellite():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["C"])
    epoch = datetime(2023, 1, 1, 0, 0, 0)
    obs_df = pl.DataFrame(
        {
            "epoch": [epoch] * 12,
            "sv": ["C01"] * 6 + ["C02"] * 6,
            "observable": [
                "L1I",
                "L5Q",
                "C1I",
                "C5Q",
                "L1X",
                "C1X",
                "L1I",
                "L7I",
                "C1I",
                "C7I",
                "L1X",
                "C1X",
            ],
            "value": [
                1000.0,
                800.0,
                20_000_000.0,
                20_000_010.0,
                1000.1,
                20_000_000.1,
                1100.0,
                900.0,
                21_000_000.0,
                21_000_010.0,
                1100.1,
                21_000_000.1,
            ],
        }
    )

    df_lc = calculate_linear_combinations(obs_df, ctx, selection_mode="quality")

    assert not df_lc.is_empty()
    assert set(df_lc["sv"]) == {"C01", "C02"}
    assert ctx.freq_meta["C"] == {
        "C01": (1176.45, 1575.42),
        "C02": (1207.14, 1575.42),
    }


def test_extract_arcs_accepts_per_satellite_beidou_freq_meta():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["C"])
    ctx.freq_meta["C"] = {
        "C01": (1176.45, 1561.098),
        "C02": (1207.14, 1561.098),
    }

    epochs = [
        datetime(2023, 1, 1, 0, 0, 0),
        datetime(2023, 1, 1, 0, 0, 30),
        datetime(2023, 1, 1, 0, 1, 0),
    ]
    df = pl.DataFrame(
        {
            "epoch": epochs * 2,
            "sv": ["C01"] * 3 + ["C02"] * 3,
            "gflc_phase": [10.0, 10.2, 10.4, 20.0, 20.2, 20.4],
            "gflc_code": [11.0, 11.2, 11.4, 21.0, 21.2, 21.4],
            "mw": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            "ele": [45.0] * 6,
        }
    )

    result = extract_arcs(df, ctx, min_arc_duration=timedelta(0), max_gap=timedelta(minutes=1))

    assert not result.is_empty()
    assert "gflc_levelled" in result.columns
    assert result.filter(pl.col("id_arc_valid").is_not_null()).height == 6


def _levelling_input():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    ctx.freq_meta["G"] = (1575.42, 1227.60)
    epochs = [datetime(2023, 1, 1, 0, 0, 30 * i) for i in range(2)] + [
        datetime(2023, 1, 1, 0, 1, 0)
    ]
    # phase - code = [-1, -1, -4]: the low-elevation sample is the outlier
    df = pl.DataFrame(
        {
            "epoch": epochs,
            "sv": ["G01"] * 3,
            "gflc_phase": [10.0, 10.0, 10.0],
            "gflc_code": [11.0, 11.0, 14.0],
            "mw": [1.0, 1.0, 1.0],
            "ele": [90.0, 90.0, 30.0],
        }
    )
    return df, ctx


def test_extract_arcs_levelling_downweights_low_elevation():
    df, ctx = _levelling_input()
    kw = dict(min_arc_duration=timedelta(0), max_gap=timedelta(minutes=1), threshold_jump=100.0)

    out = extract_arcs(df, ctx, **kw)

    # sin² weights (1, 1, 0.25) on phase - code (-1, -1, -4) give offset = -3/2.25 = -4/3
    assert out["gflc_levelled"][0] == pytest.approx(10.0 + (1 + 1 + 0.25 * 4) / 2.25)


def test_extract_arcs_requires_ele():
    df, ctx = _levelling_input()
    with pytest.raises(ValueError, match="ele"):
        extract_arcs(df.drop("ele"), ctx, min_arc_duration=timedelta(0), max_gap=timedelta(minutes=1))


def test_extract_arcs_level_weighting_is_deprecated_and_ignored():
    df, ctx = _levelling_input()
    kw = dict(min_arc_duration=timedelta(0), max_gap=timedelta(minutes=1), threshold_jump=100.0)
    with pytest.warns(DeprecationWarning, match="level_weighting"):
        old = extract_arcs(df, ctx, level_weighting="sin2", **kw)
    assert old["gflc_levelled"].to_list() == extract_arcs(df, ctx, **kw)["gflc_levelled"].to_list()


def test_obs_overrides_force_exact_phase_and_code_observables():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 8,
            "sv": ["G01"] * 8,
            "observable": ["L1C", "L1P", "L2W", "L2X", "C1C", "C1X", "C2W", "C2X"],
            "value": [
                1000.0,
                1000.5,
                800.0,
                800.5,
                20_000_000.0,
                20_000_001.0,
                20_000_010.0,
                20_000_011.0,
            ],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df,
        ctx,
        combinations=["gflc_phase", "gflc_code"],
        obs_overrides={"G01": {"phase": ("L1P", "L2X"), "code": ("C1X", "C2W")}},
    )

    assert not df_lc.is_empty()
    # Bands ordered by frequency: L2 (1227.6) first, L1 (1575.42) second
    assert df_lc["gflc_phase_obs_used"].to_list() == ["L2X,L1P"]
    assert df_lc["gflc_code_obs_used"].to_list() == ["C2W,C1X"]
    assert ctx.freq_meta["G"] == {"G01": (1227.6, 1575.42)}


def test_obs_overrides_skip_sv_when_a_channel_is_missing():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 4,
            "sv": ["G01"] * 4,
            "observable": ["L1P", "L2X", "C1X", "C2W"],
            "value": [1000.0, 800.0, 20_000_000.0, 20_000_010.0],
        }
    )

    # Request L1C for phase, which is absent -> sv must be skipped
    df_lc = calculate_linear_combinations(
        obs_df,
        ctx,
        combinations=["gflc_phase", "gflc_code"],
        obs_overrides={"G01": {"phase": ("L1C", "L2X"), "code": ("C1X", "C2W")}},
    )

    assert df_lc.is_empty()


def test_obs_overrides_only_affect_listed_satellites():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 8,
            "sv": ["G01"] * 4 + ["G02"] * 4,
            "observable": [
                "L1P",
                "L2X",
                "C1X",
                "C2W",
                "L1C",
                "L2W",
                "C1C",
                "C2W",
            ],
            "value": [
                1000.0,
                800.0,
                20_000_000.0,
                20_000_010.0,
                1100.0,
                900.0,
                21_000_000.0,
                21_000_010.0,
            ],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df,
        ctx,
        combinations=["gflc_code"],
        obs_overrides={"G01": {"phase": ("L1P", "L2X"), "code": ("C1X", "C2W")}},
    )

    used = dict(zip(df_lc["sv"], df_lc["gflc_code_obs_used"]))
    assert used["G01"] == "C2W,C1X"
    # G02 has no override -> normal selection still applies
    assert used["G02"] == "C2W,C1C"


def test_obs_overrides_and_band_overrides_are_mutually_exclusive():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1, 0, 0, 0)] * 4,
            "sv": ["G01"] * 4,
            "observable": ["L1P", "L2X", "C1X", "C2W"],
            "value": [1000.0, 800.0, 20_000_000.0, 20_000_010.0],
        }
    )

    with pytest.raises(ValueError):
        calculate_linear_combinations(
            obs_df,
            ctx,
            band_overrides={"G": ("L1", "L2")},
            obs_overrides={"G01": {"phase": ("L1P", "L2X"), "code": ("C1X", "C2W")}},
        )


def test_beidou_band_override_is_applied_per_satellite():
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["C"])
    epoch = datetime(2023, 1, 1, 0, 0, 0)
    obs_df = pl.DataFrame(
        {
            "epoch": [epoch] * 8,
            "sv": ["C01"] * 4 + ["C02"] * 4,
            "observable": ["L1I", "L5Q", "C1I", "C5Q", "L1I", "L7I", "C1I", "C7I"],
            "value": [
                1000.0,
                800.0,
                20_000_000.0,
                20_000_010.0,
                1100.0,
                900.0,
                21_000_000.0,
                21_000_010.0,
            ],
        }
    )

    df_lc = calculate_linear_combinations(
        obs_df,
        ctx,
        selection_mode="quality",
        band_overrides={"C": ("L1", "L7")},
    )

    assert not df_lc.is_empty()
    assert set(df_lc["sv"]) == {"C02"}
    assert ctx.freq_meta["C"] == {"C02": (1207.14, 1575.42)}


def test_glonass_gflc_uses_full_precision_and_skips_unknown_channel():
    """GLONASS frequencies depend on the channel; computing them in float32
    shifts GFLC by tens of TECU. A satellite with no channel is left out,
    without crashing the whole run."""
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["R"])
    ctx.glonass_channels = {"R01": -7}
    values = {"L1C": 1.2e8, "L2C": 0.95e8, "C1C": 22_000_000.0, "C2C": 22_000_005.0}
    obs_df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1)] * 8,
            "sv": ["R01"] * 4 + ["R02"] * 4,
            "observable": list(values) * 2,
            "value": list(values.values()) * 2,
        }
    )

    df_lc = calculate_linear_combinations(obs_df, ctx, combinations=["gflc_phase"])

    r01 = df_lc.filter(pl.col("sv") == "R01").row(0, named=True)
    k, c = -7, 299_792_458.0
    freqs = {"1": (1602 + k * 0.5625) * 1e6, "2": (1246 + k * 0.4375) * 1e6}
    p1, p2 = r01["gflc_phase_obs_used"].split(",")
    f1, f2 = freqs[p1[1]], freqs[p2[1]]
    expected = (
        (values[p1] * c / f1 - values[p2] * c / f2)
        * (1 / 40.308) * (f1**2 * f2**2) / (f1**2 - f2**2) / 1e16
    )
    assert r01["gflc_phase"] == pytest.approx(expected, abs=1e-6)
    assert "R02" not in df_lc["sv"].to_list()


@pytest.mark.parametrize("step_s", [1, 30])
def test_extract_arcs_min_duration_is_independent_of_sampling(step_s):
    """A 10-minute arc is kept with a 5-minute minimum and dropped with a
    15-minute one, whatever the sampling rate."""
    ctx = GNSSContext((0.0, 0.0, 0.0), "TEST", "3.04", systems=["G"])
    ctx.freq_meta["G"] = (1575.42, 1227.60)
    n = 600 // step_s + 1
    df = pl.DataFrame(
        {
            "epoch": [datetime(2023, 1, 1) + timedelta(seconds=step_s * i) for i in range(n)],
            "sv": ["G01"] * n,
            "gflc_phase": [10.0] * n,
            "gflc_code": [11.0] * n,
            "mw": [1.0] * n,
            "ele": [45.0] * n,
        }
    )
    kw = dict(max_gap=timedelta(seconds=2 * step_s), threshold_jump=100.0)
    kept = extract_arcs(df, ctx, min_arc_duration=timedelta(minutes=5), **kw)
    dropped = extract_arcs(df, ctx, min_arc_duration=timedelta(minutes=15), **kw)
    assert kept["id_arc_valid"].null_count() == 0
    assert dropped["id_arc_valid"].null_count() == dropped.height


def test_extract_arcs_min_arc_length_is_deprecated_but_works(recwarn):
    df, ctx = _levelling_input()
    kw = dict(max_gap=timedelta(minutes=1), threshold_jump=100.0)
    with pytest.warns(DeprecationWarning, match="min_arc_length"):
        kept = extract_arcs(df, ctx, min_arc_length=3, **kw)
    with pytest.warns(DeprecationWarning):
        dropped = extract_arcs(df, ctx, min_arc_length=4, **kw)
    assert kept["id_arc_valid"].null_count() == 0
    assert dropped["id_arc_valid"].null_count() == dropped.height
