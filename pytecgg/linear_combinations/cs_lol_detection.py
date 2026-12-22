import math
from typing import Literal, Optional
from datetime import timedelta

import numpy as np
import polars as pl

from .constants import FREQ_BANDS, C, PHASE_FREQ_PRIORITY


# Level-shift check: epochs compared on each side of a point (fewer near the ends of
# a stretch, never less than the minimum), and the smallest shift [wide-lane cycles]
# and number of sigmas it must exceed. Chosen on 30 s data
_SHIFT_WINDOW = 10
_SHIFT_MIN_EPOCHS = 4
_SHIFT_MIN_CYCLES = 0.6
_SHIFT_SIGMAS = 5.0


def _level_shift(x: np.ndarray) -> np.ndarray:
    """Median of the epochs from each one on, minus the median of those before it."""
    n = _SHIFT_WINDOW
    padded = np.full(len(x) + 2 * n, np.nan)
    padded[n:-n] = x
    # NaN sorts last, so the first `count` values of each row are the valid ones
    windows = np.sort(np.lib.stride_tricks.sliding_window_view(padded, n), axis=1)
    rows = np.arange(len(windows))
    count = np.minimum(np.minimum(rows, rows[::-1]), n)
    median = (windows[rows, (count - 1) // 2] + windows[rows, np.minimum(count // 2, n - 1)]) / 2
    median[count < _SHIFT_MIN_EPOCHS] = np.nan
    return median[n : n + len(x)] - median[: len(x)]


def _find_level_shifts(
    mw: np.ndarray, gflc: np.ndarray, gf1: float, gf2: float
) -> tuple[list[int], list[tuple[int, int]]]:
    """
    Find slips too small for the epoch-by-epoch test, from the level they leave behind

    A shift counts as a slip only if the phase GFLC steps at the same place, in the same
    direction and by the size of a slip on one frequency: slow code multipath moves the
    Melbourne-Wübbena level too, but not the phase.

    Parameters:
        mw (np.ndarray): Melbourne-Wübbena values [wide-lane cycles], one continuous stretch
        gflc (np.ndarray): Phase GFLC [TECU] at the same epochs
        gf1 (float): GFLC change for one cycle on the first frequency [TECU]
        gf2 (float): GFLC change for one cycle on the second frequency [TECU]

    Returns:
        tuple: indices of single slips, and (first, last) indices of bursts, i.e. several
            slips too close to be told apart
    """
    singles, bursts = [], []
    n = _SHIFT_WINDOW
    if len(mw) < n + _SHIFT_MIN_EPOCHS:
        return singles, bursts

    shift = _level_shift(mw)
    centre = np.nanmedian(shift)
    sigma = 1.4826 * np.nanmedian(np.abs(shift - centre))
    threshold = max(_SHIFT_MIN_CYCLES, _SHIFT_SIGMAS * sigma)
    if np.nanmax(np.abs(shift)) <= threshold:
        return singles, bursts

    gf_small, gf_large = sorted((abs(gf1), abs(gf2)))
    d_gflc = np.diff(gflc, prepend=gflc[0])
    mw = mw.copy()  # slips found are removed from it as we go
    todo = [(0, len(mw))]
    while todo:
        lo, hi = todo.pop()
        x = mw[lo:hi]
        if len(x) < n + _SHIFT_MIN_EPOCHS:
            continue
        d_gf = d_gflc[lo:hi]
        blocked = np.zeros(len(x), dtype=bool)
        shift = _level_shift(x)
        while True:
            size = np.where(blocked | np.isnan(shift), 0.0, np.abs(shift))
            i = int(size.argmax())
            if size[i] <= threshold:
                break
            sign = np.sign(shift[i])
            cycles = max(1, round(size[i]))
            # GFLC steps next to the shift, beyond the local trend and in its direction
            near = slice(max(1, i - n // 2), i + n // 2 + 1)
            trend = np.median(d_gf[max(1, i - n) : i + n + 1])
            steps = (d_gf[near] - trend) * sign * np.sign(gf2)
            t = near.start + int(steps.argmax())
            gf_min, gf_max = 0.5 * cycles * gf_small, 1.5 * cycles * gf_large

            at_t = np.median(x[t : t + 3]) - np.median(x[max(0, t - 3) : t])
            if cycles == 1 or abs(shift[i] - at_t) < 0.6:
                # Each epoch can be flagged once, or the loop might not end
                if (
                    lo + t not in singles
                    and abs(size[i] - cycles) < 0.35
                    and gf_min <= steps.max() <= gf_max
                ):
                    singles.append(lo + t)
                    x[t:] -= sign * cycles
                    blocked[max(0, t - 2) : t + 3] = True
                    shift = _level_shift(x)
                    continue
            elif gf_min <= steps.sum() <= 2 * gf_max:
                # Burst: from the first epoch off the old level to the last not yet on the new one
                start = max(0, i - n)
                around = x[start : i + n]
                on_old = start + np.flatnonzero(np.abs(around - np.median(x[start:i])) < 0.5)
                on_new = start + np.flatnonzero(np.abs(around - np.median(x[i : i + n])) < 0.5)
                on_old, on_new = on_old[on_old < i], on_new[on_new >= i]
                first = int(on_old[-1]) + 1 if len(on_old) else i
                last = max(first, int(on_new[0]) - 1 if len(on_new) else i)
                bursts.append((lo + first, lo + last))
                todo += [(lo, lo + first), (lo + last + 1, hi)]
                break
            blocked[max(0, i - n // 2) : i + n // 2 + 1] = True
    return singles, bursts


def _flag_level_shifts(
    df_sv: pl.DataFrame,
    f1: float,
    f2: float,
    is_loss_of_lock: list[bool],
    is_cycle_slip: list[Optional[bool]],
) -> None:
    """Add the slips found by `_find_level_shifts` to one satellite's flags, in place."""
    pr_to_tec = (1 / 40.308) * (f1**2 * f2**2) / (f1**2 - f2**2) / 1e16
    mw = df_sv["mw"].cast(pl.Float64).to_numpy() / (C / (f1 - f2))
    gflc = df_sv["gflc_phase"].cast(pl.Float64).to_numpy()
    lol = np.array(is_loss_of_lock)
    slip = np.array([bool(s) for s in is_cycle_slip])
    usable = ~lol & np.isfinite(mw) & np.isfinite(gflc)

    # Continuous stretches: a break starts at each unusable epoch, after it, and at each slip
    starts = np.flatnonzero(usable & (slip | ~np.append(False, usable[:-1])))
    ends = np.flatnonzero(usable & np.append(slip[1:] | ~usable[1:], True)) + 1
    for a, b in zip(starts, ends):
        singles, bursts = _find_level_shifts(
            mw[a:b], gflc[a:b], pr_to_tec * C / f1, pr_to_tec * C / f2
        )
        for t in singles:
            is_cycle_slip[a + t] = True
        for first, last in bursts:
            for k in range(a + first, a + last + 1):
                is_loss_of_lock[k], is_cycle_slip[k] = True, None
            # The next epoch starts a new arc: nothing to repair there
            if a + last + 1 < len(is_cycle_slip) and is_cycle_slip[a + last + 1]:
                is_cycle_slip[a + last + 1] = False


def _infer_temporal_resolution(df: pl.DataFrame) -> timedelta:
    epochs = df.get_column("epoch")
    return epochs.unique().sort().diff().drop_nulls().mode()[0]


def detect_cs_lol(
    df: pl.DataFrame,
    system: Literal["G", "E", "C", "R", "J"],
    threshold_std: float = 5.0,
    threshold_abs: float = 1.0,
    max_gap: timedelta = None,
    glonass_freq: Optional[dict[str, int]] = None,
    satellite_freq: Optional[dict[str, tuple[float, float]]] = None,
    f1: Optional[float] = None,
    f2: Optional[float] = None,
    threshold_out: float = 4.0,
    guard: int = 3,
) -> pl.DataFrame:
    """
    Detect cycle slip (CS) and loss-of-lock (LoL) in GNSS observations using
    Melbourne-Wübbena combination

    Parameters:
        df (pl.DataFrame): DataFrame containing GNSS observation data with Melbourne-Wübbena values
        system (Literal["G", "E", "C", "R", "J"]): GNSS system identifier
        threshold_std (float): Threshold in standard deviations for CS detection (default: 5.0)
        threshold_abs (float): Absolute threshold in meters for CS detection (default: 1.0, about one
            GPS wide-lane cycle)
        max_gap (timedelta): Maximum allowed time gap between observations before declaring
            LoL (default: inferred from df's temporal resolution)
        glonass_freq (dict[str, int], optional): Frequency mapping for GLONASS satellites
        satellite_freq (dict[str, tuple[float, float]], optional): Per-satellite
            frequency mapping for non-GLONASS systems, in Hz
        f1 (float or pl.Series, optional): Frequency of the first band (Hz)
        f2 (float or pl.Series, optional): Frequency of the second band (Hz)
        threshold_out (float): Values further than this many standard deviations from the
            running mean, and not flagged as a slip, are left out of the mean and sigma
            (default: 4.0)
        guard (int): After this many consecutive left-out values, the next one restarts the
            mean (a level change, not flagged) (default: 3)

    Returns:
        pl.DataFrame: DataFrame with CS and LoL detections, containing:
            - epoch: Observation timestamp
            - sv: Satellite PRN number
            - is_loss_of_lock: Boolean indicating LoL (or satellite setting)
            - is_cycle_slip: Boolean indicating CS (None, when LoL occurs)

    Notes:
        This function implements a CS detection algorithm based on the Melbourne-Wübbena
        combination, following the methodology described in:
        ESA Navipedia (https://gssc.esa.int/navipedia/index.php?title=Detector_based_in_code_and_carrier_phase_data:_The_Melbourne-W%C3%BCbbena_combination)

        Two changes keep closely spaced slips from hiding each other: after a slip the
        running sigma carries over (it is not reset to half a wide-lane wavelength), and
        outliers are left out of the running mean and sigma.

        If `df` also has the `gflc_phase` column, a second check looks for slips too small
        for the test above, by comparing the median level of the 10 epochs before and after
        each one. Single slips are flagged as CS. Several slips in a row (a burst, typical of
        plasma bubbles) cannot be repaired reliably and are flagged as LoL.
    """
    if system == "R" and glonass_freq is None:
        raise ValueError("glonass_freq is required for GLONASS processing")

    if system != "R" and satellite_freq is None and (f1 is None or f2 is None):
        # Fallback to defaults from constants if frequencies are not provided
        band2, band1 = PHASE_FREQ_PRIORITY[system][0]
        f1 = FREQ_BANDS[system][band1]
        f2 = FREQ_BANDS[system][band2]

    if max_gap is None:
        max_gap = _infer_temporal_resolution(df)
    max_gap_us = max_gap // timedelta(microseconds=1)

    result = []

    # The level-shift check needs the phase GFLC as well
    check_shifts = "gflc_phase" in df.columns
    cols = ["epoch", "sv", "mw"] + (["gflc_phase"] if check_shifts else [])

    for df_sv in df.select(cols).sort("sv", "epoch").partition_by("sv"):
        sv = df_sv["sv"][0]
        if system == "R":
            n = glonass_freq.get(sv)
            freqs = None if n is None else (FREQ_BANDS["R"]["L1"](n), FREQ_BANDS["R"]["L2"](n))
        elif satellite_freq is not None:
            freqs = satellite_freq.get(sv)
        else:
            freqs = (f1, f2)
        if freqs is None:
            continue
        # Initial sigma: half a wide-lane wavelength
        sigma2_0 = (C / (freqs[0] - freqs[1]) / 2) ** 2

        is_loss_of_lock, is_cycle_slip = [], []
        k = 0  # epochs in the running mean; 0 = restart from the next valid one
        n_out = 0  # consecutive outliers kept out of the running mean
        mean = sigma2 = mw_prev = 0.0
        sigma2_kept = None  # sigma before the last slip, reused after it
        last_valid_epoch = None

        # Plain Python numbers: much faster than rows or numpy scalars in this loop
        for epoch, mw in zip(df_sv["epoch"].dt.epoch("us").to_list(), df_sv["mw"].to_list()):
            # Loss of lock: Melbourne-Wübbena value missing, or gap / satellite setting
            gap = last_valid_epoch is not None and epoch - last_valid_epoch > max_gap_us
            if mw is not None:
                last_valid_epoch = epoch
            if mw is None or gap:
                is_loss_of_lock.append(True)
                is_cycle_slip.append(None)
                k = 0
                sigma2_kept = None
                continue

            slip = False
            if k == 0:
                mean, k, n_out = mw, 1, 0
                sigma2 = sigma2_0 if sigma2_kept is None else sigma2_kept
            elif (
                abs(mw - mean) > threshold_std * math.sqrt(sigma2)
                and abs(mw - mw_prev) > threshold_abs
            ):
                slip = True
                k = 0
                # Keep sigma: resetting it to sigma2_0 widens the band and hides a slip that follows
                sigma2_kept = sigma2
            elif abs(mw - mean) > threshold_out * math.sqrt(sigma2):
                # Outlier: kept out of mean and sigma; after `guard` of them, a level change
                n_out += 1
                if n_out > guard:
                    mean, k, n_out = mw, 1, 0
            else:
                n_out = 0
                sigma2 = (k * sigma2 + (mw - mean) ** 2) / (k + 1)
                mean = (k * mean + mw) / (k + 1)
                k += 1
            mw_prev = mw
            is_loss_of_lock.append(False)
            is_cycle_slip.append(slip)

        if check_shifts:
            _flag_level_shifts(df_sv, *freqs, is_loss_of_lock, is_cycle_slip)

        result.append(
            df_sv.select(
                "epoch",
                "sv",
                pl.Series("is_loss_of_lock", is_loss_of_lock, dtype=pl.Boolean),
                pl.Series("is_cycle_slip", is_cycle_slip, dtype=pl.Boolean),
            )
        )

    if not result:
        return pl.DataFrame(
            schema={
                "epoch": df.schema["epoch"],
                "sv": df.schema["sv"],
                "is_loss_of_lock": pl.Boolean,
                "is_cycle_slip": pl.Boolean,
            }
        )
    return pl.concat(result)
