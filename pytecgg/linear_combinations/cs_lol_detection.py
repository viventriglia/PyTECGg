import math
from typing import Literal, Optional
from datetime import timedelta

import polars as pl

from .constants import FREQ_BANDS, C, PHASE_FREQ_PRIORITY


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

    for df_sv in df.select("epoch", "sv", "mw").sort("sv", "epoch").partition_by("sv"):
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
