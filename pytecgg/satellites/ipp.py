from typing import Optional

import numpy as np
import polars as pl
from pymap3d import ecef2geodetic, ecef2aer

from .constants import RE
from pytecgg.context import GNSSContext


def calculate_ipp(
    df: pl.DataFrame,
    ctx: GNSSContext,
    min_elevation: Optional[float] = None,
) -> pl.DataFrame:
    """
    Calculate the Ionospheric Pierce Point (IPP) coordinates and satellite geometry.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame containing satellite ECEF coordinates ('sat_x', 'sat_y', 'sat_z').
    ctx : GNSSContext
        Context containing receiver position and IPP height.
    min_elevation : float, optional
        Minimum elevation angle in degrees. If provided, observations below
        this threshold are filtered out.

    Returns
    -------
    pl.DataFrame
        DataFrame with added columns: 'lat_ipp', 'lon_ipp', 'azi', 'ele'.
    """
    if df.is_empty():
        return df

    sat = df.select(["sat_x", "sat_y", "sat_z"]).to_numpy()
    rec = np.array(ctx.receiver_pos)
    los = sat - rec

    # Pierce point rec + t * los on the thin shell (a sphere). The receiver is inside
    # the shell, so the equation has one positive root, towards the satellite
    a = (los**2).sum(axis=1)
    b = 2 * los @ rec
    c = rec @ rec - (RE + ctx.h_ipp) ** 2
    t = (-b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    t[t > 1] = np.nan  # satellite below the shell

    lat_ipp, lon_ipp, _ = ecef2geodetic(*(rec + t[:, None] * los).T)
    azi, ele, _ = ecef2aer(*sat.T, *ecef2geodetic(*rec), deg=True)
    geometry = np.column_stack([lat_ipp, lon_ipp, azi, ele])
    geometry[np.isnan(t)] = np.nan

    df_result = df.with_columns(
        pl.Series(name, values)
        for name, values in zip(["lat_ipp", "lon_ipp", "azi", "ele"], geometry.T)
    )

    if min_elevation is not None:
        # fill_nan: NaN >= x is True in polars; null rows are dropped by filter
        df_result = df_result.filter(pl.col("ele").fill_nan(None) >= min_elevation)

    return df_result
