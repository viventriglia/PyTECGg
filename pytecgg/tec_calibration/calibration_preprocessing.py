import numpy as np
import polars as pl
from pymap3d import ecef2geodetic

from pytecgg.tec_calibration.modip import extract_modip


def _polynomial_expansion(
    modip_ipp: np.ndarray,
    modip_rec: np.ndarray,
    lat_ipp: np.ndarray,
    lon_ipp: np.ndarray,
    lat_rec: np.ndarray,
    lon_rec: np.ndarray,
    max_degree: int,
) -> np.ndarray:
    """
    Compute polynomial expansion terms for TEC modeling.

    The expansion combines the east offset of the ionospheric pierce point (IPP)
    from the receiver and the difference in modified dip latitude (MoDip).

    Parameters
    ----------
    modip_ipp : np.ndarray
        MoDip values at IPP
    modip_rec : np.ndarray
        MoDip values at the receiver position
    lat_ipp, lon_ipp : np.ndarray
        Latitudes and longitudes of IPP [degrees]
    lat_rec, lon_rec : np.ndarray
        Latitude and longitude of the receiver position [degrees]
    max_degree : int
        Maximum polynomial degree for MoDip terms

    Returns
    -------
    np.ndarray
        Matrix of polynomial expansion terms with shape (n_points, 2 + max_degree)
    """
    # East offset on the sphere (angular distance × sin(azimuth), degrees) instead of
    # the longitude difference: about Δlon·cos(lat) near the receiver, so degrees are
    # not stretched at high latitude, and finite for IPPs beyond the pole.
    p1, p2 = np.radians(lat_rec), np.radians(lat_ipp)
    d_lon = np.radians(lon_ipp - lon_rec)
    psi = np.arccos(
        np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(d_lon), -1, 1)
    )
    azimuth = np.arctan2(
        np.sin(d_lon) * np.cos(p2),
        np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(d_lon),
    )
    east = np.degrees(psi * np.sin(azimuth))
    delta_modip = modip_ipp - modip_rec

    # Plain polynomial [1, east, Δmodip, ..., Δmodip^max_degree], with no distance damping
    return np.column_stack(
        [np.ones_like(delta_modip), east]
        + [delta_modip**j for j in range(1, max_degree + 1)]
    )


def _mapping_function(elevation: np.ndarray, h_ipp: float) -> np.ndarray:
    """
    Compute the mapping function to convert slant to vertical TEC.

    Parameters
    ----------
    elevation : np.ndarray
        Satellite elevation angles [degrees]
    h_ipp : float
        Height of IPP [km]

    Returns
    -------
    np.ndarray
    """
    return np.cos(
        np.arcsin((6_371 / (6_371 + h_ipp / 1_000)) * np.cos(np.radians(elevation)))
    )


def _preprocessing(
    df: pl.DataFrame,
    receiver_position: tuple[float, float, float],
    h_ipp: float,
) -> pl.DataFrame:
    """
    Preprocess GNSS data for TEC modeling. Adds mapping function, vTEC, and
    MoDip parameters for both IPP and receiver positions.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with columns:
        - epoch: observation timestamps
        - ele: satellite elevation [degrees]
        - lon_ipp, lat_ipp: IPP coordinates [degrees]
        - gflc_levelled: levelled GFLC values
    receiver_position : tuple[float, float, float]
        Receiver position in ECEF coordinates (x, y, z) [meters].
    h_ipp : float
        Height of the ionospheric pierce point [m].

    Returns
    -------
    pl.DataFrame
        DataFrame with additional columns:
        - mapping: mapping function values
        - gflc_vert: vTEC estimates
        - modip_ipp, modip_rec: MoDip values (IPP and receiver)
        - lat_rec, lon_rec: receiver latitude and longitude [degrees]
    """
    year = df["epoch"][0].year

    modip_ipp = extract_modip(
        coords=(df["lon_ipp"].to_numpy(), df["lat_ipp"].to_numpy()),
        year=year,
        coord_type="geo",
    )
    modip_rec = extract_modip(coords=receiver_position, year=year, coord_type="ecef")[0]
    lat_rec, lon_rec, _ = ecef2geodetic(*receiver_position)

    mapping = _mapping_function(df["ele"].to_numpy(), h_ipp)
    gflc_vert = df["gflc_levelled"].to_numpy() * mapping

    return df.with_columns(
        [
            pl.Series("mapping", mapping),
            pl.Series("gflc_vert", gflc_vert),
            pl.Series("modip_ipp", modip_ipp),
            pl.lit(modip_rec).alias("modip_rec"),
            pl.lit(lat_rec).alias("lat_rec"),
            pl.lit(lon_rec).alias("lon_rec"),
        ]
    ).drop_nans()
