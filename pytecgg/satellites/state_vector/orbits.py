import numpy as np


def _glonass_acceleration(
    r: np.ndarray, ae: np.ndarray, gm: float, c20: float, a: float
) -> np.ndarray:
    """Inertial acceleration of GLONASS satellites [m/s²]: Earth gravity, zonal
    harmonic (J2) and the broadcast lunisolar term ``ae``. Arrays are (3, n)."""
    r_norm = np.sqrt((r**2).sum(axis=0))
    z_r2 = (r[2] / r_norm) ** 2

    zonal_term = 1.5 * c20 * gm * a**2 / r_norm**5
    zonal_factors = np.stack([1 - 5 * z_r2, 1 - 5 * z_r2, 3 - 5 * z_r2])

    return -gm * r / r_norm**3 + zonal_term * r * zonal_factors + ae


def _get_gmst(unix_s: np.ndarray) -> np.ndarray:
    """Greenwich Mean Sidereal Time [rad] at 0h UT of the day of each UNIX time
    (simplified version)"""
    jd = unix_s // 86400 + 2440587.5  # Convert to Julian Date
    t = (jd - 2451545.0) / 36525.0
    gmst = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t**2
        - t**3 / 38710000
    )
    return np.radians(gmst % 360)
