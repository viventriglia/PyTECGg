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
