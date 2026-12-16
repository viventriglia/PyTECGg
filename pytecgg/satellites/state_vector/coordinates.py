import numpy as np

from ..constants import GNSS_CONSTANTS
from .orbits import _get_gmst, _glonass_acceleration

# Over the longest propagation allowed (45 min), 20 steps stay within 2 cm of a
# 400-step solution; the GLONASS broadcast orbit itself is only good to metres
N_STEPS = 20


def _rotate_z(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate the (3, n) vectors ``v`` about the Z axis by ``angle`` [rad]."""
    cos, sin = np.cos(angle), np.sin(angle)
    return np.stack([cos * v[0] - sin * v[1], sin * v[0] + cos * v[1], v[2]])


def _state_vector_satellite_coordinates(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    eph_unix_s: np.ndarray,
    delta_s: np.ndarray,
) -> np.ndarray:
    """
    Compute the Earth-Centered Earth-Fixed (ECEF) coordinates of GLONASS
    satellites, propagating all the broadcast state vectors together with a
    fixed-step 4th-order Runge-Kutta integration.

    Parameters
    ----------
    pos, vel, acc : np.ndarray
        Broadcast ECEF position [m], velocity [m/s] and lunisolar acceleration
        [m/s²], each of shape (3, n)
    eph_unix_s : np.ndarray
        Ephemeris epochs (UTC) as UNIX times [s]
    delta_s : np.ndarray
        Time from the ephemeris epoch to the observation [s], of either sign

    Returns
    -------
    np.ndarray
        ECEF positions [m], of shape (n, 3); rows with invalid input are not finite
    """
    const = GNSS_CONSTANTS["GLONASS"]

    # Inertial coordinates at ephemeris time
    theta = _get_gmst(eph_unix_s) + const.we * (eph_unix_s % 86400)
    r = _rotate_z(pos, theta)
    v = _rotate_z(vel, theta) + const.we * np.stack([-r[1], r[0], np.zeros_like(r[0])])
    # The lunisolar term is broadcast in ECEF too (GLONASS ICD 5.1, A.3.1.1)
    acc_inertial = _rotate_z(acc, theta)

    def accel(r: np.ndarray) -> np.ndarray:
        return _glonass_acceleration(r, acc_inertial, const.gm, const.c20, const.a)

    h = delta_s / N_STEPS
    # Invalid records give non-finite positions, which the caller reports
    with np.errstate(all="ignore"):
        for _ in range(N_STEPS):
            a1 = accel(r)
            v2 = v + h / 2 * a1
            a2 = accel(r + h / 2 * v)
            v3 = v + h / 2 * a2
            a3 = accel(r + h / 2 * v2)
            v4 = v + h * a3
            a4 = accel(r + h * v3)
            r = r + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
            v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)

    # Rotate back to ECEF after delta_s
    return _rotate_z(r, -(theta + const.we * delta_s)).T
