import numpy as np


def eci_to_ecef(r_eci, t, omega_earth, theta0=0.0):
    """Convert ECI position vectors (3, N) to ECEF at times t (N seconds)."""
    r_eci = np.asarray(r_eci, dtype=float)
    t = np.asarray(t, dtype=float)
    if r_eci.ndim != 2 or r_eci.shape[0] != 3:
        raise ValueError("r_eci must have shape (3, N).")
    if t.ndim != 1 or t.size != r_eci.shape[1]:
        raise ValueError("t must have shape (N,) matching r_eci.")

    theta = theta0 + omega_earth * t
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    x_ecef = cos_t * r_eci[0] + sin_t * r_eci[1]
    y_ecef = -sin_t * r_eci[0] + cos_t * r_eci[1]
    return np.vstack((x_ecef, y_ecef, r_eci[2]))


def ecef_to_latlon(r_ecef):
    """Return spherical geocentric latitude and longitude in degrees."""
    r_ecef = np.asarray(r_ecef, dtype=float)
    if r_ecef.ndim != 2 or r_ecef.shape[0] != 3:
        raise ValueError("r_ecef must have shape (3, N).")

    r_norm = np.linalg.norm(r_ecef, axis=0)
    if np.any(r_norm == 0.0):
        raise ValueError("ECEF position vectors must have nonzero magnitude.")

    lat = np.arcsin(np.clip(r_ecef[2] / r_norm, -1.0, 1.0))
    lon = np.arctan2(r_ecef[1], r_ecef[0])
    return np.degrees(lat), np.degrees(lon)
