import numpy as np

from src.constants import OMEGA_EARTH, RHO0, H0, SCALE_HEIGHT


def accel_two_body(r, mu):
    return -mu * r / np.linalg.norm(r) ** 3


def accel_j2(r, mu, r_earth, j2):
    r_norm = np.linalg.norm(r)
    z_r_sq = (r[2] / r_norm) ** 2
    factor = -1.5 * j2 * mu * r_earth**2 / r_norm**5

    return factor * np.array([
        r[0] * (1 - 5 * z_r_sq),
        r[1] * (1 - 5 * z_r_sq),
        r[2] * (3 - 5 * z_r_sq),
    ])


def atmospheric_density(altitude):
    return RHO0 * np.exp(-(altitude - H0) / SCALE_HEIGHT)


def accel_drag(r, v, r_earth, cd, area, mass):
    altitude = np.linalg.norm(r) - r_earth
    rho = atmospheric_density(altitude)

    omega_earth = np.array([0.0, 0.0, OMEGA_EARTH])
    v_rel = v - np.cross(omega_earth, r)
    v_rel_norm = np.linalg.norm(v_rel)

    if v_rel_norm == 0.0:
        return np.zeros(3)

    acceleration = (-0.5 * rho * cd * (area / mass) * v_rel_norm * v_rel * 1000.0)
    return acceleration


def orbit_ode(t, y, mu, r_earth=None, j2=0.0, drag_params=None):
    r = y[:3]
    v = y[3:]

    a = accel_two_body(r, mu)
    if j2 != 0.0 and r_earth is not None:
        a += accel_j2(r, mu, r_earth, j2)
    if drag_params is not None:
        cd = drag_params["cd"]
        area = drag_params["area"]
        mass = drag_params["mass"]
        a += accel_drag(r, v, r_earth, cd, area, mass)

    return np.concatenate((v, a))

