import numpy as np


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


def orbit_ode(t, y, mu, r_earth=None, j2=0.0):
    r = y[:3]
    v = y[3:]

    a = accel_two_body(r, mu)
    if j2 != 0.0 and r_earth is not None:
        a += accel_j2(r, mu, r_earth, j2)

    return np.concatenate((v, a))

