import numpy as np
from src.dynamics import orbit_ode
from src.propagator import propagate_orbit
from src.constants import MU_EARTH, R_EARTH, J2_EARTH
from src.plotting import plot_orbit_3d, plot_orbit_drift

altitude = 400.0 #km
inc = np.radians(51.6)
r0_mag = R_EARTH + altitude
v0_mag = np.sqrt(MU_EARTH/r0_mag)
T = 2 * np.pi * np.sqrt(r0_mag**3 / MU_EARTH)  # Orbital period in seconds

r0 = np.array([r0_mag, 0.0, 0.0])  # Initial position in km
v0 = np.array([0.0, v0_mag * np.cos(inc), v0_mag * np.sin(inc)])  # Initial velocity in km/s
t_span = (0.0, 86400.0)  # Time span in seconds
t_eval = np.linspace(0.0, 86400.0, 1441) # Save solution


y0 = np.concatenate((r0, v0))

_, y_2body = propagate_orbit(orbit_ode, y0, t_span, t_eval, args=(MU_EARTH,))
_, y_j2 = propagate_orbit(orbit_ode, y0, t_span, t_eval, args=(MU_EARTH, R_EARTH, J2_EARTH),)

r_2body = y_2body[:3, :]
r_j2 = y_j2[:3, :]
pos_diff = np.linalg.norm(r_j2 - r_2body, axis=0)

print("Diferència de posició al final del dia (km):", pos_diff[-1])


r = r_j2
v = y_j2[3:, :]
r_norm = np.linalg.norm(r, axis=0)
v_norm = np.linalg.norm(v, axis=0)
energy = 0.5 * v_norm**2 - MU_EARTH / r_norm

print("Relative error in energy conservation:", np.max(np.abs(energy - energy[0])) / np.abs(energy[0]))
print("Final position (km):", r[:, -1])
print("Final velocity (km/s):", v[:, -1])

plot_orbit_3d(r_j2, R_EARTH, save_path="figures/two_body_leo.png")
plot_orbit_drift(t_eval, pos_diff, save_path="figures/j2_drift.png")