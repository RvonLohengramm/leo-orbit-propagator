import numpy as np
from src.dynamics import two_body_ode
from src.propagator import propagate_orbit
from src.constants import MU_EARTH, R_EARTH
from src.plotting import plot_orbit_3d

altitude = 400.0 #km
inc = np.radians(51.6)
r0_mag = R_EARTH + altitude
v0_mag = np.sqrt(MU_EARTH/r0_mag)
T = 2 * np.pi * np.sqrt(r0_mag**3 / MU_EARTH)  # Orbital period in seconds

r0 = np.array([r0_mag, 0.0, 0.0])  # Initial position in km
v0 = np.array([0.0, v0_mag * np.cos(inc), v0_mag * np.sin(inc)])  # Initial velocity in km/s
t_span = (0.0, 3*T)  # Time span in seconds
t_eval = np.linspace(0.0, 3*T, int(3*T/10)) # Save solution

t, y = propagate_orbit(two_body_ode, np.concatenate((r0, v0)), t_span, t_eval, args=(MU_EARTH,))

r = y[:3, :]
v = y[3:, :]
r_norm = np.linalg.norm(r, axis=0)
v_norm = np.linalg.norm(v, axis=0)
energy = 0.5 * v_norm**2 - MU_EARTH / r_norm

print("Relative error in energy conservation:", np.max(np.abs(energy - energy[0])) / np.abs(energy[0]))
print("Final position (km):", y[:3, -1])
print("Final velocity (km/s):", y[3:, -1])

plot_orbit_3d(r, R_EARTH, save_path="figures/two_body_leo.png")