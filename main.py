import numpy as np
from src.dynamics import two_body_ode
from src.propagator import propagate_orbit

r0 = np.array([7000.0, -12124.0, 0.0])  # Initial position in km
v0 = np.array([2.6679, 4.6210, 0.0])  # Initial velocity in km/s
t_span = (0.0, 3600)  # Time span in seconds
t_eval = np.linspace(0.0, 3600.0, 361) # Save solution every 10s
mu = 398600.0  # Gravitational parameter in km^3/s^2

t, y = propagate_orbit(two_body_ode, np.concatenate((r0, v0)), t_span, t_eval, args=(mu,))

print("Final position (km):", y[:3, -1])
print("Final velocity (km/s):", y[3:, -1])