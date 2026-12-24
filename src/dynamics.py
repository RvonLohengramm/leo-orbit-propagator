import numpy as np

def two_body_ode(t, y, mu):
	"""Receive time, state [position, velocity], and gravitational parameter; return [velocity, acceleration]."""
	r = y[:3]
	v = y[3:]
	r_norm = np.linalg.norm(r)
	a = -mu * r / r_norm ** 3
	return np.concatenate((v, a))

