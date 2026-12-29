import numpy as np
from src.dynamics import orbit_ode
from src.propagator import propagate_orbit
from src.constants import J2_EARTH, MU_EARTH, OMEGA_EARTH, R_EARTH
from src.frames import ecef_to_latlon, eci_to_ecef
from src.orbits import LEO_ORBITS
from src.plotting import (
    plot_altitude_comparison,
    plot_drift_comparison,
    plot_ground_track,
    plot_orbit_3d,
)
from src.animation import animate_leo_orbits

altitude = 400.0 #km
inc = np.radians(51.6)
r0_mag = R_EARTH + altitude
v0_mag = np.sqrt(MU_EARTH/r0_mag)
T = 2 * np.pi * np.sqrt(r0_mag**3 / MU_EARTH)  # Orbital period in seconds

r0 = np.array([r0_mag, 0.0, 0.0])  # Initial position in km
v0 = np.array([0.0, v0_mag * np.cos(inc), v0_mag * np.sin(inc)])  # Initial velocity in km/s
t_span = (0.0, 3 * 86400.0)  # 3 days in seconds
t_eval = np.linspace(0.0, 3 * 86400.0, 4321)  # Save solution


y0 = np.concatenate((r0, v0))

_, y_2body = propagate_orbit(orbit_ode, y0, t_span, t_eval, args=(MU_EARTH,))
_, y_j2 = propagate_orbit(orbit_ode, y0, t_span, t_eval, args=(MU_EARTH, R_EARTH, J2_EARTH,))
drag_params = {"cd": 2.2, "area": 10.0, "mass": 500.0}
_, y_drag = propagate_orbit(orbit_ode, y0, t_span, t_eval, args=(MU_EARTH, R_EARTH, J2_EARTH, drag_params),)

r_2body = y_2body[:3, :]
r_j2 = y_j2[:3, :]
r_drag = y_drag[:3, :]
pos_diff = np.linalg.norm(r_drag - r_j2, axis=0)

print("Position difference J2 + drag at the end of 3 days (km):", pos_diff[-1])

alt_j2 = np.linalg.norm(r_j2, axis=0) - R_EARTH
alt_drag = np.linalg.norm(r_drag, axis=0) - R_EARTH
altitude_loss = alt_j2[-1] - alt_drag[-1]
print("Loss of altitude with drag at the end of 3 days (km):", altitude_loss)

r = r_j2
v = y_j2[3:, :]
r_norm = np.linalg.norm(r, axis=0)
v_norm = np.linalg.norm(v, axis=0)
energy = 0.5 * v_norm**2 - MU_EARTH / r_norm

print("Relative error in energy conservation:", np.max(np.abs(energy - energy[0])) / np.abs(energy[0]))
print("Final position (km):", r[:, -1])
print("Final velocity (km/s):", v[:, -1])

plot_drift_comparison(t_eval, r_2body, r_j2, r_drag, save_path="figures/position_drift_comparison.png",)
plot_altitude_comparison(t_eval, r_2body, r_j2, r_drag, R_EARTH, save_path="figures/altitude_comparison.png",)

orbit_periods = {
    orbit.name: 2.0
    * np.pi
    * np.sqrt((R_EARTH + orbit.altitude_km) ** 3 / MU_EARTH)
    for orbit in LEO_ORBITS.values()
}
ground_track_duration = 8.0 * max(orbit_periods.values())
ground_track_t_span = (0.0, ground_track_duration)
ground_track_t_eval = np.linspace(
    0.0, ground_track_duration, int(np.ceil(ground_track_duration / 60.0)) + 1
)

orbits_data = {}
for orbit in LEO_ORBITS.values():
    orbit_times, orbit_state = propagate_orbit(
        orbit_ode,
        orbit.initial_state(),
        ground_track_t_span,
        ground_track_t_eval,
        args=(MU_EARTH, R_EARTH, J2_EARTH, drag_params),
    )
    r_ecef = eci_to_ecef(orbit_state[:3], orbit_times, OMEGA_EARTH)
    latitude, longitude = ecef_to_latlon(r_ecef)
    orbits_data[orbit.name] = {
        "r_eci": orbit_state[:3],
        "r_ecef": r_ecef,
        "lat_deg": latitude,
        "lon_deg": longitude,
        "t": orbit_times,
        "period_s": orbit_periods[orbit.name],
        "inclination_deg": orbit.inclination_deg,
        "altitude_km": orbit.altitude_km,
    }

earth_texture = "data/earth_texture.jpg"
plot_ground_track(
    orbits_data,
    texture_path=earth_texture,
    save_path="figures/leo_ground_tracks.png",
)
plot_orbit_3d(
    orbits_data,
    R_EARTH,
    texture_path=earth_texture,
    save_path="figures/leo_orbits_3d.png",
)
animate_leo_orbits(
    orbits_data,
    texture_path=earth_texture,
    save_path="figures/leo_orbit_animation.gif",
)