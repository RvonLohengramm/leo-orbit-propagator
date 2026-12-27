import matplotlib.pyplot as plt
import numpy as np


def plot_orbit_3d(r, r_earth, save_path=None):
    """Plot the 3D orbit trajectory and Earth."""

    longitude = np.linspace(0, 2 * np.pi, 100)
    latitude = np.linspace(0, np.pi, 50)
    longitude_grid, latitude_grid = np.meshgrid(longitude, latitude)

    x_earth = r_earth * np.cos(longitude_grid) * np.sin(latitude_grid)
    y_earth = r_earth * np.sin(longitude_grid) * np.sin(latitude_grid)
    z_earth = r_earth * np.cos(latitude_grid)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_surface(x_earth, y_earth, z_earth, color="royalblue", alpha=0.6)
    ax.plot(r[0], r[1], r[2], color="orangered", linewidth=2, label="LEO Orbit")

    max_range = np.max(np.abs(r)) * 1.1

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")
    ax.set_zlabel("Z [km]")
    ax.set_title("LEO Orbit Around Earth")
    ax.legend()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)

    plt.show()


def plot_drift_comparison(t, r_2body, r_j2, r_drag, save_path=None):
    time_hours = t / 3600.0
    drift_j2 = np.linalg.norm(r_j2 - r_2body, axis=0)
    drift_drag = np.linalg.norm(r_drag - r_j2, axis=0)
    drift_total = np.linalg.norm(r_drag - r_2body, axis=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    # Position-drift comparison
    ax.plot(time_hours, drift_j2, label="J₂ relative to two-body")
    ax.plot(time_hours, drift_drag, label="J₂ + drag relative to J₂")
    ax.plot(time_hours, drift_total, label="J₂ + drag relative to two-body")
    ax.set_xlabel("Time [hours]")
    ax.set_ylabel("Position separation [km]")
    ax.set_title("Position drift")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()


def plot_altitude_comparison(t, r_2body, r_j2, r_drag, r_earth, save_path=None):
    time_hours = t / 3600.0
    altitude_2body = np.linalg.norm(r_2body, axis=0) - r_earth
    altitude_j2 = np.linalg.norm(r_j2, axis=0) - r_earth
    altitude_drag = np.linalg.norm(r_drag, axis=0) - r_earth

    fig, ax = plt.subplots(figsize=(8, 5))
    # Altitude comparison
    ax.plot(time_hours, altitude_2body, label="Two-body")
    ax.plot(time_hours, altitude_j2, label="J₂")
    ax.plot(time_hours, altitude_drag, label="J₂ + drag")
    ax.set_xlabel("Time [hours]")
    ax.set_ylabel("Altitude [km]")
    ax.set_title("Altitude evolution")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()
