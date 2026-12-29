from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ORBIT_COLORS = {
    "Equatorial": "tab:blue",
    "ISS": "tab:orange",
    "Polar": "tab:green",
    "SSO": "tab:red",
}


def _read_earth_texture(texture_path):
    with Image.open(texture_path) as image:
        return np.asarray(image.convert("RGB"))


def _add_textured_earth(ax, r_earth, texture):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 61)
    longitude = np.linspace(-np.pi, np.pi, 121)
    longitude_grid, latitude_grid = np.meshgrid(longitude, latitude)

    x_earth = r_earth * np.cos(latitude_grid) * np.cos(longitude_grid)
    y_earth = r_earth * np.cos(latitude_grid) * np.sin(longitude_grid)
    z_earth = r_earth * np.sin(latitude_grid)

    face_image = Image.fromarray(texture).resize(
        (longitude.size - 1, latitude.size - 1), Image.Resampling.BILINEAR
    )
    facecolors = np.flipud(np.asarray(face_image)).astype(float) / 255.0
    return ax.plot_surface(
        x_earth,
        y_earth,
        z_earth,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )


def _orbit_color(name, index):
    return ORBIT_COLORS.get(name, f"C{index % 10}")


def _orbit_label(name, orbit_data):
    inclination = orbit_data.get("inclination_deg")
    if inclination is None:
        return name
    return f"{name} (i={inclination:.1f} deg)"


def _save_figure(fig, save_path):
    if save_path is None:
        return
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def _validate_orbits_data(orbits_data):
    if not orbits_data:
        raise ValueError("orbits_data must contain at least one orbit.")
    for name, orbit_data in orbits_data.items():
        r_ecef = np.asarray(orbit_data["r_ecef"])
        lat = np.asarray(orbit_data["lat_deg"])
        lon = np.asarray(orbit_data["lon_deg"])
        if r_ecef.ndim != 2 or r_ecef.shape[0] != 3:
            raise ValueError(f"{name}: r_ecef must have shape (3, N).")
        if r_ecef.shape[1] == 0:
            raise ValueError(f"{name}: orbit data must contain at least one sample.")
        if lat.ndim != 1 or lon.ndim != 1:
            raise ValueError(f"{name}: latitude and longitude must have shape (N,).")
        if lat.size != r_ecef.shape[1] or lon.size != r_ecef.shape[1]:
            raise ValueError(f"{name}: position and ground-track lengths must match.")


def _split_antimeridian(lon, lat):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if lon.ndim != 1 or lat.ndim != 1 or lon.size != lat.size:
        raise ValueError("lon and lat must be one-dimensional arrays of equal length.")
    jumps = np.flatnonzero(np.abs(np.diff(lon)) > 180.0) + 1
    return np.insert(lon, jumps, np.nan), np.insert(lat, jumps, np.nan)


def plot_ground_track(
    orbits_data, texture_path="data/earth_texture.jpg", save_path=None
):
    """Plot orbit ground tracks over an equirectangular Earth texture."""
    _validate_orbits_data(orbits_data)
    texture = _read_earth_texture(texture_path)

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.imshow(
        texture,
        extent=(-180.0, 180.0, -90.0, 90.0),
        origin="upper",
        aspect="equal",
    )
    for index, (name, orbit_data) in enumerate(orbits_data.items()):
        lon, lat = _split_antimeridian(
            orbit_data["lon_deg"], orbit_data["lat_deg"]
        )
        ax.plot(
            lon,
            lat,
            color=_orbit_color(name, index),
            linewidth=1.3,
            label=_orbit_label(name, orbit_data),
        )

    ax.set(
        xlim=(-180.0, 180.0),
        ylim=(-90.0, 90.0),
        xlabel="Longitude [deg]",
        ylabel="Latitude [deg]",
        title="LEO ground tracks",
    )
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.grid(color="white", alpha=0.45, linewidth=0.6)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))
    _save_figure(fig, save_path)
    plt.show()
    return fig, ax


def plot_orbit_3d(
    orbits_data,
    r_earth,
    texture_path="data/earth_texture.jpg",
    save_path=None,
):
    """Plot one or more ECEF orbit trajectories around a textured Earth."""
    texture = _read_earth_texture(texture_path)
    if isinstance(orbits_data, dict):
        _validate_orbits_data(orbits_data)
        trajectories = list(orbits_data.items())
    else:
        r = np.asarray(orbits_data, dtype=float)
        if r.ndim != 2 or r.shape[0] != 3:
            raise ValueError("Orbit positions must have shape (3, N).")
        trajectories = [("LEO Orbit", {"r_ecef": r})]

    max_range = r_earth
    for _, orbit_data in trajectories:
        max_range = max(
            max_range,
            float(np.max(np.linalg.norm(orbit_data["r_ecef"], axis=0))),
        )
    max_range *= 1.08

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    _add_textured_earth(ax, r_earth, texture)
    for index, (name, orbit_data) in enumerate(trajectories):
        r = np.asarray(orbit_data["r_ecef"], dtype=float)
        ax.plot(
            r[0],
            r[1],
            r[2],
            color=_orbit_color(name, index),
            linewidth=1.5,
            label=_orbit_label(name, orbit_data),
        )

    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    ax.set_xlabel("X [km]")
    ax.set_ylabel("Y [km]")
    ax.set_zlabel("Z [km]")
    ax.set_title("LEO orbits in ECEF")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    _save_figure(fig, save_path)
    plt.show()
    return fig, ax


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
