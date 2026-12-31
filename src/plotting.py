from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ORBIT_COLORS = {
    "Near Equatorial": "#4CC9F0",
    "ISS": "#FFB000",
    "Polar": "#80ED99",
    "SSO": "#FF5C8A",
}


def _read_earth_texture(texture_path):
    with Image.open(texture_path) as image:
        return np.asarray(image.convert("RGB"))


def _add_textured_earth(
    ax,
    r_earth,
    texture,
    alpha=0.66,
    latitude_points=181,
    longitude_points=361,
):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, latitude_points)
    longitude = np.linspace(-np.pi, np.pi, longitude_points)
    longitude_grid, latitude_grid = np.meshgrid(longitude, latitude)

    x_earth = r_earth * np.cos(latitude_grid) * np.cos(longitude_grid)
    y_earth = r_earth * np.cos(latitude_grid) * np.sin(longitude_grid)
    z_earth = r_earth * np.sin(latitude_grid)

    face_image = Image.fromarray(texture).resize(
        (longitude.size - 1, latitude.size - 1), Image.Resampling.LANCZOS
    )
    rgb = np.flipud(np.asarray(face_image)).astype(float) / 255.0
    face_latitude = 0.5 * (latitude_grid[:-1, :-1] + latitude_grid[1:, 1:])
    face_longitude = 0.5 * (longitude_grid[:-1, :-1] + longitude_grid[1:, 1:])
    surface_normals = np.stack(
        (
            np.cos(face_latitude) * np.cos(face_longitude),
            np.cos(face_latitude) * np.sin(face_longitude),
            np.sin(face_latitude),
        ),
        axis=-1,
    )
    sun_direction = np.array([0.45, -0.35, 0.82])
    sun_direction /= np.linalg.norm(sun_direction)
    illumination = np.clip(surface_normals @ sun_direction, 0.0, 1.0)
    rgb *= (0.36 + 0.64 * illumination)[..., np.newaxis]
    alpha_channel = np.full((*rgb.shape[:2], 1), alpha)
    facecolors = np.concatenate((rgb, alpha_channel), axis=-1)
    return ax.plot_surface(
        x_earth,
        y_earth,
        z_earth,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
    )


def _exaggerate_altitude(r, r_earth, exaggeration):
    if exaggeration <= 0.0:
        raise ValueError("altitude_exaggeration must be positive.")
    r = np.asarray(r, dtype=float)
    radius = np.linalg.norm(r, axis=0)
    if np.any(radius == 0.0):
        raise ValueError("Orbit positions must have nonzero magnitude.")
    visual_radius = r_earth + exaggeration * (radius - r_earth)
    return r * (visual_radius / radius)


def _revolution_sample_count(times, period_s, revolutions):
    if revolutions <= 0.0:
        raise ValueError("revolutions must be positive.")
    if times is None or period_s is None:
        return None
    times = np.asarray(times, dtype=float)
    stop = np.searchsorted(
        times, times[0] + revolutions * period_s, side="right"
    )
    return max(2, min(stop, times.size))


def _first_revolution_positions(r, times, period_s, revolutions=1.0):
    sample_count = _revolution_sample_count(times, period_s, revolutions)
    if sample_count is None:
        return r
    return r[:, :sample_count]


def _set_space_background(fig, ax):
    space_color = "#02040A"
    fig.patch.set_facecolor(space_color)
    ax.set_facecolor(space_color)
    ax.set_axis_off()


def _orbit_color(name, index):
    return ORBIT_COLORS.get(name, f"C{index % 10}")


def _orbit_label(name, orbit_data):
    inclination = orbit_data.get("inclination_deg")
    altitude = orbit_data.get("altitude_km")
    details = []
    if inclination is not None:
        details.append(f"i={inclination:.1f} deg")
    if altitude is not None:
        details.append(f"h={altitude:.0f} km")
    return f"{name} ({', '.join(details)})" if details else name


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
        r_eci = orbit_data.get("r_eci")
        if r_ecef.ndim != 2 or r_ecef.shape[0] != 3:
            raise ValueError(f"{name}: r_ecef must have shape (3, N).")
        if r_eci is not None and (
            np.asarray(r_eci).ndim != 2
            or np.asarray(r_eci).shape != r_ecef.shape
        ):
            raise ValueError(f"{name}: r_eci must have shape (3, N) matching r_ecef.")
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
    jumps = np.flatnonzero(np.abs(np.diff(lon)) > 120.0) + 1
    return np.insert(lon, jumps, np.nan), np.insert(lat, jumps, np.nan)


def plot_ground_track(
    orbits_data,
    texture_path="data/earth_texture.jpg",
    save_path=None,
    revolutions=8.0,
):
    """Plot orbit ground tracks over an equirectangular Earth texture."""
    _validate_orbits_data(orbits_data)
    if revolutions <= 0.0:
        raise ValueError("revolutions must be positive.")
    texture = _read_earth_texture(texture_path)

    fig, ax = plt.subplots(figsize=(13, 6))
    space_color = "#02040A"
    fig.patch.set_facecolor(space_color)
    ax.set_facecolor(space_color)
    ax.imshow(
        texture,
        extent=(-180.0, 180.0, -90.0, 90.0),
        origin="upper",
        aspect="equal",
    )
    for index, (name, orbit_data) in enumerate(orbits_data.items()):
        sample_count = _revolution_sample_count(
            orbit_data.get("t"), orbit_data.get("period_s"), revolutions
        )
        longitude = np.asarray(orbit_data["lon_deg"])
        latitude = np.asarray(orbit_data["lat_deg"])
        if sample_count is not None:
            longitude = longitude[:sample_count]
            latitude = latitude[:sample_count]
        lon, lat = _split_antimeridian(
            longitude, latitude
        )
        ax.plot(
            lon,
            lat,
            color=_orbit_color(name, index),
            linewidth=1.1,
            label=_orbit_label(name, orbit_data),
        )

    ax.set(
        xlim=(-180.0, 180.0),
        ylim=(-90.0, 90.0),
        xlabel="Longitude [deg]",
        ylabel="Latitude [deg]",
        title=f"LEO ground tracks ({revolutions:g} revolutions per orbit)",
    )
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.grid(color="white", alpha=0.45, linewidth=0.6)
    ax.tick_params(colors="#D5DFEA")
    ax.xaxis.label.set_color("#D5DFEA")
    ax.yaxis.label.set_color("#D5DFEA")
    ax.title.set_color("white")
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    legend.get_frame().set_facecolor("#101722")
    legend.get_frame().set_alpha(0.9)
    for text in legend.get_texts():
        text.set_color("white")
    fig.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))
    _save_figure(fig, save_path)
    plt.show()
    return fig, ax


def plot_orbit_3d(
    orbits_data,
    r_earth,
    texture_path="data/earth_texture.jpg",
    save_path=None,
    altitude_exaggeration=5.0,
    revolutions=8.0,
):
    """Plot ECI trajectories with exaggerated altitude over Earth."""
    texture = _read_earth_texture(texture_path)
    if isinstance(orbits_data, dict):
        _validate_orbits_data(orbits_data)
        trajectories = [
            (
                name,
                orbit_data,
                orbit_data.get("r_eci", orbit_data["r_ecef"]),
            )
            for name, orbit_data in orbits_data.items()
        ]
    else:
        r = np.asarray(orbits_data, dtype=float)
        if r.ndim != 2 or r.shape[0] != 3:
            raise ValueError("Orbit positions must have shape (3, N).")
        trajectories = [("LEO Orbit", {"r_ecef": r}, r)]

    visual_trajectories = []
    max_range = r_earth
    for name, orbit_data, orbit_positions in trajectories:
        r_visual = _exaggerate_altitude(
            orbit_positions, r_earth, altitude_exaggeration
        )
        r_visual = _first_revolution_positions(
            r_visual,
            orbit_data.get("t"),
            orbit_data.get("period_s"),
            revolutions,
        )
        visual_trajectories.append((name, orbit_data, r_visual))
        max_range = max(
            max_range,
            float(np.max(np.linalg.norm(r_visual, axis=0))),
        )
    max_range *= 1.08

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    _set_space_background(fig, ax)
    _add_textured_earth(ax, r_earth, texture)
    for index, (name, orbit_data, r_visual) in enumerate(visual_trajectories):
        ax.plot(
            r_visual[0],
            r_visual[1],
            r_visual[2],
            color=_orbit_color(name, index),
            linewidth=1.6,
            label=_orbit_label(name, orbit_data),
            zorder=10,
        )

    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=24, azim=-55)
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    fig.suptitle(
        f"LEO orbits in ECI (altitude visually exaggerated x{altitude_exaggeration:g})",
        color="white",
    )
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.94),
        fontsize=9,
    )
    legend.get_frame().set_facecolor("#101722")
    legend.get_frame().set_alpha(0.9)
    for text in legend.get_texts():
        text.set_color("white")
    fig.subplots_adjust(top=0.92, bottom=0.02)
    fig.text(
        0.03,
        0.02,
        f"Altitude visually exaggerated x{altitude_exaggeration:g}",
        color="#D5DFEA",
        fontsize=9,
    )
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
