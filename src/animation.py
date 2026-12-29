from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from src.constants import R_EARTH
from src.plotting import (
    _add_textured_earth,
    _orbit_color,
    _orbit_label,
    _read_earth_texture,
    _split_antimeridian,
    _validate_orbits_data,
)


def animate_leo_orbits(
    orbits_data,
    texture_path="data/earth_texture.jpg",
    save_path="figures/leo_orbit_animation.gif",
    fps=20,
    n_frames=150,
):
    """Save synchronized 3D orbit and 2D ground-track animation as a GIF."""
    _validate_orbits_data(orbits_data)
    if fps <= 0:
        raise ValueError("fps must be positive.")
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2.")

    texture = _read_earth_texture(texture_path)
    max_range = R_EARTH
    for orbit_data in orbits_data.values():
        max_range = max(
            max_range,
            float(np.max(np.linalg.norm(orbit_data["r_ecef"], axis=0))),
        )
    max_range *= 1.08

    fig = plt.figure(figsize=(16, 7))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.35), wspace=0.08)
    ax_3d = fig.add_subplot(grid[0, 0], projection="3d")
    ax_map = fig.add_subplot(grid[0, 1])
    _add_textured_earth(ax_3d, R_EARTH, texture)
    ax_3d.set_box_aspect([1, 1, 1])
    ax_3d.set(
        xlim=(-max_range, max_range),
        ylim=(-max_range, max_range),
        zlim=(-max_range, max_range),
    )
    ax_3d.set_xlabel("X [km]")
    ax_3d.set_ylabel("Y [km]")
    ax_3d.set_zlabel("Z [km]")
    ax_3d.set_title("Satellite positions in ECEF")

    ax_map.imshow(
        texture,
        extent=(-180.0, 180.0, -90.0, 90.0),
        origin="upper",
        aspect="equal",
    )
    ax_map.set(
        xlim=(-180.0, 180.0),
        ylim=(-90.0, 90.0),
        xlabel="Longitude [deg]",
        ylabel="Latitude [deg]",
        title="Ground tracks",
    )
    ax_map.set_xticks(np.arange(-180, 181, 60))
    ax_map.set_yticks(np.arange(-90, 91, 30))
    ax_map.grid(color="white", alpha=0.45, linewidth=0.6)

    artists = []
    for index, (name, orbit_data) in enumerate(orbits_data.items()):
        color = _orbit_color(name, index)
        label = _orbit_label(name, orbit_data)
        (line_3d,) = ax_3d.plot([], [], [], color=color, linewidth=1.5, label=label)
        (point_3d,) = ax_3d.plot(
            [], [], [], marker="o", linestyle="", color=color, markersize=6
        )
        (line_2d,) = ax_map.plot([], [], color=color, linewidth=1.4, label=label)
        (point_2d,) = ax_map.plot(
            [], [], marker="o", linestyle="", color=color, markersize=5
        )
        artists.append((orbit_data, line_3d, point_3d, line_2d, point_2d))

    ax_3d.legend(loc="upper left", fontsize=8)
    time_label = fig.suptitle("")

    frame_count = min(n_frames, *(len(item[0]["lat_deg"]) for item in artists))
    if frame_count < 2:
        plt.close(fig)
        raise ValueError("Each orbit must contain at least two samples.")

    def update(frame):
        elapsed_seconds = 0.0
        for orbit_data, line_3d, point_3d, line_2d, point_2d in artists:
            sample_count = len(orbit_data["lat_deg"])
            sample = round(frame * (sample_count - 1) / (frame_count - 1))
            r_ecef = orbit_data["r_ecef"]
            lon = orbit_data["lon_deg"]
            lat = orbit_data["lat_deg"]

            line_3d.set_data(r_ecef[0, : sample + 1], r_ecef[1, : sample + 1])
            line_3d.set_3d_properties(r_ecef[2, : sample + 1])
            point_3d.set_data([r_ecef[0, sample]], [r_ecef[1, sample]])
            point_3d.set_3d_properties([r_ecef[2, sample]])

            trail_lon, trail_lat = _split_antimeridian(
                lon[: sample + 1], lat[: sample + 1]
            )
            line_2d.set_data(trail_lon, trail_lat)
            point_2d.set_data([lon[sample]], [lat[sample]])

            times = orbit_data.get("t")
            if times is not None:
                elapsed_seconds = float(times[sample])

        time_label.set_text(f"Elapsed time: {elapsed_seconds / 3600.0:.1f} h")
        return tuple(
            artist
            for _, line_3d, point_3d, line_2d, point_2d in artists
            for artist in (line_3d, point_3d, line_2d, point_2d)
        ) + (time_label,)

    animation = FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=1000.0 / fps,
        blit=False,
        repeat=False,
    )
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        animation.save(path, writer=PillowWriter(fps=fps))
    finally:
        plt.close(fig)
    return path
