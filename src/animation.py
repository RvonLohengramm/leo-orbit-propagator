from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image, ImageSequence

from src.constants import R_EARTH
from src.plotting import (
    _add_textured_earth,
    _exaggerate_altitude,
    _first_revolution_positions,
    _orbit_color,
    _orbit_label,
    _read_earth_texture,
    _set_space_background,
    _split_antimeridian,
    _validate_orbits_data,
)


def _progressive_ground_track(longitude, latitude, sample):
    return _split_antimeridian(longitude[: sample + 1], latitude[: sample + 1])


def animate_leo_orbits(
    orbits_data,
    texture_path="data/earth_texture.jpg",
    save_path="figures/leo_orbit_animation.gif",
    fps=15,
    n_frames=None,
    revolutions=4,
    seconds_per_revolution=3.0,
    altitude_exaggeration=5.0,
):
    """Save four synchronized orbit revolutions as a 3D/ground-track GIF."""
    _validate_orbits_data(orbits_data)
    if fps <= 0:
        raise ValueError("fps must be positive.")
    if revolutions <= 0.0 or seconds_per_revolution <= 0.0:
        raise ValueError("revolutions and seconds_per_revolution must be positive.")
    if altitude_exaggeration <= 0.0:
        raise ValueError("altitude_exaggeration must be positive.")
    use_default_frame_count = n_frames is None
    if n_frames is None:
        n_frames = int(round(fps * revolutions * seconds_per_revolution))
    if n_frames < 2:
        raise ValueError("n_frames must be at least 2.")

    texture = _read_earth_texture(texture_path)
    orbit_times = {}
    periods = []
    start_time = max(float(np.asarray(data["t"])[0]) for data in orbits_data.values())
    for name, orbit_data in orbits_data.items():
        times = np.asarray(orbit_data["t"], dtype=float)
        if times.ndim != 1 or times.size != orbit_data["r_ecef"].shape[1]:
            raise ValueError(f"{name}: t must have one value per orbit sample.")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError(f"{name}: t must be strictly increasing.")
        period = float(orbit_data["period_s"])
        if period <= 0.0:
            raise ValueError(f"{name}: period_s must be positive.")
        orbit_times[name] = times
        periods.append(period)

    animation_duration = revolutions * max(periods)
    end_time = start_time + animation_duration
    available_samples = []
    for name, times in orbit_times.items():
        if times[-1] < end_time:
            raise ValueError(
                f"{name}: orbit data ends before the requested animation duration."
            )
        available_samples.append(int(np.searchsorted(times, end_time, side="right")))
    frame_count = min(n_frames, *available_samples)
    if frame_count < 2:
        raise ValueError("Each orbit must contain at least two animation samples.")
    playback_duration_ms = (
        round(1000.0 * revolutions * seconds_per_revolution)
        if use_default_frame_count
        else round(1000.0 * frame_count / fps)
    )

    max_range = R_EARTH
    visual_positions = {}
    for name, orbit_data in orbits_data.items():
        orbit_positions = orbit_data.get("r_eci", orbit_data["r_ecef"])
        r_visual = _exaggerate_altitude(
            orbit_positions, R_EARTH, altitude_exaggeration
        )
        visual_positions[name] = r_visual
        max_range = max(
            max_range,
            float(np.max(np.linalg.norm(r_visual, axis=0))),
        )
    max_range *= 1.08

    fig = plt.figure(figsize=(12, 5.25))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.35), wspace=0.08)
    ax_3d = fig.add_subplot(grid[0, 0], projection="3d")
    ax_map = fig.add_subplot(grid[0, 1])
    _set_space_background(fig, ax_3d)
    _add_textured_earth(
        ax_3d, R_EARTH, texture, latitude_points=121, longitude_points=241
    )
    ax_3d.set_box_aspect([1, 1, 1])
    ax_3d.view_init(elev=24, azim=-55)
    ax_3d.set(
        xlim=(-max_range, max_range),
        ylim=(-max_range, max_range),
        zlim=(-max_range, max_range),
    )
    ax_map.set_facecolor("#02040A")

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
        title=f"{revolutions:g}-revolution ground tracks",
    )
    ax_map.set_xticks(np.arange(-180, 181, 60))
    ax_map.set_yticks(np.arange(-90, 91, 30))
    ax_map.tick_params(colors="#D5DFEA")
    ax_map.xaxis.label.set_color("#D5DFEA")
    ax_map.yaxis.label.set_color("#D5DFEA")
    ax_map.title.set_color("white")
    ax_map.grid(color="white", alpha=0.3, linewidth=0.6)

    artists = []
    for index, (name, orbit_data) in enumerate(orbits_data.items()):
        color = _orbit_color(name, index)
        label = _orbit_label(name, orbit_data)
        r_visual = visual_positions[name]
        one_revolution = _first_revolution_positions(
            r_visual, orbit_times[name], orbit_data["period_s"]
        )
        ax_3d.plot(
            one_revolution[0],
            one_revolution[1],
            one_revolution[2],
            color=color,
            linewidth=1.6,
            alpha=0.9,
            label=label,
            zorder=10,
        )
        (track_line,) = ax_map.plot(
            [], [], color=color, linewidth=1.2, alpha=0.8
        )
        (point_3d,) = ax_3d.plot(
            [],
            [],
            [],
            marker="o",
            linestyle="",
            color=color,
            markeredgecolor="white",
            markersize=6,
        )
        (point_2d,) = ax_map.plot(
            [],
            [],
            marker="o",
            linestyle="",
            color=color,
            markeredgecolor="white",
            markersize=4.5,
        )
        artists.append(
            (name, orbit_data, r_visual, point_3d, point_2d, track_line)
        )

    handles, labels = ax_3d.get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.9),
        fontsize=8,
    )
    legend.get_frame().set_facecolor("#101722")
    legend.get_frame().set_alpha(0.9)
    for text in legend.get_texts():
        text.set_color("white")
    time_label = fig.text(
        0.5, 0.97, "", color="white", fontsize=11, ha="center", va="top"
    )
    fig.subplots_adjust(top=0.88, bottom=0.06)
    fig.text(
        0.02,
        0.02,
        f"3D in ECI; altitude visually exaggerated x{altitude_exaggeration:g}",
        color="#D5DFEA",
        fontsize=9,
    )

    def update(frame):
        target_time = start_time + animation_duration * frame / (frame_count - 1)
        for (
            name,
            orbit_data,
            r_visual,
            point_3d,
            point_2d,
            track_line,
        ) in artists:
            times = orbit_times[name]
            sample = int(np.searchsorted(times, target_time, side="left"))
            sample = min(sample, len(times) - 1)
            point_3d.set_data([r_visual[0, sample]], [r_visual[1, sample]])
            point_3d.set_3d_properties([r_visual[2, sample]])
            point_2d.set_data(
                [orbit_data["lon_deg"][sample]], [orbit_data["lat_deg"][sample]]
            )
            track_lon, track_lat = _progressive_ground_track(
                orbit_data["lon_deg"], orbit_data["lat_deg"], sample
            )
            track_line.set_data(track_lon, track_lat)

        elapsed_hours = (target_time - start_time) / 3600.0
        time_label.set_text(
            f"LEO ground tracks and orbital motion  |  {elapsed_hours:.1f} h elapsed"
        )
        return tuple(
            artist
            for _, _, _, point_3d, point_2d, track_line in artists
            for artist in (point_3d, point_2d, track_line)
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
        animation.save(path, writer=PillowWriter(fps=fps), dpi=110)
        optimized_path = path.with_name(f"{path.stem}.optimized{path.suffix}")
        with Image.open(path) as gif:
            frames = [frame.copy() for frame in ImageSequence.Iterator(gif)]
            loop = gif.info.get("loop", 0)
        total_centiseconds = round(playback_duration_ms / 10.0)
        base_centiseconds, extra_centiseconds = divmod(
            total_centiseconds, len(frames)
        )
        durations = [
            (
                base_centiseconds
                + ((index + 1) * extra_centiseconds // len(frames))
                - (index * extra_centiseconds // len(frames))
            )
            * 10
            for index in range(len(frames))
        ]
        frames[0].save(
            optimized_path,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=loop,
            optimize=True,
            disposal=1,
        )
        optimized_path.replace(path)
    finally:
        plt.close(fig)
    return path
