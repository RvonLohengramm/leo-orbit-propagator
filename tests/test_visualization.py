import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageSequence

from src.animation import _progressive_ground_track, animate_leo_orbits
from src.constants import R_EARTH
from src.plotting import (
    _exaggerate_altitude,
    _first_revolution_positions,
    _orbit_label,
    _split_antimeridian,
    plot_ground_track,
    plot_orbit_3d,
)


class VisualizationTests(unittest.TestCase):
    def test_antimeridian_split_inserts_nan_between_disconnected_segments(self):
        lon, lat = _split_antimeridian(
            np.array([170.0, -170.0, 170.0, -170.0]),
            np.array([0.0, 1.0, 2.0, 3.0]),
        )

        np.testing.assert_array_equal(
            lon, [170.0, np.nan, -170.0, np.nan, 170.0, np.nan, -170.0]
        )
        np.testing.assert_array_equal(
            lat, [0.0, np.nan, 1.0, np.nan, 2.0, np.nan, 3.0]
        )

    def test_antimeridian_split_cuts_large_polar_longitude_jumps(self):
        lon, lat = _split_antimeridian(
            np.array([0.0, 179.0]), np.array([88.0, 89.0])
        )

        np.testing.assert_array_equal(lon, [0.0, np.nan, 179.0])
        np.testing.assert_array_equal(lat, [88.0, np.nan, 89.0])

    def test_altitude_exaggeration_keeps_planet_radius_and_scales_height(self):
        radius = R_EARTH + 100.0
        position = np.array([[radius], [0.0], [0.0]])

        visual_position = _exaggerate_altitude(position, R_EARTH, 5.0)

        self.assertAlmostEqual(np.linalg.norm(visual_position[:, 0]), R_EARTH + 500.0)

    def test_static_orbit_positions_include_requested_revolutions(self):
        positions = np.arange(33, dtype=float).reshape(1, -1)
        times = np.arange(0.0, 33.0)

        result = _first_revolution_positions(
            positions, times, period_s=4.0, revolutions=8.0
        )

        self.assertEqual(result.shape[1], 33)

    def test_static_ground_track_limits_each_orbit_to_eight_revolutions(self):
        sample_count = 101
        longitude = np.linspace(0.0, 20.0, sample_count)
        latitude = np.zeros(sample_count)
        radius = R_EARTH + 500.0
        r_ecef = radius * np.vstack(
            (np.cos(np.radians(longitude)), np.sin(np.radians(longitude)), latitude)
        )
        orbits_data = {
            "ISS": {
                "r_ecef": r_ecef,
                "lat_deg": latitude,
                "lon_deg": longitude,
                "t": np.arange(sample_count, dtype=float),
                "period_s": 10.0,
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            texture_path = Path(temp_dir) / "earth_texture.jpg"
            Image.new("RGB", (24, 12), color=(30, 120, 180)).save(texture_path)
            with patch("matplotlib.pyplot.show"):
                fig, ax = plot_ground_track(
                    orbits_data, texture_path=texture_path
                )
            try:
                self.assertEqual(ax.lines[0].get_xdata().size, 81)
                dark_background = [2 / 255, 4 / 255, 10 / 255, 1]
                np.testing.assert_allclose(fig.get_facecolor(), dark_background)
                np.testing.assert_allclose(ax.get_facecolor(), dark_background)
            finally:
                plt.close(fig)

    def test_orbit_label_includes_inclination_then_altitude(self):
        label = _orbit_label(
            "ISS", {"inclination_deg": 51.6, "altitude_km": 420.0}
        )

        self.assertEqual(label, "ISS (i=51.6 deg, h=420 km)")

    def test_progressive_ground_track_ends_at_current_sample(self):
        longitude = np.array([10.0, 20.0, 30.0, 40.0])
        latitude = np.array([-5.0, 0.0, 5.0, 10.0])

        track_lon, track_lat = _progressive_ground_track(
            longitude, latitude, sample=2
        )

        np.testing.assert_array_equal(track_lon, [10.0, 20.0, 30.0])
        np.testing.assert_array_equal(track_lat, [-5.0, 0.0, 5.0])

    def test_static_plots_and_gif_render_using_texture(self):
        longitude = np.array([-170.0, -60.0, 179.0, -179.0, -120.0])
        latitude = np.array([-10.0, 20.0, 30.0, 31.0, 24.0])
        lon_rad = np.radians(longitude)
        lat_rad = np.radians(latitude)
        radius = R_EARTH + 500.0
        r_ecef = radius * np.vstack(
            (
                np.cos(lat_rad) * np.cos(lon_rad),
                np.cos(lat_rad) * np.sin(lon_rad),
                np.sin(lat_rad),
            )
        )
        orbits_data = {
            "ISS": {
                "r_eci": r_ecef.copy(),
                "r_ecef": r_ecef,
                "lat_deg": latitude,
                "lon_deg": longitude,
                "t": np.arange(longitude.size, dtype=float) * 60.0,
                "period_s": 60.0,
                "inclination_deg": 51.6,
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            texture_path = temp_path / "earth_texture.jpg"
            Image.new("RGB", (24, 12), color=(30, 120, 180)).save(texture_path)

            ground_track_path = temp_path / "ground_tracks.png"
            orbit_plot_path = temp_path / "orbits_3d.png"
            animation_path = temp_path / "orbits.gif"

            with patch("matplotlib.pyplot.show"):
                ground_fig, _ = plot_ground_track(
                    orbits_data, texture_path, ground_track_path
                )
                orbit_fig, _ = plot_orbit_3d(
                    orbits_data, R_EARTH, texture_path, orbit_plot_path
                )
            plt.close(ground_fig)
            plt.close(orbit_fig)

            result_path = animate_leo_orbits(
                orbits_data,
                texture_path,
                animation_path,
                fps=2,
                n_frames=4,
            )

            self.assertTrue(ground_track_path.is_file())
            self.assertTrue(orbit_plot_path.is_file())
            self.assertTrue(result_path.is_file())
            self.assertTrue(result_path.read_bytes().startswith((b"GIF87a", b"GIF89a")))
            with Image.open(result_path) as gif:
                self.assertEqual(gif.n_frames, 4)
                total_duration = sum(
                    frame.info.get("duration", 0)
                    for frame in ImageSequence.Iterator(gif)
                )
            self.assertEqual(total_duration, 2000)


if __name__ == "__main__":
    unittest.main()
