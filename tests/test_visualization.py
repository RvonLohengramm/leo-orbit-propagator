import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.animation import animate_leo_orbits
from src.constants import R_EARTH
from src.plotting import (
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

    def test_static_plots_and_gif_render_using_texture(self):
        longitude = np.array([-170.0, -60.0, 179.0, -179.0])
        latitude = np.array([-10.0, 20.0, 30.0, 31.0])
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
                "r_ecef": r_ecef,
                "lat_deg": latitude,
                "lon_deg": longitude,
                "t": np.arange(longitude.size, dtype=float) * 60.0,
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


if __name__ == "__main__":
    unittest.main()
