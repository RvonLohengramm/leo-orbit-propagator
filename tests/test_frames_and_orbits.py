import unittest

import numpy as np

from src.constants import J2_EARTH, MU_EARTH, OMEGA_EARTH, R_EARTH
from src.frames import ecef_to_latlon, eci_to_ecef
from src.orbits import LEO_ORBITS, MEAN_SOLAR_YEAR_DAYS, SECONDS_PER_DAY


class FrameConversionTests(unittest.TestCase):
    def test_six_hour_rotation_moves_fixed_eci_point_west_by_90_degrees(self):
        r_eci = np.array([[7000.0], [0.0], [0.0]])
        times = np.array([6.0 * 3600.0])

        r_ecef = eci_to_ecef(r_eci, times, OMEGA_EARTH)
        latitude, longitude = ecef_to_latlon(r_ecef)

        self.assertAlmostEqual(latitude[0], 0.0, places=12)
        self.assertLess(abs(longitude[0] + 90.0), 0.3)

    def test_transform_is_vectorized_and_preserves_z(self):
        r_eci = np.array([[1.0, 0.0], [0.0, 1.0], [4.0, 5.0]])
        times = np.array([0.0, 0.0])

        r_ecef = eci_to_ecef(r_eci, times, 1.0)

        np.testing.assert_array_equal(r_ecef, r_eci)

    def test_latlon_uses_atan2_for_full_longitude_range(self):
        r_ecef = np.array([[0.0, -1.0], [-1.0, 0.0], [0.0, 0.0]])

        latitude, longitude = ecef_to_latlon(r_ecef)

        np.testing.assert_array_equal(latitude, [0.0, 0.0])
        np.testing.assert_array_equal(longitude, [-90.0, 180.0])

    def test_zero_position_is_rejected(self):
        with self.assertRaises(ValueError):
            ecef_to_latlon(np.zeros((3, 1)))


class OrbitDefinitionTests(unittest.TestCase):
    def test_four_orbits_have_expected_types_and_altitudes(self):
        self.assertEqual(set(LEO_ORBITS), {"equatorial", "iss", "polar", "sso"})
        self.assertEqual(LEO_ORBITS["iss"].altitude_km, 420.0)
        self.assertEqual(LEO_ORBITS["iss"].inclination_deg, 51.6)
        self.assertEqual(LEO_ORBITS["equatorial"].altitude_km, 550.0)
        self.assertEqual(LEO_ORBITS["equatorial"].inclination_deg, 10.0)
        self.assertEqual(LEO_ORBITS["equatorial"].name, "Near Equatorial")
        self.assertEqual(LEO_ORBITS["polar"].altitude_km, 700.0)
        self.assertEqual(LEO_ORBITS["polar"].inclination_deg, 90.0)

    def test_sso_inclination_matches_mean_solar_j2_precession(self):
        orbit = LEO_ORBITS["sso"]
        semi_major_axis = R_EARTH + orbit.altitude_km
        mean_motion = np.sqrt(MU_EARTH / semi_major_axis**3)
        inclination = np.radians(orbit.inclination_deg)
        nodal_rate = (
            -1.5
            * J2_EARTH
            * mean_motion
            * (R_EARTH / semi_major_axis) ** 2
            * np.cos(inclination)
        )
        mean_solar_rate = 2.0 * np.pi / (MEAN_SOLAR_YEAR_DAYS * SECONDS_PER_DAY)

        self.assertGreater(orbit.inclination_deg, 90.0)
        self.assertAlmostEqual(nodal_rate, mean_solar_rate, places=12)

    def test_initial_state_has_circular_speed_and_requested_inclination(self):
        orbit = LEO_ORBITS["iss"]
        state = orbit.initial_state()
        radius = R_EARTH + orbit.altitude_km

        self.assertAlmostEqual(np.linalg.norm(state[:3]), radius)
        self.assertAlmostEqual(np.linalg.norm(state[3:]), np.sqrt(MU_EARTH / radius))
        self.assertAlmostEqual(
            np.degrees(np.arctan2(state[5], state[4])), orbit.inclination_deg
        )


if __name__ == "__main__":
    unittest.main()
