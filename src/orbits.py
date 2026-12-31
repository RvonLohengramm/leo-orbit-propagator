from dataclasses import dataclass

import numpy as np

from src.constants import J2_EARTH, MU_EARTH, R_EARTH

SECONDS_PER_DAY = 86400.0
MEAN_SOLAR_YEAR_DAYS = 365.2422


@dataclass(frozen=True)
class LEOOrbit:
    name: str
    altitude_km: float
    inclination_deg: float

    def initial_state(self):
        """Return [x, y, z, vx, vy, vz] at the ascending node in ECI."""
        radius = R_EARTH + self.altitude_km
        speed = np.sqrt(MU_EARTH / radius)
        inclination = np.radians(self.inclination_deg)
        return np.array(
            [radius, 0.0, 0.0, 0.0, speed * np.cos(inclination), speed * np.sin(inclination)]
        )


def sun_synchronous_inclination(altitude_km):
    """Compute circular-orbit inclination for mean-solar-rate J2 nodal drift."""
    if altitude_km <= 0.0:
        raise ValueError("altitude_km must be positive.")

    semi_major_axis = R_EARTH + altitude_km
    sun_rate = 2.0 * np.pi / (MEAN_SOLAR_YEAR_DAYS * SECONDS_PER_DAY)
    cos_inclination = (
        -2.0
        * sun_rate
        * semi_major_axis**3.5
        / (3.0 * J2_EARTH * R_EARTH**2 * np.sqrt(MU_EARTH))
    )
    if not -1.0 <= cos_inclination <= 1.0:
        raise ValueError("No circular sun-synchronous orbit exists at this altitude.")
    return float(np.degrees(np.arccos(cos_inclination)))


LEO_ORBITS = {
    "equatorial": LEOOrbit("Near Equatorial", 550.0, 10.0),
    "iss": LEOOrbit("ISS", 420.0, 51.6),
    "polar": LEOOrbit("Polar", 700.0, 90.0),
    "sso": LEOOrbit("SSO", 900.0, sun_synchronous_inclination(900.0)),
}
