"""
Shared settings: operating conditions, materials, and design constraints.

Everything is a plain dataclass so it is easy to read, print, and save to JSON.
"""
from dataclasses import dataclass, asdict
import math

BETZ_LIMIT = 16.0 / 27.0  # 0.5926 - no ideal rotor can exceed this

# Typical ORDER-OF-MAGNITUDE values for screening only.
# Replace with your supplier's tested data for real engineering work.
MATERIALS = {
    "Glass fiber / epoxy":  {"density": 1900.0, "strength_mpa": 300.0},
    "Carbon fiber / epoxy": {"density": 1600.0, "strength_mpa": 600.0},
    "Wood / epoxy":         {"density": 700.0,  "strength_mpa": 60.0},
    "Aluminium 6061":       {"density": 2700.0, "strength_mpa": 150.0},
}


@dataclass
class OperatingConditions:
    wind_speed: float = 10.0          # m/s
    air_density: float = 1.225        # kg/m^3 (sea level, 15 C)
    rotational_speed_rpm: float = 16.7
    n_blades: int = 3
    rotor_radius: float = 40.0        # m, hub centre to blade tip
    hub_radius: float = 2.0           # m, where the blade starts

    @property
    def omega(self) -> float:
        """Rotation speed in rad/s."""
        return self.rotational_speed_rpm * 2.0 * math.pi / 60.0

    @property
    def blade_length(self) -> float:
        return self.rotor_radius - self.hub_radius

    @property
    def tip_speed(self) -> float:
        return self.omega * self.rotor_radius

    @property
    def tip_speed_ratio(self) -> float:
        return self.tip_speed / self.wind_speed

    @property
    def swept_area(self) -> float:
        return math.pi * self.rotor_radius ** 2

    @property
    def wind_power(self) -> float:
        """Power in the wind through the rotor disc (W)."""
        return 0.5 * self.air_density * self.swept_area * self.wind_speed ** 3

    def to_dict(self):
        d = asdict(self)
        d.update(tip_speed_ratio=self.tip_speed_ratio, blade_length=self.blade_length)
        return d


@dataclass
class Constraints:
    max_chord: float = 4.5            # m  (transport / manufacturing)
    min_tip_chord: float = 0.30       # m  (thinner tips are hard to build)
    min_root_thickness: float = 0.25  # t/c (root needs structural depth)
    max_tip_speed: float = 90.0       # m/s (noise / erosion limit)
    max_mass: float = 12000.0         # kg per blade
    max_alpha_deg: float = 11.0       # deg, stall margin (outer 75% of blade)
    safety_factor: float = 3.0
    material: str = "Glass fiber / epoxy"

    def to_dict(self):
        return asdict(self)
