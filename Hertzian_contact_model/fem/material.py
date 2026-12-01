"""Material models and constitutive matrices for plane elasticity."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class PlaneState(Enum):
    STRESS = 1
    STRAIN = 2


@dataclass
class Material:
    """Linear isotropic material for 2D plane elasticity.

    Attributes
    ----------
    E : Young's modulus.
    nu : Poisson's ratio.
    thickness : out-of-plane thickness (unused for plane strain response).
    plane_state : PlaneState.STRESS or PlaneState.STRAIN.
    """

    E: float
    nu: float
    thickness: float = 1.0
    plane_state: PlaneState = PlaneState.STRESS

    @property
    def D(self):
        """3x3 constitutive matrix relating [S11, S22, S12] to engineering
        strains [eps_xx, eps_yy, gamma_xy]."""
        E, nu = self.E, self.nu
        if self.plane_state is PlaneState.STRESS:
            return (E / (1 - nu**2)) * np.array(
                [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]
            )
        return (E / ((1 + nu) * (1 - 2 * nu))) * np.array(
            [[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]]
        )

    @classmethod
    def from_matprop_file(cls, path, plane_state, stress_thickness=0.001):
        """Build a Material from the legacy matprop.txt file
        ("thickness, Poisson's ratio, Young's modulus", comma-separated).

        Matches the legacy thickness convention: plane stress uses a fixed
        thin-section thickness (0.001), plane strain uses the file value.
        """
        values = np.loadtxt(path, comments=["#", "%"], delimiter=",")
        thickness = values[0] if plane_state is PlaneState.STRAIN else stress_thickness
        return cls(E=values[2], nu=values[1], thickness=thickness,
                   plane_state=plane_state)
