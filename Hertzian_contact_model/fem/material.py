"""Material properties for small-strain, isotropic linear elasticity in 2D.

Plane stress and plane strain are reductions of the same 3D elastic law.
Both use engineering shear strain in the in-plane stress–strain relation.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class PlaneState(Enum):
    """Out-of-plane constraint applied to the elastic law.

    STRESS assumes zero out-of-plane stress, as in a thin sheet with free
    faces. STRAIN assumes zero out-of-plane strain; out-of-plane normal
    stress can then be nonzero.
    """
    STRESS = 1
    STRAIN = 2


@dataclass
class Material:
    """Linear isotropic material with a specified plane constraint.

    Attributes
    ----------
    E : float
        Young's modulus, in the stress units used by the model.
    nu : float
        Poisson's ratio (dimensionless).
    thickness : float, default 1.0
        Out-of-plane thickness, in the model's length units. Thickness
        is stored separately and does not scale the constitutive matrix
        for either plane state.
    plane_state : PlaneState, default PlaneState.STRESS
        Constraint used to compute the in-plane constitutive matrix.
    """

    E: float
    nu: float
    thickness: float = 1.0
    plane_state: PlaneState = PlaneState.STRESS

    @property
    def D(self):
        """Return the in-plane stiffness matrix for the selected plane state.

        Returns
        -------
        numpy.ndarray
            Matrix of shape (3, 3), in the same stress units as `E`.
            Multiplying it by the strain vector [eps_xx, eps_yy, gamma_xy]
            gives the stress vector [sigma_xx, sigma_yy, tau_xy].
            The third strain component is engineering shear strain:
            gamma_xy = 2 * eps_xy.
        """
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
        """Load material properties using the legacy `matprop.txt` convention.

        Parameters
        ----------
        path : str or path-like
            Path to a text file containing a comma-separated record in the
            order: thickness, Poisson's ratio, Young's modulus. Both `#`
            and `%` mark comments.
        plane_state : PlaneState
            Plane constraint for the material. Plane strain retains the
            file thickness; plane stress ignores it.
        stress_thickness : float, default 0.001
            Thickness stored for plane stress, in the model's length units.
            Ignored for plane strain.

        Returns
        -------
        Material
            Material with the file's elastic constants and the thickness
            selected according to `plane_state`. No units are converted.
        """
        values = np.loadtxt(path, comments=["#", "%"], delimiter=",")
        thickness = values[0] if plane_state is PlaneState.STRAIN else stress_thickness
        return cls(E=values[2], nu=values[1], thickness=thickness,
                   plane_state=plane_state)
