"""Post-processing: element strains, stresses, and invariants."""

import numpy as np

from .element import Q4Element
from .material import Material
from .mesh import Mesh
from .results import StressResults


def element_strains(mesh, u_flat):
    """Engineering strains [eps_xx, eps_yy, gamma_xy] at each element center.

    u_flat is the interleaved (2*n_nodes,) displacement vector.
    """
    strains = np.zeros((mesh.n_elements, 3))
    for e, nodes in enumerate(mesh.elemconn):
        element = Q4Element(mesh.coords[nodes])
        u_e = u_flat[Q4Element.dof_map(nodes)]
        strains[e] = element.B(0.0, 0.0) @ u_e
    return strains


def element_stresses(mesh, material, u_flat):
    """Element strains, stresses, and invariants at element centers."""
    strains = element_strains(mesh, u_flat)
    stresses = strains @ material.D.T

    s0, s1, s2 = stresses[:, 0], stresses[:, 1], stresses[:, 2]
    center = (s0 + s1) / 2
    radius = np.sqrt(((s0 - s1) / 2) ** 2 + s2**2)
    von_mises = np.sqrt(s0**2 + s1**2 - s0 * s1 + 3 * s2**2)

    return StressResults(
        eps_xx=strains[:, 0],
        eps_yy=strains[:, 1],
        gamma_xy=strains[:, 2],
        S11=s0,
        S22=s1,
        S12=s2,
        s_max=center + radius,
        s_min=center - radius,
        von_mises=von_mises,
    )


def principal_stresses(S11, S22, S12):
    """Maximum and minimum in-plane principal stresses (Mohr's circle)."""
    center = (S11 + S22) / 2
    radius = np.sqrt(((S11 - S22) / 2) ** 2 + S12**2)
    return center + radius, center - radius


def von_mises_stress(S11, S22, S12):
    """In-plane von Mises equivalent stress."""
    return np.sqrt(S11**2 + S22**2 - S11 * S22 + 3 * S12**2)
