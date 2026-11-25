"""Result containers."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    """Output of the linear solve.

    Attributes
    ----------
    u : (n_nodes, 2) nodal displacements [ux, uy].
    u_flat : (2*n_nodes,) interleaved displacement vector.
    reactions : reaction forces at the fixed DOFs.
    fixed_dofs : interleaved indices of the fixed DOFs (matches reactions).
    load_scale : factor applied to the loads before solving (see Solver).
    """

    u: np.ndarray
    u_flat: np.ndarray
    reactions: np.ndarray
    fixed_dofs: np.ndarray
    load_scale: float

    @property
    def ux(self):
        return self.u[:, 0]

    @property
    def uy(self):
        return self.u[:, 1]

    @property
    def total_reaction(self):
        return float(np.sum(self.reactions))


@dataclass
class StressResults:
    """Per-element strain and stress quantities evaluated at element centers."""

    eps_xx: np.ndarray
    eps_yy: np.ndarray
    gamma_xy: np.ndarray
    S11: np.ndarray
    S22: np.ndarray
    S12: np.ndarray
    s_max: np.ndarray
    s_min: np.ndarray
    von_mises: np.ndarray
