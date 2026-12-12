"""Result containers."""

from dataclasses import dataclass

import numpy as np
import csv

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

    def write_displacements_csv(self, path, mesh):
        """Write original coordinates and solved displacements in mesh-node order."""
        coords = np.asarray(mesh.coords)
        u = np.asarray(self.u)
        if coords.shape != (mesh.n_nodes, 2) or u.shape != coords.shape:
            raise ValueError("mesh.coords and solution.u must both have shape (n_nodes, 2)")

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("node", "x", "y", "ux", "uy"))
            for node, ((x, y), (ux, uy)) in enumerate(zip(coords, u), start=1):
                writer.writerow((node, x, y, ux, uy))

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

    def write_stresses_csv(self, path):
        """Write center stresses in mesh-element order, one row per element."""
        names = ("S11", "S22", "S12", "s_max", "s_min", "von_mises")
        columns = [np.asarray(getattr(self, name)) for name in names]
        if any(col.ndim != 1 or col.shape != columns[0].shape for col in columns):
            raise ValueError("Stress columns must be 1-D arrays of equal length")

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("element", *names))
            for element, values in enumerate(zip(*columns), start=1):
                writer.writerow((element, *values))
