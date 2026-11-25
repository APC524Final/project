"""Boundary conditions: per-DOF fixed flags and external nodal loads."""

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh


@dataclass
class BoundaryConditions:
    """Fixed-DOF mask and nodal loads for a 2-DOF-per-node mesh.

    Attributes
    ----------
    fixed : (n_nodes, 2) array; nonzero entry means that DOF is fixed
        (prescribed zero displacement), zero means free.
    loads : (n_nodes, 2) array of external nodal forces [fx, fy].
    """

    fixed: np.ndarray
    loads: np.ndarray

    def __post_init__(self):
        self.fixed = np.asarray(self.fixed, dtype=float)
        self.loads = np.asarray(self.loads, dtype=float)
        if self.fixed.shape != self.loads.shape:
            raise ValueError("fixed and loads must have the same (n, 2) shape")

    def free_dofs(self):
        """Interleaved indices of the free DOFs (2i = x of node i, 2i+1 = y)."""
        return np.where(self.fixed.ravel() == 0)[0]

    def fixed_dofs(self):
        return np.where(self.fixed.ravel() != 0)[0]

    def fix_node(self, node, fx=True, fy=True):
        if fx:
            self.fixed[node, 0] = 1.0
        if fy:
            self.fixed[node, 1] = 1.0

    def point_load(self, node, fx=0.0, fy=0.0):
        self.loads[node] = [fx, fy]

    @classmethod
    def none(cls, n_nodes):
        """All DOFs free, no loads."""
        return cls(np.zeros((n_nodes, 2)), np.zeros((n_nodes, 2)))

    @classmethod
    def from_files(cls, directory="."):
        """Load bc_code.txt and loads.txt in the legacy format."""
        fixed = np.loadtxt(
            f"{directory}/bc_code.txt", comments=["#", "%"], ndmin=2
        )
        loads = np.loadtxt(
            f"{directory}/loads.txt", comments=["#", "%"], ndmin=2
        )
        return cls(fixed, loads)

    @classmethod
    def roller_point_load(cls, mesh, load_pos, load_value=-1.0):
        """Legacy default BCs from the original solver:

        - x fixed on the x=0 edge, y fixed on the y=0 edge
          (the origin gets both);
        - a point load `load_value` (default -1) in y at the node nearest
          `load_pos`, whose x DOF is fixed and y DOF left free.
        """
        fixed = np.zeros((mesh.n_nodes, 2))
        fixed[np.abs(mesh.coords[:, 0]) < 1e-9, 0] = 1.0
        fixed[np.abs(mesh.coords[:, 1]) < 1e-9, 1] = 1.0

        loads = np.zeros((mesh.n_nodes, 2))
        load_node = int(
            np.argmin(np.sum((mesh.coords - np.asarray(load_pos)) ** 2, axis=1))
        )
        loads[load_node, 1] = load_value
        fixed[load_node] = [1.0, 0.0]
        return cls(fixed, loads)
