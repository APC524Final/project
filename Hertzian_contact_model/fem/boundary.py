"""Boundary conditions: per-DOF fixed flags and external nodal loads."""

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh


@dataclass
class BoundaryConditions:
    """Displacement constraints and nodal forces for a 2-DOF-per-node mesh.

    Attributes
    ----------
    fixed : numpy.ndarray of shape (n_nodes, 2)
        Constraint flags for the x and y displacements, respectively. A
        nonzero flag prescribes zero displacement; a zero flag leaves it free.
    loads : numpy.ndarray of shape (n_nodes, 2)
        External nodal forces. Each row contains the x and y force components
        at the corresponding node.
    """

    fixed: np.ndarray
    loads: np.ndarray

    def __post_init__(self):
        """Convert both inputs to float arrays and check that their shapes match.

        Raises
        ------
        ValueError
            If the shapes differ. The expected two-column layout is not
            checked independently.
        """
        self.fixed = np.asarray(self.fixed, dtype=float)
        self.loads = np.asarray(self.loads, dtype=float)
        if self.fixed.shape != self.loads.shape:
            raise ValueError("fixed and loads must have the same (n, 2) shape")

    def free_dofs(self):
        """Return the global indices of unconstrained displacement DOFs.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of indices with zero constraint flags, in
            ascending order. Node ``i`` has x index ``2*i`` and y index
            ``2*i + 1``.
        """
        return np.where(self.fixed.ravel() == 0)[0]

    def fixed_dofs(self):
        """Return the global indices of constrained displacement DOFs.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of indices with nonzero constraint flags,
            in ascending order. Node ``i`` has x index ``2*i`` and y index
            ``2*i + 1``.
        """
        return np.where(self.fixed.ravel() != 0)[0]

    def fix_node(self, node, fx=True, fy=True):
        """Prescribe zero displacement for selected components at a node.

        Parameters
        ----------
        node : int
            Index of the node in the constraint array.
        fx : bool, optional
            If True (default), fix the x displacement. If False, leave the
            existing x constraint unchanged.
        fy : bool, optional
            If True (default), fix the y displacement. If False, leave the
            existing y constraint unchanged.
        """
        if fx:
            self.fixed[node, 0] = 1.0
        if fy:
            self.fixed[node, 1] = 1.0

    def point_load(self, node, fx=0.0, fy=0.0):
        """Replace both force components at a node rather than adding to them.

        Parameters
        ----------
        node : int
            Index of the node in the load array.
        fx : float, optional
            New x force component. Defaults to zero, even if the node
            previously had a nonzero x force.
        fy : float, optional
            New y force component. Defaults to zero, even if the node
            previously had a nonzero y force.
        """
        self.loads[node] = [fx, fy]

    @classmethod
    def none(cls, n_nodes):
        """Create boundary conditions with no constraints or applied forces.

        Parameters
        ----------
        n_nodes : int
            Number of mesh nodes.

        Returns
        -------
        BoundaryConditions
            A new instance with zero-filled constraint and load arrays of
            shape ``(n_nodes, 2)``.
        """
        return cls(np.zeros((n_nodes, 2)), np.zeros((n_nodes, 2)))

    @classmethod
    def from_files(cls, directory="."):
        """Read constraint flags and force components from legacy text files.

        Parameters
        ----------
        directory : str or pathlib.Path, optional
            Directory containing ``bc_code.txt`` (constraint flags) and
            ``loads.txt`` (nodal forces). Both files should have one row per
            node, with whitespace-separated x and y columns. ``#`` and ``%``
            mark comments. Defaults to the current directory.

        Returns
        -------
        BoundaryConditions
            Constraints and loads in file row order.

        Raises
        ------
        OSError
            If either file cannot be read.
        ValueError
            If a file cannot be parsed as numeric data or the resulting
            arrays have different shapes.
        """
        fixed = np.loadtxt(
            f"{directory}/bc_code.txt", comments=["#", "%"], ndmin=2
        )
        loads = np.loadtxt(
            f"{directory}/loads.txt", comments=["#", "%"], ndmin=2
        )
        return cls(fixed, loads)

    @classmethod
    def roller_point_load(cls, mesh, load_pos, load_value=-1.0):
        """Apply axis-aligned roller constraints and a single vertical load.

        Fix x displacement where ``abs(x) < 1e-9`` and y displacement where
        ``abs(y) < 1e-9``. At the loaded node, override these rules: fix x
        and leave y free, even if the node lies on the y=0 edge.

        Parameters
        ----------
        mesh : Mesh
            Mesh supplying the node count and the x and y coordinates of
            each node.
        load_pos : array_like of shape (2,)
            Target position in mesh coordinates. The load is applied to the
            nearest node by Euclidean distance; ties use the first such node
            in mesh order.
        load_value : float, optional
            Signed y force at the selected node. Defaults to -1.0.

        Returns
        -------
        BoundaryConditions
            The resulting constraints and loads. All force components other
            than the selected node's y force are zero.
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
