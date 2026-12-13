"""Containers for nodal displacement results and element-center strains and stresses.

The CSV exporters preserve mesh order and label nodes and elements starting at 1.
"""

from dataclasses import dataclass

import numpy as np
import csv

@dataclass
class Solution:
    """Displacements and support reactions from a two-dimensional linear solve.

    Attributes
    ----------
    u : numpy.ndarray, shape (n_nodes, 2)
        Nodal displacements in mesh-node order. Columns 0 and 1 contain the
        x- and y-displacements, respectively.
    u_flat : numpy.ndarray, shape (2*n_nodes,)
        The same displacements in interleaved degree-of-freedom (DOF) order:
        ``[ux_0, uy_0, ux_1, uy_1, ...]``.
    reactions : numpy.ndarray, shape (n_fixed,)
        Signed reaction forces at constrained DOFs. Entry ``i`` corresponds
        to the DOF indexed by ``fixed_dofs[i]``.
    fixed_dofs : numpy.ndarray, shape (n_fixed,)
        Zero-based indices of constrained DOFs in the interleaved ordering
        used by ``u_flat``.
    load_scale : float
        Factor applied to the loads before solving.
    """

    u: np.ndarray
    u_flat: np.ndarray
    reactions: np.ndarray
    fixed_dofs: np.ndarray
    load_scale: float

    def write_displacements_csv(self, path, mesh):
        """Write original coordinates and displacements, one row per mesh node.

        The header is ``node,x,y,ux,uy``. Node labels start at 1, so the row
        labeled ``1`` contains ``mesh.coords[0]`` and ``self.u[0]``.

        Parameters
        ----------
        path : str or path-like
            Destination for the UTF-8 CSV file. An existing file is overwritten.
        mesh : object
            Mesh with a node count ``n_nodes`` and original coordinates
            ``coords`` in the same node order as ``self.u``.

        Raises
        ------
        ValueError
            If ``mesh.coords`` or ``self.u`` does not have shape
            ``(mesh.n_nodes, 2)``.
        """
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
        """Return the x-displacement at each node as a 1-D view of ``u``."""
        return self.u[:, 0]

    @property
    def uy(self):
        """Return the y-displacement at each node as a 1-D view of ``u``."""
        return self.u[:, 1]

    @property
    def total_reaction(self):
        """Return the signed scalar sum of all constrained-DOF reactions.

        This adds components across directions; it is not a resultant force
        vector or its magnitude.
        """
        return float(np.sum(self.reactions))


@dataclass
class StressResults:
    """Strains and stresses evaluated at element centers.

    Each array has shape ``(n_elements,)``. Index ``i`` refers to the same
    mesh element in every array.

    Attributes
    ----------
    eps_xx : numpy.ndarray
        Normal strain in the x-direction.
    eps_yy : numpy.ndarray
        Normal strain in the y-direction.
    gamma_xy : numpy.ndarray
        Engineering shear strain in the xy-plane.
    S11 : numpy.ndarray
        Normal stress in the x-direction.
    S22 : numpy.ndarray
        Normal stress in the y-direction.
    S12 : numpy.ndarray
        Shear stress in the xy-plane.
    s_max : numpy.ndarray
        Larger in-plane principal stress.
    s_min : numpy.ndarray
        Smaller in-plane principal stress.
    von_mises : numpy.ndarray
        Equivalent von Mises stress.
    """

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
        """Write center stresses, one row per element in mesh order.

        The header is ``element,S11,S22,S12,s_max,s_min,von_mises``.
        Element labels start at 1. Strain arrays are not exported.

        Parameters
        ----------
        path : str or path-like
            Destination for the UTF-8 CSV file. An existing file is overwritten.

        Raises
        ------
        ValueError
            If any stress column is not one-dimensional or the stress columns
            have different lengths.
        """
        names = ("S11", "S22", "S12", "s_max", "s_min", "von_mises")
        columns = [np.asarray(getattr(self, name)) for name in names]
        if any(col.ndim != 1 or col.shape != columns[0].shape for col in columns):
            raise ValueError("Stress columns must be 1-D arrays of equal length")

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("element", *names))
            for element, values in enumerate(zip(*columns), start=1):
                writer.writerow((element, *values))
