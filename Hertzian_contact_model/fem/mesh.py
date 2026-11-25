"""Mesh generation, loading, and geometry queries."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    """A 2D quadrilateral mesh.

    Attributes
    ----------
    coords : (n_nodes, 2) array of node coordinates.
    elemconn : (n_elements, 4) array of element connectivity, 0-based.
    """

    coords: np.ndarray
    elemconn: np.ndarray

    @property
    def n_nodes(self):
        return self.coords.shape[0]

    @property
    def n_elements(self):
        return self.elemconn.shape[0]

    def element_coords(self, e):
        return self.coords[self.elemconn[e]]

    @classmethod
    def rect(cls, a, b, nx, ny):
        """Structured nx-by-ny quad mesh of the rectangle [0, a] x [0, b]."""
        xs = np.linspace(0.0, a, nx + 1)
        ys = np.linspace(0.0, b, ny + 1)
        coords = np.array([[x, y] for y in ys for x in xs])
        elemconn = np.zeros((nx * ny, 4), dtype=int)
        e = 0
        for j in range(ny):
            for i in range(nx):
                n1 = j * (nx + 1) + i
                elemconn[e] = [n1, n1 + 1, n1 + nx + 2, n1 + nx + 1]
                e += 1
        return cls(coords, elemconn)

    @classmethod
    def disk(cls, r, nr, ntheta):
        """Polar quad mesh of the quarter disk of radius r.

        The innermost ring consists of quads collapsed to triangles at the
        origin (node 0 repeated), matching the original MATLAB convention.
        """
        coords = [[0.0, 0.0]]
        for k in range(1, nr + 1):
            rk = r * k / nr
            for l in range(ntheta + 1):
                theta = np.pi / 2 * l / ntheta
                coords.append([rk * np.cos(theta), rk * np.sin(theta)])
        coords = np.array(coords)

        def node(k, l):
            return (k - 1) * (ntheta + 1) + l + 1

        elemconn = []
        for l in range(ntheta):
            elemconn.append([0, 0, node(1, l), node(1, l + 1)])
        for k in range(1, nr):
            for l in range(ntheta):
                elemconn.append(
                    [node(k, l), node(k + 1, l), node(k + 1, l + 1), node(k, l + 1)]
                )
        return cls(coords, np.array(elemconn, dtype=int))

    @classmethod
    def from_files(cls, directory="."):
        """Load a mesh from the legacy 1-based text files."""
        coords = np.loadtxt(
            f"{directory}/coord.txt", comments=["#", "%"], ndmin=2
        )
        elemconn = (
            np.loadtxt(
                f"{directory}/elemconn.txt", comments=["#", "%"], ndmin=2
            ).astype(int)
            - 1
        )
        return cls(coords, elemconn)

    def nodes_on(self, axis, value=0.0, tol=1e-9):
        """Indices of nodes whose coordinate along `axis` (0=x, 1=y) is ~value."""
        return np.where(np.abs(self.coords[:, axis] - value) < tol)[0]

    def elements_on(self, axis, value=0.0, tol=1e-9):
        """Indices of elements with exactly two nodes on the given edge line."""
        edge_nodes = self.nodes_on(axis, value, tol)
        in_edge = np.isin(self.elemconn, edge_nodes)
        return np.where(in_edge.sum(axis=1) == 2)[0]
