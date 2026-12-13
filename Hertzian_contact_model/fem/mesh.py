"""Generate, load, and query two-dimensional quadrilateral meshes.

Create structured meshes for rectangles and quarter disks, or load coordinates
and connectivity from legacy text files. Query nodes and elements by their
position relative to an axis-aligned line.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    """A two-dimensional mesh with four node indices per element.

    Attributes
    ----------
    coords : numpy.ndarray of shape (n_nodes, 2)
        Cartesian node coordinates. Row `i` contains the (x, y) coordinates of
        node `i`.
    elemconn : numpy.ndarray of int, shape (n_elements, 4)
        Each row lists an element's four vertices as zero-based indices into
        `coords`, in local vertex order. A collapsed element may repeat a node
        index.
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
        """Create a uniform quadrilateral mesh of the rectangle [0, a] by [0, b].

        Parameters
        ----------
        a, b : float
            Side lengths in the x and y directions, respectively.
        nx, ny : int
            Number of elements in the x and y directions, respectively.

        Returns
        -------
        Mesh
            Mesh with `(nx + 1) * (ny + 1)` nodes and `nx * ny` elements. Nodes
            and elements are numbered row by row, with x varying fastest. Each
            element lists its bottom-left, bottom-right, top-right, and top-left
            vertices.
        """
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
        """Create a polar mesh of the first-quadrant quarter disk centered at the origin.

        Parameters
        ----------
        r : float
            Outer radius of the disk.
        nr : int
            Number of equal radial intervals from the origin to the outer radius.
        ntheta : int
            Number of equal angular intervals from the positive x-axis to the
            positive y-axis.

        Returns
        -------
        Mesh
            Mesh with `1 + nr * (ntheta + 1)` nodes and `nr * ntheta` elements.
            Node 0 is the origin; the remaining nodes are ordered by increasing
            radius, then by increasing angle within each ring. Each innermost
            element has triangular geometry but lists node 0 twice as its first
            two vertices, preserving four-entry connectivity.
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
        """Load node coordinates and element connectivity from legacy text files.

        Parameters
        ----------
        directory : str or path-like, optional
            Directory containing `coord.txt` and `elemconn.txt`. Defaults to the
            current directory. Files are whitespace-delimited; `#` and `%` mark
            comments. Each row of `coord.txt` contains one (x, y) pair. Each row
            of `elemconn.txt` lists four node numbers, with 1 denoting the first
            coordinate row.

        Returns
        -------
        Mesh
            Mesh in file row order, with connectivity converted to zero-based
            integer indices.
        """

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
        """Return the indices of nodes within a tolerance of an axis-aligned line.

        Parameters
        ----------
        axis : {0, 1}
            Coordinate to compare: 0 for x (a vertical line), 1 for y (a
            horizontal line).
        value : float, optional
            Coordinate of the line along `axis`. Defaults to 0.0.
        tol : float, optional
            Absolute tolerance in coordinate units. Defaults to 1e-9.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of zero-based node indices in ascending order.
            A node is included only if `abs(coords[i, axis] - value) < tol`.
        """
        return np.where(np.abs(self.coords[:, axis] - value) < tol)[0]

    def elements_on(self, axis, value=0.0, tol=1e-9):
        """Return the indices of elements with exactly two vertex entries on a line.

        Parameters
        ----------
        axis : {0, 1}
            Coordinate to compare: 0 for x, 1 for y.
        value : float, optional
            Coordinate of the axis-aligned line. Defaults to 0.0.
        tol : float, optional
            Absolute tolerance passed to `nodes_on`. A vertex matches if its
            coordinate differs from `value` by strictly less than `tol`.

        Returns
        -------
        numpy.ndarray
            One-dimensional array of zero-based element indices in ascending order.

        Notes
        -----
        Matches are counted by connectivity entry, not by distinct node. A repeated
        node can therefore count twice. The two matching entries need not be
        adjacent, and the line need not be a mesh boundary.
        """
        edge_nodes = self.nodes_on(axis, value, tol)
        in_edge = np.isin(self.elemconn, edge_nodes)
        return np.where(in_edge.sum(axis=1) == 2)[0]
