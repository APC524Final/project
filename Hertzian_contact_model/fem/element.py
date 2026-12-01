"""Q4 quadrilateral element: shape functions, strain-displacement matrix,
and element stiffness."""

from enum import Enum

import numpy as np


class Quadrature(Enum):
    """Gauss quadrature rules on the reference square.

    Each value is a tuple of (xi, eta, weight) points.
    """

    FULL = (
        (1 / np.sqrt(3), 1 / np.sqrt(3), 1.0),
        (1 / np.sqrt(3), -1 / np.sqrt(3), 1.0),
        (-1 / np.sqrt(3), 1 / np.sqrt(3), 1.0),
        (-1 / np.sqrt(3), -1 / np.sqrt(3), 1.0),
    )
    REDUCED = ((0.0, 0.0, 4.0),)


class Q4Element:
    """4-node bilinear quadrilateral with 2 DOFs (u, v) per node.

    Local node ordering and DOF layout follow the reference element
    corners (-1,-1), (1,-1), (1,1), (-1,1); the 8 local DOFs are
    interleaved as [u1, v1, u2, v2, u3, v3, u4, v4].
    """

    N_NODES = 4
    N_DOF = 8

    def __init__(self, coords):
        """coords : (4, 2) array of the element's node coordinates."""
        self.coords = np.asarray(coords, dtype=float)

    @staticmethod
    def shape_functions(xi, eta):
        """Values of the 4 bilinear shape functions at (xi, eta)."""
        return np.array(
            [
                (1 - xi) * (1 - eta),
                (1 + xi) * (1 - eta),
                (1 + xi) * (1 + eta),
                (1 - xi) * (1 + eta),
            ]
        ) / 4

    @staticmethod
    def shape_derivs(xi, eta):
        """Derivatives of the shape functions w.r.t. the natural coords."""
        dNxi = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
        dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
        return dNxi, dNeta

    def jacobian(self, xi, eta):
        """2x2 Jacobian d(x, y)/d(xi, eta) at (xi, eta)."""
        dNxi, dNeta = self.shape_derivs(xi, eta)
        return np.array([dNxi, dNeta]) @ self.coords

    def gradient(self, xi, eta):
        """(2, 4) array of shape-function derivatives w.r.t. (x, y)."""
        dNxi, dNeta = self.shape_derivs(xi, eta)
        inv_jac = np.linalg.inv(self.jacobian(xi, eta))
        return inv_jac @ np.array([dNxi, dNeta])

    def B(self, xi, eta):
        """3x8 strain-displacement matrix at (xi, eta).

        Maps the 8 local DOFs to engineering strains
        [eps_xx, eps_yy, gamma_xy].
        """
        grad = self.gradient(xi, eta)
        B = np.zeros((3, self.N_DOF))
        for k in range(self.N_NODES):
            B[0, 2 * k] = grad[0, k]
            B[1, 2 * k + 1] = grad[1, k]
            B[2, 2 * k] = grad[1, k]
            B[2, 2 * k + 1] = grad[0, k]
        return B

    def stiffness(self, D, thickness=1.0, quadrature=Quadrature.FULL):
        """8x8 element stiffness matrix
        K_e = thickness * sum(w * B' D B * det(J)) over the quadrature points.

        D is the 3x3 constitutive matrix.
        """
        k = np.zeros((self.N_DOF, self.N_DOF))
        for xi, eta, w in quadrature.value:
            B = self.B(xi, eta)
            jac = self.jacobian(xi, eta)
            k += w * B.T @ D @ B * np.linalg.det(jac)
        return thickness * k

    @staticmethod
    def dof_map(nodes):
        """Global interleaved DOF indices for the given 0-based node ids."""
        return (2 * np.asarray(nodes, dtype=int)[:, None] + np.array([0, 1])).ravel()
