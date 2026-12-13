"""Reference-square interpolation and stiffness integration for a Q4 element.

The element uses the same four bilinear shape functions to interpolate physical
coordinates and in-plane displacements. All evaluation methods take natural
coordinates (xi, eta); displacement gradients and strains are expressed in the
physical (x, y) coordinate system.
"""

from enum import Enum

import numpy as np


class Quadrature(Enum):
    """Gauss integration rules on the reference square [-1, 1] x [-1, 1].

    Each member's value is a tuple of (xi, eta, weight) triples. FULL uses a
    2-by-2 Gauss rule with unit weights. REDUCED uses the center point with
    weight 4, the area of the reference square.
    """

    FULL = (
        (1 / np.sqrt(3), 1 / np.sqrt(3), 1.0),
        (1 / np.sqrt(3), -1 / np.sqrt(3), 1.0),
        (-1 / np.sqrt(3), 1 / np.sqrt(3), 1.0),
        (-1 / np.sqrt(3), -1 / np.sqrt(3), 1.0),
    )
    REDUCED = ((0.0, 0.0, 4.0),)


class Q4Element:
    """Four-node bilinear quadrilateral for small-strain analysis in 2D.

    Local nodes 1 through 4 correspond to the reference corners (-1, -1),
    (1, -1), (1, 1), and (-1, 1), respectively. Each node has a displacement
    u along x and v along y. Element vectors and matrices use the local order
    [u1, v1, u2, v2, u3, v3, u4, v4].
    """

    N_NODES = 4
    N_DOF = 8

    def __init__(self, coords):
        """Initialize the element from its physical node coordinates.

        Parameters
        ----------
        coords : array_like of shape (4, 2)
            Rows are (x, y) pairs in local node order. Supply a nondegenerate
            quadrilateral with a positive Jacobian determinant throughout the
            reference square. Shape and element orientation are not validated.
        """
        self.coords = np.asarray(coords, dtype=float)

    @staticmethod
    def shape_functions(xi, eta):
        """Evaluate the four interpolation weights at natural coordinates (xi, eta).

        For scalar xi and eta, return an array of shape (4,) in local node
        order. Its dot product with four nodal values interpolates that
        quantity at the evaluation point.
        """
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
        """Differentiate the shape functions with respect to natural coordinates.

        For scalar xi and eta, return (dNxi, dNeta), each an array of shape
        (4,) in local node order. Entry k is the derivative of shape function
        k with respect to xi in the first array and eta in the second.
        """
        dNxi = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
        dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
        return dNxi, dNeta

    def jacobian(self, xi, eta):
        """Return the (2, 2) geometry Jacobian at natural coordinates (xi, eta).

        Rows correspond to differentiation with respect to xi and eta;
        columns correspond to x and y. With this convention the first row
        is [dx/dxi, dy/dxi] and the second is [dx/deta, dy/deta].
        """
        dNxi, dNeta = self.shape_derivs(xi, eta)
        return np.array([dNxi, dNeta]) @ self.coords

    def gradient(self, xi, eta):
        """Return physical shape-function gradients at natural coordinates (xi, eta).

        The result has shape (2, 4). Column k contains [dN_k/dx, dN_k/dy]
        for local node k. A singular geometry Jacobian at the evaluation
        point raises numpy.linalg.LinAlgError.
        """
        dNxi, dNeta = self.shape_derivs(xi, eta)
        inv_jac = np.linalg.inv(self.jacobian(xi, eta))
        return inv_jac @ np.array([dNxi, dNeta])

    def B(self, xi, eta):
        """Return the (3, 8) strain-displacement matrix at (xi, eta).

        Multiplying this matrix by the interleaved local displacement vector
        gives [eps_xx, eps_yy, gamma_xy]. The third component is engineering
        shear strain, du/dy + dv/dx, not tensor shear strain.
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
        """Integrate the element stiffness over the physical quadrilateral.

        Parameters
        ----------
        D : array_like of shape (3, 3)
            Constant constitutive matrix mapping [eps_xx, eps_yy, gamma_xy]
            to [sigma_xx, sigma_yy, tau_xy], e.g., for plane stress or
            plane strain.
        thickness : float, optional
            Uniform out-of-plane thickness. Defaults to 1.0.
        quadrature : Quadrature, optional
            Integration rule. The default is FULL. REDUCED uses one point
            and can introduce non-rigid zero-energy modes; no stabilization
            is applied.

        Returns
        -------
        numpy.ndarray of shape (8, 8)
            Stiffness matrix in local DOF order. Each quadrature point
            contributes B.T @ D @ B scaled by its weight, the signed
            Jacobian determinant, and the thickness.
        """
        k = np.zeros((self.N_DOF, self.N_DOF))
        for xi, eta, w in quadrature.value:
            B = self.B(xi, eta)
            jac = self.jacobian(xi, eta)
            k += w * B.T @ D @ B * np.linalg.det(jac)
        return thickness * k

    @staticmethod
    def dof_map(nodes):
        """Map an ordered sequence of zero-based node IDs to global DOF indices.

        Each node ID n contributes [2*n, 2*n + 1] for its u and v DOFs.
        Input order is preserved. Passing the four element node IDs in local
        order returns a flat integer array of length eight for assembly.
        """
        return (2 * np.asarray(nodes, dtype=int)[:, None] + np.array([0, 1])).ravel()
