import numpy as np

g = 1 / np.sqrt(3)
GAUSS_2x2 = [(-g, -g), (g, -g), (g, g), (-g, g)]     # all weights = 1

def shape_funcs(xi, eta):
    """Evaluate the four bilinear shape functions on the reference square.

    Parameters
    ----------
    xi, eta : float
        Reference coordinates, each ranging from -1 to 1 within the element.

    Returns
    -------
    numpy.ndarray, shape (4,)
        Shape function values in reference-node order:
        (-1, -1), (1, -1), (1, 1), (-1, 1).
    """
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                            (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])

def shape_derivs(xi, eta):                           # 2x4: [dN/dxi; dN/deta]
    """Evaluate the reference-coordinate derivatives of the shape functions.

    Parameters
    ----------
    xi, eta : float
        Reference coordinates at which to evaluate the derivatives.

    Returns
    -------
    numpy.ndarray, shape (2, 4)
        Row 0 contains derivatives with respect to xi; row 1 contains
        derivatives with respect to eta. Columns follow the node order
        used by `shape_funcs`.
    """
    dNxi  = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
    dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
    return np.vstack([dNxi, dNeta])

def element_matrices(coord_ele, D):
    """Assemble local diffusion and mass matrices using 2-by-2 Gauss quadrature.

    Parameters
    ----------
    coord_ele : array_like, shape (4, 2)
        Physical (x, y) coordinates of the four nodes, in the reference-node
        order used by `shape_funcs`. The mapping must have a positive
        Jacobian determinant at each quadrature point.
    D : float
        Constant, isotropic diffusion coefficient.

    Returns
    -------
    Ke : numpy.ndarray, shape (4, 4)
        Element diffusion stiffness matrix.
    Me : numpy.ndarray, shape (4, 4)
        Consistent element mass matrix with unit capacity coefficient.
    """
    Ke = np.zeros((4, 4))
    Me = np.zeros((4, 4))
    for xi, eta in GAUSS_2x2:
        N = shape_funcs(xi, eta)
        dN = shape_derivs(xi, eta)
        J = dN @ coord_ele                           # 2x2 Jacobian
        detJ = np.linalg.det(J)
        B = np.linalg.solve(J, dN)                   # 2x4: [dN/dx; dN/dy]
        Ke += D * (B.T @ B) * detJ                   # diffusion "stiffness"
        Me += np.outer(N, N) * detJ                  # mass (capacity)
    return Ke, Me