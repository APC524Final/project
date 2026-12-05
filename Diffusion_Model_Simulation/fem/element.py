import numpy as np

g = 1 / np.sqrt(3)
GAUSS_2x2 = [(-g, -g), (g, -g), (g, g), (-g, g)]     # all weights = 1

def shape_funcs(xi, eta):
    """Evaluate the bilinear shape functions of a 4-node quadrilateral.

    Parameters
    ----------
    xi : float
        First natural coordinate, in [-1, 1].
    eta : float
        Second natural coordinate, in [-1, 1].

    Returns
    -------
    N : ndarray of shape (4,)
        Shape function values at (xi, eta), ordered counter-clockwise
        starting from node (-1, -1).

    Raises
    ------
    ValueError
        If ``xi`` and ``eta`` are arrays whose shapes cannot be
        broadcast together.

    Examples
    --------
    >>> shape_funcs(0.0, 0.0)
    array([0.25, 0.25, 0.25, 0.25])
    """
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                            (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])

def shape_derivs(xi, eta): 
    """Evaluate the derivatives of the bilinear shape functions.

    Computes the partial derivatives of the four shape functions of a
    4-node quadrilateral with respect to the natural coordinates.

    Parameters
    ----------
    xi : float
        First natural coordinate, in [-1, 1].
    eta : float
        Second natural coordinate, in [-1, 1].

    Returns
    -------
    dN : ndarray of shape (2, 4)
        Shape function derivatives. Row 0 is ``dN/dxi`` and row 1 is
        ``dN/deta``. Columns follow the same node order as
        :func:`shape_funcs` (counter-clockwise from node (-1, -1)).

    Raises
    ------
    None explicitly. Inputs are not range-checked; values outside
    [-1, 1] give extrapolated results.

    See Also
    --------
    shape_funcs : The shape functions themselves.
    element_matrices : Uses these derivatives to build the Jacobian.

    Examples
    --------
    >>> shape_derivs(0.0, 0.0)
    array([[-0.25,  0.25,  0.25, -0.25],
           [-0.25, -0.25,  0.25,  0.25]])
    """
    dNxi  = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
    dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
    return np.vstack([dNxi, dNeta])

def element_matrices(coord_ele, D):
    """Compute the element diffusion (stiffness) and mass matrices.

    Uses 2x2 Gauss quadrature on a bilinear quadrilateral element.

    Parameters
    ----------
    coord_ele : ndarray of shape (4, 2)
        (x, y) coordinates of the element's four nodes, ordered
        counter-clockwise.
    D : float
        Diffusion coefficient.

    Returns
    -------
    Ke : ndarray of shape (4, 4)
        Element diffusion matrix, ``D * ∫ Bᵀ B dA``.
    Me : ndarray of shape (4, 4)
        Element mass matrix, ``∫ Nᵀ N dA``.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the Jacobian is singular at a Gauss point (degenerate element,
        e.g. collinear or coincident nodes).

    Examples
    --------
    >>> import numpy as np
    >>> square = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    >>> Ke, Me = element_matrices(square, D=1.0)
    >>> np.round(Ke[0], 4)
    array([ 0.6667, -0.1667, -0.3333, -0.1667])
    >>> round(Me.sum(), 4)   # total = element area
    1.0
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