import numpy as np

def create_rect_mesh(a, b, nx, ny):
    """Build a uniform quadrilateral mesh of the rectangle [0, a] x [0, b].

    Parameters
    ----------
    a : float
        Width of the rectangle in the x direction.
    b : float
        Height of the rectangle in the y direction.
    nx : int
        Number of elements in the x direction.
    ny : int
        Number of elements in the y direction.

    Returns
    -------
    coord : ndarray of shape ((nx + 1) * (ny + 1), 2)
        Node coordinates, one ``(x, y)`` pair per row. Nodes are listed
        left to right within each row, starting with the bottom row.
    elemconn : ndarray of int, shape (nx * ny, 4)
        Node numbers for each element, ordered bottom left, bottom right,
        top right, top left. Node numbers are 1-based: use
        ``coord[elemconn[e] - 1]`` to get the corners of element ``e``.

    See Also
    --------
    boundary_nodes : Find the 0-based indices of nodes on the rectangle walls.
    """
    xs = np.linspace(0.0, a, nx + 1)
    ys = np.linspace(0.0, b, ny + 1)
    coord = np.array([[x, y] for y in ys for x in xs])
    elemconn = np.zeros((nx * ny, 4), dtype=int)
    e = 0
    for j in range(ny):
        for i in range(nx):
            n1 = j * (nx + 1) + i + 1               # 1-based, same as Hertzian
            elemconn[e] = [n1, n1 + 1, n1 + nx + 2, n1 + nx + 1]
            e += 1
    return coord, elemconn

def boundary_nodes(coord, a, b, tol=1e-9):
    """Find the nodes that lie on the walls of the rectangle [0, a] x [0, b].

    A node is on a wall if its x coordinate is within ``tol`` of 0 or ``a``,
    or its y coordinate is within ``tol`` of 0 or ``b``.

    Parameters
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Node coordinates, one ``(x, y)`` row per node.
    a : float
        Width of the rectangle (position of the right wall).
    b : float
        Height of the rectangle (position of the top wall).
    tol : float, optional
        Largest distance from a wall at which a node still counts as on it.
        The default is 1e-9.

    Returns
    -------
    nodes : ndarray of int
        Sorted, **0-based** indices of the wall nodes. Note that
        :func:`create_rect_mesh` numbers nodes from 1 in its connectivity,
        so these indices are one lower than the node numbers there.

    Raises
    ------
    IndexError
        If ``coord`` is not two-dimensional.
    TypeError
        If ``coord`` is a list rather than a NumPy array.

    Notes
    -----
    The walls are not checked against the mesh. If ``a`` or ``b`` does not
    match the actual size of the mesh, the nodes on that wall are silently
    left out.

    See Also
    --------
    create_rect_mesh : Builds a mesh whose walls this function finds.
    Diffusion_Model_Simulation.fem.boundary.split_dofs :
        Splits all nodes into free and fixed ones.

    Examples
    --------
    On a 2 x 2 element mesh, only the center node (index 4) is inside:

    >>> coord, _ = create_rect_mesh(1.0, 1.0, 2, 2)
    >>> boundary_nodes(coord, 1.0, 1.0)
    array([0, 1, 2, 3, 5, 6, 7, 8])
    """
    x, y = coord[:, 0], coord[:, 1]
    on = (abs(x) < tol) | (abs(x - a) < tol) | (abs(y) < tol) | (abs(y - b) < tol)
    return np.where(on)[0]                           # 0-based indices