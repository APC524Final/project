import numpy as np
import scipy.sparse as sp
from .element import element_matrices

def assemble(coord, elemconn, D):
    """Assemble the global diffusion and mass matrices for a Q4 mesh.

    Computes the 4x4 element matrices of every element with
    :func:`~Diffusion_Model_Simulation.fem.element.element_matrices` and adds
    them into sparse global matrices. Where elements share a node, their
    contributions are summed.

    Parameters
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Node coordinates, one ``(x, y)`` row per node.
    elemconn : ndarray of int, shape (n_elements, 4)
        Element connectivity with **1-based** node numbers, listed
        counter-clockwise, as returned by
        :func:`~Diffusion_Model_Simulation.fem.mesh.create_rect_mesh`.
    D : float
        Diffusion coefficient. It scales ``K`` and does not affect ``M``.

    Returns
    -------
    K : scipy.sparse.csr_matrix of shape (n_nodes, n_nodes)
        Global diffusion ("stiffness") matrix. It is symmetric, and each of
        its rows sums to zero.
    M : scipy.sparse.csr_matrix of shape (n_nodes, n_nodes)
        Global consistent mass matrix. It is symmetric, and its entries sum
        to the area of the mesh.

    Raises
    ------
    IndexError
        If a node number in ``elemconn`` is larger than ``n_nodes``, or if
        ``elemconn`` does not have an integer dtype.
    ValueError
        If ``elemconn`` contains the node number 0, which is not valid in
        1-based numbering, or if its rows do not have 4 nodes.
    numpy.linalg.LinAlgError
        If an element is degenerate (for example, two of its nodes are at
        the same point), so its Jacobian cannot be inverted.
    AttributeError
        If ``coord`` is a list rather than a NumPy array.

    Notes
    -----
    Element orientation is not checked. A clockwise element is accepted but
    gives a negative area, which flips the sign of its contributions.

    See Also
    --------
    Diffusion_Model_Simulation.fem.element.element_matrices :
        The per-element matrices being assembled.
    backward_euler : Time-steps the system built from ``K`` and ``M``.

    Examples
    --------
    A single unit-square element:

    >>> from Diffusion_Model_Simulation.fem.mesh import create_rect_mesh
    >>> coord, elemconn = create_rect_mesh(1.0, 1.0, 1, 1)
    >>> K, M = assemble(coord, elemconn, D=1.0)
    >>> K.shape
    (4, 4)
    >>> print(round(M.sum(), 12))
    1.0
    """
    n = coord.shape[0]
    rows, cols, kv, mv = [], [], [], []
    for conn in elemconn:
        nodes = conn - 1
        Ke, Me = element_matrices(coord[nodes], D)
        rows.append(np.repeat(nodes, 4))
        cols.append(np.tile(nodes, 4))
        kv.append(Ke.ravel())
        mv.append(Me.ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    K = sp.coo_matrix((np.concatenate(kv), (r, c)), shape=(n, n)).tocsr()  # duplicates get summed
    M = sp.coo_matrix((np.concatenate(mv), (r, c)), shape=(n, n)).tocsr()
    return K, M