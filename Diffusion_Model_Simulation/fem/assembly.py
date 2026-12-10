import numpy as np
import scipy.sparse as sp
from .element import element_matrices
from .parallel import parallel_map


def _element_task(task):
    """Compute the diffusion and mass matrices of one Q4 element.

    Module-level so it can be pickled and sent to worker processes.

    Parameters
    ----------
    task : tuple
        ``(coord_ele, D)``: the (4, 2) node coordinates of the element and
        the diffusion coefficient.

    Returns
    -------
    Ke, Me : ndarray of shape (4, 4)
        Element diffusion and mass matrices.
    """
    coord_ele, D = task
    return element_matrices(coord_ele, D)


def assemble(coord, elemconn, D, workers=1, executor=None):
    """Assemble the global diffusion and mass matrices for a Q4 mesh.

    Computes the 4x4 element matrices of every element with
    :func:`~Diffusion_Model_Simulation.fem.element.element_matrices` and adds
    them into sparse global matrices. Where elements share a node, their
    contributions are summed. Element matrices are independent of one
    another, so they are computed with :func:`~.parallel.parallel_map`; the
    scatter into the sparse matrices stays serial.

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
    workers : int, optional
        Number of worker processes the executor holds. 1 (default) runs
        serially.
    executor : concurrent.futures.Executor or None, optional
        Pool to run the element computations on. None runs serially.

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
    nodes_all = np.asarray(elemconn) - 1
    tasks = [(coord[nodes], D) for nodes in nodes_all]
    results = parallel_map(_element_task, tasks, workers, executor)

    r = np.repeat(nodes_all, 4, axis=1).ravel()
    c = np.tile(nodes_all, (1, 4)).ravel()
    kv = np.concatenate([Ke.ravel() for Ke, _ in results])
    mv = np.concatenate([Me.ravel() for _, Me in results])
    K = sp.coo_matrix((kv, (r, c)), shape=(n, n)).tocsr()  # duplicates get summed
    M = sp.coo_matrix((mv, (r, c)), shape=(n, n)).tocsr()
    return K, M