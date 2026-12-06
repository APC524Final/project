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
    """Assemble the global sparse diffusion matrix K and mass matrix M.

    Element matrices are independent of one another, so they are computed
    with :func:`~.parallel.parallel_map`; the scatter into the sparse
    matrices stays serial.

    Parameters
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Node coordinates.
    elemconn : ndarray of shape (n_elements, 4)
        One-based node IDs of each element, counter-clockwise.
    D : float
        Diffusion coefficient.
    workers : int, optional
        Number of worker processes the executor holds. 1 (default) runs
        serially.
    executor : concurrent.futures.Executor or None, optional
        Pool to run the element computations on. None runs serially.

    Returns
    -------
    K, M : scipy.sparse.csr_matrix of shape (n_nodes, n_nodes)
        Global diffusion and mass matrices.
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
