import numpy as np

def split_dofs(n_nodes, fixed):
    """Return the free and fixed degree-of-freedom indices.

    Parameters
    ----------
    n_nodes : int
        Number of nodes, with one degree of freedom per node.
    fixed : array_like of int
        Fixed indices in the range [0, n_nodes).

    Returns
    -------
    free : numpy.ndarray
        Indices not in `fixed`, in ascending order.
    fixed : numpy.ndarray
        Input fixed indices as an array, preserving order and duplicates.
    """
    free = np.setdiff1d(np.arange(n_nodes), fixed)
    return free, np.asarray(fixed)