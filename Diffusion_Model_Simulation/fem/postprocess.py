import numpy as np

def rel_l2_error(M, u_h, u_ex):
    """Compute the relative L2 error in the norm induced by M.

    Parameters
    ----------
    M : array_like or sparse matrix, shape (n, n)
        Real symmetric positive-definite mass matrix.
    u_h : ndarray, shape (n,)
        Approximate solution vector with real entries.
    u_ex : ndarray, shape (n,)
        Reference solution vector with real entries. Must be nonzero.

    Returns
    -------
    float
        M-norm of the difference divided by the M-norm of the reference.
    """
    e = u_h - u_ex
    return np.sqrt(e @ (M @ e)) / np.sqrt(u_ex @ (M @ u_ex))