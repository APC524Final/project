import numpy as np
from .parallel import parallel_map

def exact_solution(coord, t, A, sigma0, D, kmax=60):
    """Evaluate the 2D diffusion solution on the unit square at time ``t``.

    The solution is evaluated as a truncated Fourier sine series for a
    Gaussian profile centered at (0.5, 0.5) with zero boundary values.

    Parameters
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Evaluation points, with x in the first column and y in the second.
    t : float
        Time at which to evaluate the solution.
    A : float
        Amplitude of the initial Gaussian.
    sigma0 : float
        Standard deviation of the initial Gaussian in each direction.
    D : float
        Diffusion coefficient.
    kmax : int, optional
        Exclusive upper bound on the mode index in each direction. Only
        positive odd indices are used. Default is 60.

    Returns
    -------
    ndarray of shape (n_nodes,)
        Solution values in the same order as the rows of ``coord``.
    """
    k = np.arange(1, kmax, 2)
    s_k = (-1.0) ** ((k - 1) // 2)
    K2 = k[:, None]**2 + k[None, :]**2
    Sx = np.sin(np.pi * np.outer(coord[:, 0], k))
    Sy = np.sin(np.pi * np.outer(coord[:, 1], k))
    c = A * 8 * np.pi * sigma0**2 * np.outer(s_k, s_k) * np.exp(-(sigma0**2/2 + D*t) * np.pi**2 * K2)
    return np.sum((Sx @ c) * Sy, axis=1)


def _exact_task(task):
    """Evaluate :func:`exact_solution` for one ``(coord, t, A, sigma0, D)`` tuple.

    Module-level so it can be pickled and sent to worker processes.
    """
    coord, t, A, sigma0, D = task
    return exact_solution(coord, t, A, sigma0, D)


def exact_solutions(coord, times, A, sigma0, D, workers=1, executor=None):
    """Evaluate the exact solution at several times, one task per time.

    Parameters
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Node coordinates.
    times : sequence of float
        Times to evaluate at.
    A, sigma0, D : float
        Amplitude, initial width and diffusion coefficient, as in
        :func:`exact_solution`.
    workers : int, optional
        Number of worker processes the executor holds. 1 (default) runs
        serially.
    executor : concurrent.futures.Executor or None, optional
        Pool to run the evaluations on. None runs serially.

    Returns
    -------
    list of ndarray of shape (n_nodes,)
        Exact nodal values, in the order of ``times``.
    """
    tasks = [(coord, t, A, sigma0, D) for t in times]
    return parallel_map(_exact_task, tasks, workers, executor)