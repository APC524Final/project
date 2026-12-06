import numpy as np
from scipy.sparse.linalg import splu

def backward_euler(K, M, u0, free, fixed, dt, num_steps, callback=None):
    """Advance the diffusion equation in time with the backward Euler method.

    Each step solves

    .. math:: (M + \\Delta t\\, K)\\, u^{n+1} = M\\, u^{n}

    for the free nodes, with ``u = 0`` held at the fixed nodes. The matrix
    on the left is the same at every step, so it is factorized once with a
    sparse LU decomposition and reused.

    Parameters
    ----------
    K : scipy.sparse matrix of shape (n_nodes, n_nodes)
        Global diffusion matrix, from
        :func:`~Diffusion_Model_Simulation.fem.assembly.assemble`.
    M : scipy.sparse matrix of shape (n_nodes, n_nodes)
        Global mass matrix, from
        :func:`~Diffusion_Model_Simulation.fem.assembly.assemble`.
    u0 : ndarray of float, shape (n_nodes,)
        Initial concentration at every node. It is not modified.
    free : array_like of int
        0-based indices of the nodes to solve for.
    fixed : array_like of int
        0-based indices of the nodes held at ``u = 0`` (Dirichlet nodes).
        Together with ``free``, it should list every node exactly once.
    dt : float
        Time step. Backward Euler is stable for any ``dt > 0``.
    num_steps : int
        Number of time steps to take. With 0, ``u0`` is returned with its
        fixed nodes set to zero.
    callback : callable, optional
        Called after every step as ``callback(n, t, u)``, where ``n`` is the
        step number starting at 1, ``t = n * dt`` and ``u`` is the solution
        at that time. Use it to record errors or save frames.

    Returns
    -------
    u : ndarray of shape (n_nodes,)
        Concentration at the final time ``num_steps * dt``, with zeros at
        the fixed nodes.

    Raises
    ------
    AttributeError
        If ``K`` or ``M`` is a dense NumPy array instead of a SciPy sparse
        matrix.
    RuntimeError
        If ``M + dt * K`` restricted to the free nodes is singular, for
        example when ``dt`` is negative.
    IndexError
        If ``free`` or ``fixed`` contains an index outside the system, or
        ``u0`` is shorter than the number of nodes.
    Exception
        Any exception raised by ``callback`` is passed on, and stops the
        time stepping.

    Warnings
    --------
    The solution keeps the dtype of ``u0``. An integer ``u0`` silently
    rounds every step down to an integer, so always pass floats.

    See Also
    --------
    Diffusion_Model_Simulation.fem.assembly.assemble : Builds ``K`` and ``M``.
    Diffusion_Model_Simulation.fem.mesh.boundary_nodes :
        Finds the nodes to pass as ``fixed``.

    Examples
    --------
    Spread a Gaussian blob for 100 steps with the walls held at zero:

    >>> import numpy as np
    >>> from Diffusion_Model_Simulation.fem.assembly import assemble
    >>> from Diffusion_Model_Simulation.fem.boundary import split_dofs
    >>> from Diffusion_Model_Simulation.fem.mesh import (
    ...     boundary_nodes, create_rect_mesh)
    >>> coord, elemconn = create_rect_mesh(1.0, 1.0, 32, 32)
    >>> K, M = assemble(coord, elemconn, D=0.01)
    >>> walls = boundary_nodes(coord, 1.0, 1.0)
    >>> free, fixed = split_dofs(len(coord), walls)
    >>> r2 = np.sum((coord - 0.5) ** 2, axis=1)
    >>> u0 = 10.0 * np.exp(-r2 / (2 * 0.05**2))
    >>> u = backward_euler(K, M, u0, free, fixed, dt=0.01, num_steps=100)
    >>> print(round(u.max(), 3))
    1.109

    Record the peak concentration after every step:

    >>> peaks = []
    >>> _ = backward_euler(K, M, u0, free, fixed, 0.01, 3,
    ...                    callback=lambda n, t, u: peaks.append(u.max()))
    >>> len(peaks)
    3
    """
    A = (M + dt * K).tocsr()
    lu = splu(A[free][:, free].tocsc())              # factorize once
    u = u0.copy()
    u[fixed] = 0.0                                   # Dirichlet u = 0
    for n in range(num_steps):
        rhs = (M @ u)[free]                          # for nonzero BC, subtract A[free][:, fixed] @ u_bc
        u_new = np.zeros_like(u)
        u_new[free] = lu.solve(rhs)
        u = u_new
        if callback:
            callback(n + 1, (n + 1) * dt, u)
    return u