"""Solve assembled linear static systems with two displacement DOFs per node.

The solver enforces zero displacement at fixed degrees of freedom (DOFs)
and reports support reactions from the residual of the full system.
"""

import numpy as np

from .boundary import BoundaryConditions
from .results import Solution

DEFAULT_LOAD_SCALE = 500.0


def solve(K, bc, load_scale=DEFAULT_LOAD_SCALE):
    """Compute nodal displacements and support reactions for a static load.

    Parameters
    ----------
    K : numpy.ndarray, shape (2*n, 2*n)
        Assembled global stiffness matrix for ``n`` nodes. The two DOFs
        for each node occupy consecutive rows and columns.
    bc : BoundaryConditions
        Provides the fixed and free DOF indices and the nodal loads.
        Flattening ``bc.loads`` in row-major order must give one force
        component per DOF in the same order as ``K``.
    load_scale : float, optional
        Multiplier applied to all load components. The default, 500.0,
        reproduces the legacy convention: convert kN to N (1000.0) and
        apply a half-load symmetry factor (0.5). Use 1.0 to leave loads
        unchanged.

    Returns
    -------
    Solution
        ``u`` contains the displacements as an ``(n, 2)`` array;
        ``u_flat`` contains the same values in global DOF order.
        The fixed DOFs have zero displacement. ``reactions`` contains
        the entries of ``K @ u_flat - f`` at ``fixed_dofs``, in that
        order, where ``f`` is the scaled load vector. ``load_scale``
        records the multiplier used.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the free-DOF stiffness matrix is singular and the reduced
        system cannot be solved uniquely.
    """
    fixed = bc.fixed_dofs()
    free = bc.free_dofs()
    f = bc.loads.ravel() * load_scale

    K_ff = K[np.ix_(free, free)]
    u_flat = np.zeros(K.shape[0])
    u_flat[free] = np.linalg.solve(K_ff, f[free])

    reactions = (K @ u_flat - f)[fixed]
    return Solution(
        u=u_flat.reshape(-1, 2),
        u_flat=u_flat,
        reactions=reactions,
        fixed_dofs=fixed,
        load_scale=load_scale,
    )
