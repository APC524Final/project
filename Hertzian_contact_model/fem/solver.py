"""Linear static solver for the assembled system."""

import numpy as np

from .boundary import BoundaryConditions
from .results import Solution

DEFAULT_LOAD_SCALE = 500.0


def solve(K, bc, load_scale=DEFAULT_LOAD_SCALE):
    """Solve K u = f for the free DOFs and compute reactions.

    Parameters
    ----------
    K : (2n, 2n) assembled global stiffness matrix (interleaved DOFs).
    bc : BoundaryConditions.
    load_scale : factor multiplied onto `bc.loads` before solving to convert default KN to N and allow symmetry condition. The
        default of 500 reproduces the legacy solver's hardcoded
        `* 1000 * 0.5` load scaling; pass 1.0 for unscaled loads.

    Returns
    -------
    Solution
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
