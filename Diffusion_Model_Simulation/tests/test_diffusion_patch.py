"""Patch tests: linear fields must be reproduced exactly on any valid mesh.

A linear concentration has a constant gradient, so it solves the steady
problem div(D grad u) = 0 and lies in the Q4 finite element space. Any error
above round-off therefore means the elements or the assembly are wrong.

`backward_euler` only supports u = 0 on the walls, so these tests solve the
steady system K u = 0 directly with the linear field prescribed on the walls.
"""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh

D = 0.7


def patch_setup(distorted):
    """4x4 unit-square mesh, optionally with its interior nodes moved."""
    coord, elemconn = create_rect_mesh(1.0, 1.0, 4, 4)
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))
    if distorted:
        rng = np.random.default_rng(0)
        coord[free] += rng.uniform(-0.05, 0.05, (len(free), 2))  # spacing is 0.25
    K, _ = assemble(coord, elemconn, D)
    return coord, K, free, fixed


@pytest.mark.parametrize("distorted", [False, True])
class TestPatchTest:
    @pytest.mark.parametrize(
        "c0,cx,cy",
        [(2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (2.0, 3.0, -1.5)],
    )
    def test_linear_field_reproduced_exactly(self, distorted, c0, cx, cy):
        coord, K, free, fixed = patch_setup(distorted)
        exact = c0 + cx * coord[:, 0] + cy * coord[:, 1]

        K = K.toarray()
        rhs = -K[np.ix_(free, fixed)] @ exact[fixed]
        u_free = np.linalg.solve(K[np.ix_(free, free)], rhs)

        assert np.allclose(u_free, exact[free], atol=1e-12)

    def test_energy_matches_constant_gradient(self, distorted):
        # u' K u is the integral of D |grad u|^2 over the unit square.
        coord, K, _, _ = patch_setup(distorted)
        u = 3.0 * coord[:, 0] - 1.5 * coord[:, 1]
        assert u @ (K @ u) == pytest.approx(D * (3.0**2 + 1.5**2))
