"""The exact solution and error norm, plus the full Gaussian blob problem."""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.exact import exact_solution
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.postprocess import rel_l2_error
from Diffusion_Model_Simulation.fem.solver import backward_euler

A, SIGMA0, D = 10.0, 0.05, 0.01  # same values as the command-line solver


def gaussian(coord, peak, variance):
    r2 = np.sum((coord - 0.5) ** 2, axis=1)
    return peak * np.exp(-r2 / (2 * variance))


class TestExactSolution:
    def test_matches_initial_gaussian(self):
        coord, _ = create_rect_mesh(1.0, 1.0, 16, 16)
        u = exact_solution(coord, 0.0, A, SIGMA0, D)
        assert np.allclose(u, gaussian(coord, A, SIGMA0**2), atol=1e-10)

    def test_zero_on_walls(self):
        coord, _ = create_rect_mesh(1.0, 1.0, 16, 16)
        u = exact_solution(coord, 0.5, A, SIGMA0, D)
        assert np.allclose(u[boundary_nodes(coord, 1.0, 1.0)], 0.0, atol=1e-12)

    def test_matches_free_space_spreading_at_early_time(self):
        # Before the blob reaches the walls it is a Gaussian whose variance
        # grows by 2 D t while its peak drops to conserve mass.
        coord, _ = create_rect_mesh(1.0, 1.0, 16, 16)
        t = 0.1
        variance = SIGMA0**2 + 2 * D * t
        expected = gaussian(coord, A * SIGMA0**2 / variance, variance)
        u = exact_solution(coord, t, A, SIGMA0, D)
        assert np.allclose(u, expected, atol=1e-6)


class TestRelativeL2Error:
    def test_hand_calculations(self):
        coord, elemconn = create_rect_mesh(1.0, 1.0, 4, 4)
        _, M = assemble(coord, elemconn, D)
        u = 1.0 + coord[:, 0]
        assert rel_l2_error(M, u, u) == 0.0
        assert rel_l2_error(M, 1.1 * u, u) == pytest.approx(0.1)


class TestGaussianBlob:
    def test_error_stays_below_one_percent(self):
        coord, elemconn = create_rect_mesh(1.0, 1.0, 32, 32)
        K, M = assemble(coord, elemconn, D)
        free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))
        u0 = gaussian(coord, A, SIGMA0**2)
        errors = []

        def record(n, t, u):
            errors.append(rel_l2_error(M, u, exact_solution(coord, t, A, SIGMA0, D)))

        backward_euler(K, M, u0, free, fixed, 0.01, 100, callback=record)
        assert len(errors) == 100
        assert max(errors) < 0.01
