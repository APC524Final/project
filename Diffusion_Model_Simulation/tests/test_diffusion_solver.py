"""Backward Euler time stepping: physics, exact decay, and convergence."""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.postprocess import rel_l2_error
from Diffusion_Model_Simulation.fem.solver import backward_euler


def build_problem(n, D):
    """n x n unit-square mesh with every wall node fixed."""
    coord, elemconn = create_rect_mesh(1.0, 1.0, n, n)
    K, M = assemble(coord, elemconn, D)
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))
    return coord, K, M, free, fixed


def sine_mode(coord):
    return np.sin(np.pi * coord[:, 0]) * np.sin(np.pi * coord[:, 1])


class TestBoundaryAndCallback:
    def test_walls_are_held_at_zero(self):
        coord, K, M, free, fixed = build_problem(4, D=0.1)
        u = backward_euler(K, M, np.ones(len(coord)), free, fixed, 0.01, 3)
        assert np.all(u[fixed] == 0.0)
        assert np.all(u[free] > 0.0)

    def test_initial_condition_is_not_modified(self):
        coord, K, M, free, fixed = build_problem(4, D=0.1)
        u0 = np.ones(len(coord))
        backward_euler(K, M, u0, free, fixed, 0.01, 3)
        assert np.all(u0 == 1.0)

    def test_callback_receives_every_step(self):
        coord, K, M, free, fixed = build_problem(4, D=0.1)
        calls = []
        u = backward_euler(
            K, M, sine_mode(coord), free, fixed, 0.1, 3,
            callback=lambda n, t, u_n: calls.append((n, t, u_n)),
        )
        assert [n for n, _, _ in calls] == [1, 2, 3]
        assert np.allclose([t for _, t, _ in calls], [0.1, 0.2, 0.3])
        assert np.array_equal(calls[-1][2], u)


class TestConservation:
    def test_total_mass_is_conserved_without_fixed_nodes(self):
        # No fixed nodes means insulated walls, so nothing can leave.
        coord, K, M, _, _ = build_problem(8, D=0.3)
        free, fixed = split_dofs(len(coord), np.array([], dtype=int))
        u0 = np.exp(-np.sum((coord - 0.4) ** 2, axis=1) / 0.02)
        u = backward_euler(K, M, u0, free, fixed, 0.01, 10)
        assert not np.allclose(u, u0)
        assert (M @ u).sum() == pytest.approx((M @ u0).sum())


class TestSineModeDecay:
    def test_matches_discrete_decay_factor(self):
        """On a uniform mesh sin(pi x) sin(pi y) keeps its shape exactly.

        It is an eigenvector of the discrete problem, K u = lam M u, so each
        backward Euler step divides it by (1 + dt * lam). This checks the time
        stepping to round-off, with no discretization error to allow for.
        """
        n, D, dt, steps = 8, 0.3, 0.01, 10
        coord, K, M, free, fixed = build_problem(n, D)
        u0 = sine_mode(coord)

        h = 1.0 / n
        c = np.cos(np.pi * h)
        lam = 2 * D * (6 / h**2) * (1 - c) / (2 + c)

        u = backward_euler(K, M, u0, free, fixed, dt, steps)
        assert np.allclose(u, u0 / (1 + dt * lam) ** steps, rtol=0.0, atol=1e-13)


class TestConvergence:
    """Error against the true solution exp(-2 D pi^2 t) sin(pi x) sin(pi y).

    The sine mode is used instead of the Gaussian blob because the blob's space
    and time errors partly cancel, which hides the convergence rates.
    """

    D, T = 1.0, 0.1

    def error(self, n, steps):
        coord, K, M, free, fixed = build_problem(n, self.D)
        u0 = sine_mode(coord)
        u = backward_euler(K, M, u0, free, fixed, self.T / steps, steps)
        exact = u0 * np.exp(-2 * self.D * np.pi**2 * self.T)
        return rel_l2_error(M, u, exact)

    def test_first_order_in_time(self):
        # Fine mesh, so halving dt should halve the error.
        coarse, fine = self.error(32, 20), self.error(32, 40)
        assert np.log2(coarse / fine) == pytest.approx(1.0, abs=0.1)

    def test_second_order_in_space(self):
        # Tiny dt, so halving the element size should quarter the error.
        coarse, fine = self.error(4, 5000), self.error(8, 5000)
        assert np.log2(coarse / fine) == pytest.approx(2.0, abs=0.1)
