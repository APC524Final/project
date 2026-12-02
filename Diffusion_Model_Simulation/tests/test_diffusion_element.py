"""One element in isolation: shape functions and the 4x4 K and M matrices."""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.element import (
    element_matrices,
    shape_derivs,
    shape_funcs,
)

UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
SKEWED_QUAD = np.array([[0.0, 0.0], [2.0, 0.1], [2.2, 1.4], [-0.3, 1.1]])


def polygon_area(coords):
    """Shoelace formula, independent of the FEM code."""
    x, y = coords[:, 0], coords[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


class TestShapeFunctions:
    @pytest.mark.parametrize("xi", [-0.7, 0.0, 0.4])
    @pytest.mark.parametrize("eta", [-0.9, 0.1, 0.8])
    def test_partition_of_unity(self, xi, eta):
        assert shape_funcs(xi, eta).sum() == pytest.approx(1.0)

    def test_each_function_is_one_at_its_own_node_only(self):
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        values = np.array([shape_funcs(*corner) for corner in corners])
        assert np.allclose(values, np.eye(4))

    def test_derivatives_match_finite_differences(self):
        xi, eta, h = 0.3, -0.6, 1e-6
        d_xi = (shape_funcs(xi + h, eta) - shape_funcs(xi - h, eta)) / (2 * h)
        d_eta = (shape_funcs(xi, eta + h) - shape_funcs(xi, eta - h)) / (2 * h)
        assert np.allclose(shape_derivs(xi, eta), [d_xi, d_eta], atol=1e-8)


class TestDiffusionMatrix:
    def test_unit_square_matches_hand_calculation(self):
        Ke, _ = element_matrices(UNIT_SQUARE, D=1.0)
        expected = np.array(
            [[4, -1, -2, -1], [-1, 4, -1, -2], [-2, -1, 4, -1], [-1, -2, -1, 4]]
        ) / 6
        assert np.allclose(Ke, expected)

    def test_symmetric(self):
        Ke, _ = element_matrices(SKEWED_QUAD, D=1.0)
        assert np.allclose(Ke, Ke.T)

    def test_constant_field_gives_no_flux(self):
        Ke, _ = element_matrices(SKEWED_QUAD, D=1.0)
        assert np.allclose(Ke @ np.ones(4), 0.0)

    def test_constant_is_the_only_zero_mode(self):
        Ke, _ = element_matrices(SKEWED_QUAD, D=1.0)
        eigenvalues = np.linalg.eigvalsh(Ke)
        assert eigenvalues[0] == pytest.approx(0.0, abs=1e-12)
        assert np.all(eigenvalues[1:] > 1e-10)

    def test_scales_linearly_with_D(self):
        K1, M1 = element_matrices(SKEWED_QUAD, D=1.0)
        K2, M2 = element_matrices(SKEWED_QUAD, D=2.5)
        assert np.allclose(K2, 2.5 * K1)
        assert np.allclose(M2, M1)


class TestMassMatrix:
    def test_unit_square_matches_hand_calculation(self):
        _, Me = element_matrices(UNIT_SQUARE, D=1.0)
        expected = np.array(
            [[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]
        ) / 36
        assert np.allclose(Me, expected)

    def test_symmetric_positive_definite(self):
        _, Me = element_matrices(SKEWED_QUAD, D=1.0)
        assert np.allclose(Me, Me.T)
        assert np.all(np.linalg.eigvalsh(Me) > 0.0)

    @pytest.mark.parametrize("coords", [UNIT_SQUARE, SKEWED_QUAD])
    def test_entries_sum_to_element_area(self, coords):
        _, Me = element_matrices(coords, D=1.0)
        assert Me.sum() == pytest.approx(polygon_area(coords))
