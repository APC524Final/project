import numpy as np
import pytest

from fem.element import Q4Element, Quadrature
from fem.material import Material, PlaneState

UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
D_UNIT = Material(E=1.0, nu=0.25, thickness=1.0).D


class TestShapeFunctions:
    @pytest.mark.parametrize("xi", [-0.7, 0.0, 0.4])
    @pytest.mark.parametrize("eta", [-0.9, 0.1, 0.8])
    def test_partition_of_unity(self, xi, eta):
        assert Q4Element.shape_functions(xi, eta).sum() == pytest.approx(1.0)

    def test_nodal_interpolation(self):
        for i in range(4):
            corner = [(-1, -1), (1, -1), (1, 1), (-1, 1)][i]
            N = Q4Element.shape_functions(*corner)
            assert N[i] == pytest.approx(1.0)
            assert N.sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("xi", [-0.5, 0.0, 0.3])
    @pytest.mark.parametrize("eta", [-0.6, 0.2])
    def test_derivatives_sum_to_zero(self, xi, eta):
        dNxi, dNeta = Q4Element.shape_derivs(xi, eta)
        assert dNxi.sum() == pytest.approx(0.0)
        assert dNeta.sum() == pytest.approx(0.0)


class TestGeometry:
    def test_unit_square_jacobian(self):
        element = Q4Element(UNIT_SQUARE)
        jac = element.jacobian(0.3, -0.6)
        assert np.allclose(jac, 0.5 * np.eye(2))

    def test_gradient_reproduces_linear_fields(self):
        element = Q4Element(np.array([[0.0, 0.0], [2.0, 0.1], [2.2, 1.4], [-0.3, 1.1]]))
        grad = element.gradient(0.3, -0.2)
        a = np.array([1.2, -0.7])
        f = element.coords @ a  # nodal values of the linear field a . x
        assert np.allclose(grad @ f, a)


class TestBMatrix:
    def test_rigid_translation_gives_zero_strain(self):
        element = Q4Element(UNIT_SQUARE)
        B = element.B(0.3, -0.4)
        u_x = np.array([1.0, 0, 1, 0, 1, 0, 1, 0])
        u_y = np.array([0.0, 1, 0, 1, 0, 1, 0, 1])
        assert np.allclose(B @ u_x, 0.0)
        assert np.allclose(B @ u_y, 0.0)

    def test_uniform_extension(self):
        element = Q4Element(UNIT_SQUARE)
        B = element.B(0.0, 0.0)
        u = np.array([0.0, 0, 1, 0, 1, 0, 0, 0])  # u = x at the nodes
        assert np.allclose(B @ u, [1.0, 0.0, 0.0])


class TestStiffness:
    def test_symmetric(self):
        element = Q4Element(UNIT_SQUARE)
        k = element.stiffness(D_UNIT, 1.0, Quadrature.FULL)
        assert np.allclose(k, k.T)

    def test_full_integration_rank(self):
        element = Q4Element(UNIT_SQUARE)
        k = element.stiffness(D_UNIT, 1.0, Quadrature.FULL)
        eigenvalues = np.linalg.eigvalsh(k)
        assert np.sum(eigenvalues > 1e-10) == 5  # 8 DOFs - 3 rigid-body modes
        assert np.all(eigenvalues[3:] > 1e-10)
        assert np.all(eigenvalues[:3] < 1e-10)

    def test_rigid_translation_zero_energy(self):
        element = Q4Element(UNIT_SQUARE)
        k = element.stiffness(D_UNIT, 1.0, Quadrature.FULL)
        assert np.allclose(k @ np.array([1.0, 0, 1, 0, 1, 0, 1, 0]), 0.0)
        assert np.allclose(k @ np.array([0.0, 1, 0, 1, 0, 1, 0, 1]), 0.0)

    def test_reduced_integration_has_hourglass_modes(self):
        element = Q4Element(UNIT_SQUARE)
        k = element.stiffness(D_UNIT, 1.0, Quadrature.REDUCED)
        assert np.linalg.matrix_rank(k) == 3

    def test_thickness_scales_linearly(self):
        element = Q4Element(UNIT_SQUARE)
        k1 = element.stiffness(D_UNIT, 1.0, Quadrature.FULL)
        k2 = element.stiffness(D_UNIT, 2.5, Quadrature.FULL)
        assert np.allclose(k2, 2.5 * k1)


class TestConstitutiveMatrix:
    def test_plane_stress(self):
        E, nu = 210.0, 0.3
        D = Material(E, nu, plane_state=PlaneState.STRESS).D
        expected = (E / (1 - nu**2)) * np.array(
            [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]
        )
        assert np.allclose(D, expected)

    def test_plane_strain(self):
        E, nu = 210.0, 0.3
        D = Material(E, nu, plane_state=PlaneState.STRAIN).D
        expected = (E / ((1 + nu) * (1 - 2 * nu))) * np.array(
            [[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]]
        )
        assert np.allclose(D, expected)

    def test_shear_modulus_consistency(self):
        E, nu = 100.0, 0.25
        D = Material(E, nu, plane_state=PlaneState.STRAIN).D
        assert D[2, 2] == pytest.approx(E / (2 * (1 + nu)))

    def test_from_matprop_file(self, tmp_path):
        path = tmp_path / "matprop.txt"
        path.write_text("% Thickness, Poisson's ratio, Young's modulus\n1.0, 0.3, 1.e9\n")
        m = Material.from_matprop_file(path, PlaneState.STRAIN)
        assert m.thickness == 1.0
        assert m.nu == 0.3
        assert m.E == 1e9
        m = Material.from_matprop_file(path, PlaneState.STRESS)
        assert m.thickness == 0.001
