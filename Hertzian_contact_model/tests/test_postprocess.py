import numpy as np
import pytest

from fem.assembly import assemble
from fem.boundary import BoundaryConditions
from fem.element import Quadrature
from fem.material import Material, PlaneState
from fem.mesh import Mesh
from fem.postprocess import (
    element_strains,
    element_stresses,
    principal_stresses,
    von_mises_stress,
)
from fem.solver import solve

MATERIAL = Material(E=1.0, nu=0.25, thickness=1.0, plane_state=PlaneState.STRESS)


class TestInvariants:
    @pytest.mark.parametrize(
        "S11,S22,S12,smax,smin,vm",
        [
            (1.0, 0.0, 0.0, 1.0, 0.0, 1.0),
            (1.0, 1.0, 0.0, 1.0, 1.0, 1.0),
            (0.0, 0.0, 1.0, 1.0, -1.0, np.sqrt(3.0)),
            (1.0, 1.0, 1.0, 2.0, 0.0, 2.0),
            (2.0, -1.0, 0.0, 2.0, -1.0, np.sqrt(7.0)),
        ],
    )
    def test_hand_calculations(self, S11, S22, S12, smax, smin, vm):
        s_max, s_min = principal_stresses(S11, S22, S12)
        assert s_max == pytest.approx(smax)
        assert s_min == pytest.approx(smin)
        assert von_mises_stress(S11, S22, S12) == pytest.approx(vm)

    def test_principal_invariants(self):
        S11, S22, S12 = 3.0, -1.5, 0.7
        s_max, s_min = principal_stresses(S11, S22, S12)
        assert s_max + s_min == pytest.approx(S11 + S22)
        assert s_max * s_min == pytest.approx(S11 * S22 - S12**2)


class TestElementStressRecovery:
    def test_uniaxial_extension(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        u_flat = np.zeros(2 * mesh.n_nodes)
        u_flat[0::2] = mesh.coords[:, 0]  # u = x
        u_flat[1::2] = -0.25 * mesh.coords[:, 1]  # v = -nu*y
        strains = element_strains(mesh, u_flat)
        assert np.allclose(strains[:, 0], 1.0)
        assert np.allclose(strains[:, 1], -0.25)
        assert np.allclose(strains[:, 2], 0.0)

    def test_stress_consistency_with_solve(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        bc = BoundaryConditions.none(mesh.n_nodes)
        bc.fix_node(0)
        for node in mesh.nodes_on(0, 0.0)[1:]:
            bc.fix_node(node, fx=True, fy=False)
        edge = mesh.nodes_on(0, 1.0)
        for node in edge:
            bc.point_load(node, fx=0.25 if node in (edge[0], edge[-1]) else 0.5)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        solution = solve(K, bc, load_scale=1.0)
        stresses = element_stresses(mesh, MATERIAL, solution.u_flat)
        assert np.allclose(stresses.S11, 1.0, atol=1e-10)
        assert np.allclose(stresses.S22, 0.0, atol=1e-10)
        assert np.allclose(stresses.S12, 0.0, atol=1e-10)
        assert np.allclose(stresses.von_mises, 1.0, atol=1e-10)

    def test_shapes(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        u_flat = np.zeros(2 * mesh.n_nodes)
        stresses = element_stresses(mesh, MATERIAL, u_flat)
        for name in ("eps_xx", "eps_yy", "gamma_xy", "S11", "S22", "S12",
                     "s_max", "s_min", "von_mises"):
            assert getattr(stresses, name).shape == (mesh.n_elements,)
        assert np.all(getattr(stresses, "s_max") >= getattr(stresses, "s_min"))
