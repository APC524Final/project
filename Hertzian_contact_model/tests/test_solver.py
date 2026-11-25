import numpy as np
import pytest

from fem.assembly import assemble
from fem.boundary import BoundaryConditions
from fem.element import Quadrature
from fem.material import Material, PlaneState
from fem.mesh import Mesh
from fem.solver import DEFAULT_LOAD_SCALE, solve

MATERIAL = Material(E=1.0, nu=0.25, thickness=1.0, plane_state=PlaneState.STRESS)


def uniaxial_patch_setup(nx, ny):
    """Unit square under uniform x traction sigma=1 on the right edge.

    Fix node (0,0) in both DOFs and the remaining x=0 nodes in x only, so
    the exact solution u = (sigma/E * x, -nu*sigma/E * y) is admissible.
    Consistent nodal loads: sigma*t*h/2 at edge corners, sigma*t*h at
    edge-interior nodes.
    """
    mesh = Mesh.rect(1.0, 1.0, nx, ny)
    bc = BoundaryConditions.none(mesh.n_nodes)
    bc.fix_node(0, fx=True, fy=True)
    for node in mesh.nodes_on(0, 0.0)[1:]:
        bc.fix_node(node, fx=True, fy=False)
    h = 1.0 / ny
    edge = mesh.nodes_on(0, 1.0)
    corners = {edge[0], edge[-1]}
    for node in edge:
        bc.point_load(node, fx=(0.5 if node in corners else 1.0) * h)
    return mesh, bc


class TestPatchTest:
    @pytest.mark.parametrize("nx,ny", [(1, 1), (2, 2), (4, 3)])
    def test_uniaxial_extension_exact(self, nx, ny):
        mesh, bc = uniaxial_patch_setup(nx, ny)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        solution = solve(K, bc, load_scale=1.0)
        x, y = mesh.coords[:, 0], mesh.coords[:, 1]
        assert np.allclose(solution.ux, x, atol=1e-10)
        assert np.allclose(solution.uy, -0.25 * y, atol=1e-10)

    def test_equilibrium(self):
        mesh, bc = uniaxial_patch_setup(2, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        solution = solve(K, bc, load_scale=1.0)
        assert solution.total_reaction + bc.loads.sum() == pytest.approx(
            0.0, abs=1e-10
        )


class TestLoadScale:
    def test_default_matches_legacy_scaling(self):
        mesh, bc = uniaxial_patch_setup(2, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        default = solve(K, bc)
        unscaled = solve(K, bc, load_scale=1.0)
        assert DEFAULT_LOAD_SCALE == 500.0
        assert np.allclose(default.u, DEFAULT_LOAD_SCALE * unscaled.u)
        assert np.allclose(default.reactions, DEFAULT_LOAD_SCALE * unscaled.reactions)


class TestSolutionShape:
    def test_result_shapes(self):
        mesh, bc = uniaxial_patch_setup(2, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        solution = solve(K, bc, load_scale=1.0)
        assert solution.u.shape == (mesh.n_nodes, 2)
        assert solution.u_flat.shape == (2 * mesh.n_nodes,)
        assert solution.reactions.shape == solution.fixed_dofs.shape

    def test_fixed_dofs_have_zero_displacement(self):
        mesh, bc = uniaxial_patch_setup(2, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        solution = solve(K, bc, load_scale=1.0)
        assert np.all(solution.u_flat[solution.fixed_dofs] == 0.0)
