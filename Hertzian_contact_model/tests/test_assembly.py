import numpy as np

from fem.assembly import assemble
from fem.element import Q4Element, Quadrature
from fem.material import Material
from fem.mesh import Mesh

MATERIAL = Material(E=1.0, nu=0.25, thickness=1.0)


def interleaved(n_nodes, fill_x, fill_y):
    u = np.zeros(2 * n_nodes)
    u[0::2] = fill_x
    u[1::2] = fill_y
    return u


class TestAssembly:
    def test_shape(self):
        mesh = Mesh.rect(1.0, 1.0, 3, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        assert K.shape == (2 * mesh.n_nodes, 2 * mesh.n_nodes)

    def test_symmetric(self):
        mesh = Mesh.rect(1.0, 1.0, 3, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        assert np.allclose(K, K.T)

    def test_rigid_translation_zero_energy(self):
        mesh = Mesh.rect(1.0, 1.0, 3, 2)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        n = mesh.n_nodes
        assert np.allclose(K @ interleaved(n, 1.0, 0.0), 0.0)
        assert np.allclose(K @ interleaved(n, 0.0, 1.0), 0.0)

    def test_single_element_matches_element_stiffness(self):
        mesh = Mesh.rect(1.0, 1.0, 1, 1)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        nodes = mesh.elemconn[0]
        k_e = Q4Element(mesh.coords[nodes]).stiffness(
            MATERIAL.D, 1.0, Quadrature.FULL
        )
        dofs = Q4Element.dof_map(nodes)
        assert np.allclose(K[np.ix_(dofs, dofs)], k_e)
        mask = np.ones(K.shape[0], dtype=bool)
        mask[dofs] = False
        assert np.all(K[np.ix_(mask, mask)] == 0.0)

    def test_quadrature_changes_stiffness(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        K_full = assemble(mesh, MATERIAL, Quadrature.FULL)
        K_red = assemble(mesh, MATERIAL, Quadrature.REDUCED)
        assert not np.allclose(K_full, K_red)

    def test_disk_mesh_assembles(self):
        mesh = Mesh.disk(1.0, 3, 6)
        K = assemble(mesh, MATERIAL, Quadrature.FULL)
        assert np.allclose(K, K.T)
        n = mesh.n_nodes
        assert np.allclose(K @ interleaved(n, 1.0, 0.0), 0.0)
