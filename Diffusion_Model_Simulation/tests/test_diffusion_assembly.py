"""Summing element matrices into the global sparse K and M."""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.element import element_matrices
from Diffusion_Model_Simulation.fem.mesh import create_rect_mesh


class TestAssembly:
    def test_shape(self):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 3, 2)
        K, M = assemble(coord, elemconn, D=1.0)
        assert K.shape == (len(coord), len(coord))
        assert M.shape == (len(coord), len(coord))

    def test_symmetric(self):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 3, 2)
        K, M = assemble(coord, elemconn, D=1.0)
        assert np.allclose(K.toarray(), K.toarray().T)
        assert np.allclose(M.toarray(), M.toarray().T)

    def test_single_element_matches_element_matrices(self):
        coord, elemconn = create_rect_mesh(1.0, 1.0, 1, 1)
        K, M = assemble(coord, elemconn, D=0.7)
        nodes = elemconn[0] - 1
        Ke, Me = element_matrices(coord[nodes], D=0.7)
        assert np.allclose(K.toarray()[np.ix_(nodes, nodes)], Ke)
        assert np.allclose(M.toarray()[np.ix_(nodes, nodes)], Me)

    def test_shared_node_sums_all_neighbouring_elements(self):
        # The center node of a 2x2 mesh belongs to all four elements.
        coord, elemconn = create_rect_mesh(1.0, 1.0, 2, 2)
        K, M = assemble(coord, elemconn, D=1.0)
        Ke, Me = element_matrices(coord[elemconn[0] - 1], D=1.0)
        assert K[4, 4] == pytest.approx(4 * Ke[0, 0])
        assert M[4, 4] == pytest.approx(4 * Me[0, 0])

    def test_constant_field_gives_no_flux(self):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 3, 2)
        K, _ = assemble(coord, elemconn, D=1.0)
        assert np.allclose(K @ np.ones(len(coord)), 0.0)

    def test_mass_matrix_sums_to_domain_area(self):
        coord, elemconn = create_rect_mesh(2.0, 1.5, 3, 2)
        _, M = assemble(coord, elemconn, D=1.0)
        assert M.sum() == pytest.approx(2.0 * 1.5)
