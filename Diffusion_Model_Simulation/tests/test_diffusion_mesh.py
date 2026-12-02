"""Mesh generation, wall-node detection, and the free/fixed node split."""

import numpy as np

from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh


class TestRectMesh:
    def test_counts(self):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 4, 3)
        assert coord.shape == ((4 + 1) * (3 + 1), 2)
        assert elemconn.shape == (4 * 3, 4)

    def test_coordinates_span_the_domain(self):
        coord, _ = create_rect_mesh(2.0, 1.0, 4, 3)
        assert np.allclose(coord.min(axis=0), [0.0, 0.0])
        assert np.allclose(coord.max(axis=0), [2.0, 1.0])

    def test_connectivity_is_one_based_and_uses_every_node(self):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 4, 3)
        assert np.array_equal(np.unique(elemconn), np.arange(1, len(coord) + 1))

    def test_first_element_connectivity(self):
        _, elemconn = create_rect_mesh(1.0, 1.0, 2, 2)
        # nodes: 1:(0,0) 2:(.5,0) 3:(1,0) 4:(0,.5) 5:(.5,.5) 6:(1,.5) ...
        assert np.array_equal(elemconn[0], [1, 2, 5, 4])

    def test_elements_are_counter_clockwise(self):
        # Clockwise elements would give a negative Jacobian determinant.
        coord, elemconn = create_rect_mesh(2.0, 1.0, 4, 3)
        for conn in elemconn:
            p = coord[conn - 1]
            (ax, ay), (bx, by) = p[1] - p[0], p[3] - p[0]
            assert ax * by - ay * bx > 0.0


class TestBoundaryNodes:
    def test_three_by_three_grid_has_one_interior_node(self):
        coord, _ = create_rect_mesh(1.0, 1.0, 2, 2)
        assert np.array_equal(
            boundary_nodes(coord, 1.0, 1.0), [0, 1, 2, 3, 5, 6, 7, 8]
        )

    def test_count_on_non_square_domain(self):
        nx, ny = 4, 3
        coord, _ = create_rect_mesh(2.0, 1.0, nx, ny)
        assert len(boundary_nodes(coord, 2.0, 1.0)) == 2 * (nx + ny)


class TestSplitDofs:
    def test_free_and_fixed_cover_every_node_once(self):
        free, fixed = split_dofs(6, [0, 2, 5])
        assert np.array_equal(free, [1, 3, 4])
        assert np.array_equal(fixed, [0, 2, 5])

    def test_no_fixed_nodes(self):
        free, fixed = split_dofs(4, np.array([], dtype=int))
        assert np.array_equal(free, [0, 1, 2, 3])
        assert fixed.size == 0
