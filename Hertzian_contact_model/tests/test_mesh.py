import numpy as np
import pytest

from fem.mesh import Mesh


class TestRectMesh:
    def test_counts(self):
        mesh = Mesh.rect(2.0, 1.0, 4, 3)
        assert mesh.n_nodes == (4 + 1) * (3 + 1)
        assert mesh.n_elements == 4 * 3

    def test_connectivity_is_zero_based_and_valid(self):
        mesh = Mesh.rect(2.0, 1.0, 4, 3)
        assert mesh.elemconn.min() >= 0
        assert mesh.elemconn.max() < mesh.n_nodes

    def test_coordinates_in_bounds(self):
        mesh = Mesh.rect(2.0, 1.0, 4, 3)
        assert mesh.coords[:, 0].min() == 0.0
        assert mesh.coords[:, 0].max() == 2.0
        assert mesh.coords[:, 1].min() == 0.0
        assert mesh.coords[:, 1].max() == 1.0

    def test_first_element_connectivity(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        # nodes: 0:(0,0) 1:(.5,0) 2:(1,0) 3:(0,.5) 4:(.5,.5) 5:(1,.5) ...
        assert np.array_equal(mesh.elemconn[0], [0, 1, 4, 3])


class TestDiskMesh:
    def test_counts(self):
        nr, ntheta = 4, 8
        mesh = Mesh.disk(1.0, nr, ntheta)
        assert mesh.n_nodes == 1 + nr * (ntheta + 1)
        assert mesh.n_elements == nr * ntheta

    def test_center_elements_are_collapsed_quads(self):
        mesh = Mesh.disk(1.0, 2, 4)
        for e in range(4):
            assert mesh.elemconn[e][0] == 0
            assert mesh.elemconn[e][1] == 0

    def test_all_nodes_within_radius(self):
        mesh = Mesh.disk(1.0, 4, 8)
        assert np.all(np.linalg.norm(mesh.coords, axis=1) <= 1.0 + 1e-12)


class TestFromFiles:
    def test_loads_legacy_files(self, tmp_path):
        coord = "0 0\n1 0\n1 1\n0 1\n"
        elemconn = "1 2 3 4\n"
        (tmp_path / "coord.txt").write_text(coord)
        (tmp_path / "elemconn.txt").write_text(elemconn)
        mesh = Mesh.from_files(tmp_path)
        assert mesh.n_nodes == 4
        assert mesh.n_elements == 1
        assert np.array_equal(mesh.elemconn, [[0, 1, 2, 3]])

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(OSError):
            Mesh.from_files(tmp_path)


class TestEdgeQueries:
    def test_nodes_on_axes(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        assert np.array_equal(mesh.nodes_on(0, 0.0), [0, 3, 6])
        assert np.array_equal(mesh.nodes_on(1, 0.0), [0, 1, 2])

    def test_elements_on_vertical_edge(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        assert np.array_equal(mesh.elements_on(0, 0.0), [0, 2])

    def test_elements_on_horizontal_edge(self):
        mesh = Mesh.rect(1.0, 1.0, 2, 2)
        assert np.array_equal(mesh.elements_on(1, 0.0), [0, 1])
