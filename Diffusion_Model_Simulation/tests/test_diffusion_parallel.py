"""Process-pool paths give the same results as the serial ones."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.exact import exact_solution, exact_solutions
from Diffusion_Model_Simulation.fem.mesh import create_rect_mesh
from Diffusion_Model_Simulation.fem.parallel import parallel_map


@pytest.fixture(scope="module")
def executor():
    with ProcessPoolExecutor(max_workers=2) as ex:
        yield ex


class TestParallelMap:
    def test_serial_without_executor(self):
        assert parallel_map(abs, [-3, 1, -2], workers=4) == [3, 1, 2]

    def test_keeps_order(self, executor):
        tasks = list(range(-50, 50))
        assert parallel_map(abs, tasks, 2, executor) == [abs(t) for t in tasks]


class TestParallelAssembly:
    def test_matches_serial(self, executor):
        coord, elemconn = create_rect_mesh(2.0, 1.0, 9, 7)
        K1, M1 = assemble(coord, elemconn, D=0.3)
        K2, M2 = assemble(coord, elemconn, D=0.3, workers=2, executor=executor)
        assert np.allclose(K1.toarray(), K2.toarray(), atol=1e-14)
        assert np.allclose(M1.toarray(), M2.toarray(), atol=1e-14)


class TestParallelExact:
    def test_matches_serial(self, executor):
        coord, _ = create_rect_mesh(1.0, 1.0, 6, 6)
        times = [0.0, 0.1, 0.5]
        got = exact_solutions(coord, times, 10.0, 0.05, 0.01, 2, executor)
        for t, u in zip(times, got):
            assert np.allclose(u, exact_solution(coord, t, 10.0, 0.05, 0.01))
