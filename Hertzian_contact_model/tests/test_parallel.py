import numpy as np
import pytest
from concurrent.futures import ProcessPoolExecutor
from statistics import median
from time import perf_counter

from fem.assembly import assemble
from fem.boundary import BoundaryConditions
from fem.element import Quadrature
from fem.material import Material, PlaneState
from fem.mesh import Mesh
from fem.solver import DEFAULT_LOAD_SCALE, solve
from fem.postprocess import element_stresses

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

@pytest.mark.parametrize("quadrature", [Quadrature.FULL, Quadrature.REDUCED])
@pytest.mark.parametrize("geometry", ["rect", "disk"])
def test_parallel_matrix_matches_serial(geometry, quadrature):
    mesh = (
        Mesh.rect(1.0, 1.0, 4, 3)
        if geometry == "rect"
        else Mesh.disk(1.0, 3, 5)
    )
    serial = assemble(mesh, MATERIAL, quadrature)
    parallel = assemble(mesh, MATERIAL, quadrature, workers=2)

    np.testing.assert_allclose(parallel, serial, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("plane_state", [PlaneState.STRESS, PlaneState.STRAIN])
def test_parallel_solution_matches_serial(plane_state):
    mesh, bc = uniaxial_patch_setup(4, 3)
    material = Material(E=1.0, nu=0.25, thickness=1.0, plane_state=plane_state)

    def run(workers):
        K = assemble(mesh, material, Quadrature.FULL, workers=workers)
        solution = solve(K, bc, load_scale=1.0)
        stresses = element_stresses(mesh, material, solution.u_flat)
        return solution, stresses

    serial, s_serial = run(1)
    parallel, s_parallel = run(2)

    np.testing.assert_array_equal(parallel.fixed_dofs, serial.fixed_dofs)
    np.testing.assert_allclose(parallel.u, serial.u, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        parallel.reactions, serial.reactions, rtol=1e-11, atol=1e-12
    )
    for field in vars(s_serial):
        np.testing.assert_allclose(
            getattr(s_parallel, field), getattr(s_serial, field),
            rtol=1e-11, atol=1e-12, err_msg=field,
        )

@pytest.mark.performance
def test_parallel_assemble_and_solve_at_least_25_percent_faster():
    workers = 4
    mesh, bc = uniaxial_patch_setup(40, 24)

    def timed_run(nworkers, pool=None):
        start = perf_counter()
        K = assemble(
            mesh, MATERIAL, Quadrature.FULL, workers=nworkers, pool=pool
        )
        solve(K, bc, load_scale=1.0)
        return perf_counter() - start

    serial_times = []
    parallel_times = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Exclude first-use library initialization and worker startup.
        timed_run(1)
        timed_run(workers, pool)

        # Alternate order to reduce bias from drift in CPU frequency/load.
        for i in range(6):
            if i % 2 == 0:
                serial_times.append(timed_run(1))
                parallel_times.append(timed_run(workers, pool))
            else:
                parallel_times.append(timed_run(workers, pool))
                serial_times.append(timed_run(1))

    ts, tp = median(serial_times), median(parallel_times)
    report = (
        f"serial={ts:.4f}s, parallel={tp:.4f}s, "
        f"runtime reduction={1 - tp / ts:.1%}, workers={workers}"
    )
    print(report)
    assert tp <= 0.75 * ts, report