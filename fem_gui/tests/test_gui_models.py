"""Tests for the solver wrappers behind the GUI (no display needed)."""

import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.solver import backward_euler
from fem_gui.models import (AMPLITUDE, FIELDS, SIGMA0, run_diffusion,
                            run_hertzian, stop_pool)


# ----- diffusion ----------------------------------------------------------

def test_diffusion_shapes_and_times():
    r = run_diffusion(nx=8, T=0.5, steps=10)
    assert r.frames.shape == (11, 81)
    assert r.exact.shape == r.frames.shape
    assert r.errors.shape == (11,)
    np.testing.assert_allclose(r.times, np.linspace(0, 0.5, 11))


def test_diffusion_matches_backward_euler_directly():
    """The last frame is exactly what the solver returns on its own."""
    nx, D, T, steps = 12, 0.02, 0.3, 15
    r = run_diffusion(nx=nx, D=D, T=T, steps=steps)
    coord, elemconn = create_rect_mesh(1.0, 1.0, nx, nx)
    K, M = assemble(coord, elemconn, D)
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))
    r2 = (coord[:, 0] - 0.5) ** 2 + (coord[:, 1] - 0.5) ** 2
    u0 = AMPLITUDE * np.exp(-r2 / (2 * SIGMA0**2))
    u = backward_euler(K, M, u0, free, fixed, T / steps, steps)
    np.testing.assert_allclose(r.frames[-1], u, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(r.frames[0], u0)


def test_diffusion_walls_stay_zero():
    r = run_diffusion(nx=8, steps=5)
    walls = boundary_nodes(r.coord, 1.0, 1.0)
    assert np.all(r.frames[1:, walls] == 0.0)


@pytest.mark.parametrize("steps, max_frames, expected_steps", [
    (50, 6, [0, 10, 20, 30, 40, 50]),
    (7, 3, [0, 4, 7]),        # the last step is kept even off the stride
    (4, 100, [0, 1, 2, 3, 4]),
])
def test_diffusion_frame_thinning(steps, max_frames, expected_steps):
    r = run_diffusion(nx=4, T=1.0, steps=steps, max_frames=max_frames)
    np.testing.assert_allclose(r.times, np.array(expected_steps) / steps)


def test_diffusion_progress_reports_every_step():
    calls = []
    run_diffusion(nx=4, steps=6, progress=lambda n, total: calls.append((n, total)))
    assert calls == [(n, 6) for n in range(1, 7)]


def test_diffusion_error_shrinks_with_mesh():
    errors = [run_diffusion(nx=nx, steps=400).max_error for nx in (8, 16, 32)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.02


def test_diffusion_parallel_matches_serial():
    serial = run_diffusion(nx=10, steps=5)
    parallel = run_diffusion(nx=10, steps=5, workers=2)
    np.testing.assert_allclose(parallel.frames, serial.frames, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(parallel.exact, serial.exact, rtol=1e-12, atol=1e-14)


def test_diffusion_uses_a_given_executor():
    from concurrent.futures import ThreadPoolExecutor
    serial = run_diffusion(nx=10, steps=5)
    with ThreadPoolExecutor(2) as pool:
        result = run_diffusion(nx=10, steps=5, workers=2, executor=pool)
        assert not pool._shutdown         # the caller's pool is left open
    np.testing.assert_allclose(result.frames, serial.frames, rtol=1e-12, atol=1e-14)


def test_stop_pool_ends_running_workers():
    import time
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(2)
    future = pool.submit(time.sleep, 60)    # a task that would hold the pool
    deadline = time.monotonic() + 30
    while not (pool._processes and future.running()):
        assert time.monotonic() < deadline, "worker never started"
        time.sleep(0.05)
    processes = list(pool._processes.values())
    start = time.monotonic()
    stop_pool(pool)
    for process in processes:
        process.join(timeout=10)
        assert not process.is_alive()
    assert time.monotonic() - start < 10       # did not wait out the 60 s task


@pytest.mark.parametrize("bad", [
    dict(nx=1), dict(nx=2.5), dict(D=0.0), dict(T=-1.0), dict(steps=0),
    dict(workers=0), dict(max_frames=1),
])
def test_diffusion_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        run_diffusion(**{"nx": 4, "steps": 2, **bad})


# ----- Hertzian contact ---------------------------------------------------

@pytest.mark.parametrize("mesh", ["disk", "rect", "file"])
@pytest.mark.parametrize("plane_state", ["strain", "stress"])
def test_hertzian_reactions_balance_the_load(mesh, plane_state):
    r = run_hertzian(mesh=mesh, plane_state=plane_state, load_scale=500.0)
    assert r.solution.total_reaction == pytest.approx(500.0, rel=1e-10)


def test_hertzian_file_mesh_matches_command_line_pipeline():
    """Same numbers as hertzian-fem --strain --full on the legacy files."""
    from Hertzian_contact_model.fem import postprocess
    from Hertzian_contact_model.fem.assembly import assemble as assemble_el
    from Hertzian_contact_model.fem.boundary import BoundaryConditions
    from Hertzian_contact_model.fem.element import Quadrature
    from Hertzian_contact_model.fem.material import Material, PlaneState
    from Hertzian_contact_model.fem.mesh import Mesh
    from Hertzian_contact_model.fem.solver import solve
    from fem_gui.models import DEFAULT_DATA_DIR

    mesh = Mesh.from_files(DEFAULT_DATA_DIR)
    bc = BoundaryConditions.from_files(DEFAULT_DATA_DIR)
    material = Material.from_matprop_file(DEFAULT_DATA_DIR / "matprop.txt",
                                          PlaneState.STRAIN)
    solution = solve(assemble_el(mesh, material, Quadrature.FULL), bc)
    stresses = postprocess.element_stresses(mesh, material, solution.u_flat)

    r = run_hertzian(mesh="file", plane_state="strain", quadrature="full",
                     E=material.E, nu=material.nu, thickness=material.thickness)
    np.testing.assert_allclose(r.solution.u, solution.u, rtol=1e-12)
    np.testing.assert_allclose(r.stresses.von_mises, stresses.von_mises, rtol=1e-12)


def test_hertzian_is_linear_in_load_and_inverse_in_E():
    base = run_hertzian(mesh="rect")
    assert run_hertzian(mesh="rect", load_scale=2 * 500.0).max_displacement == \
        pytest.approx(2 * base.max_displacement, rel=1e-10)
    stiffer = run_hertzian(mesh="rect", E=5e9)
    assert stiffer.max_displacement == pytest.approx(base.max_displacement / 5, rel=1e-10)
    # With only force loads on one material, stresses do not depend on E.
    np.testing.assert_allclose(stiffer.stresses.von_mises, base.stresses.von_mises,
                               rtol=1e-9)


def test_hertzian_element_fields():
    r = run_hertzian(mesh="disk", nr=3, ntheta=6)
    for name in FIELDS:
        assert r.element_field(name).shape == (r.mesh.n_elements,)
    np.testing.assert_array_equal(r.element_field("von Mises"), r.stresses.von_mises)
    expected = r.displacement[r.mesh.elemconn].mean(axis=1)
    np.testing.assert_allclose(r.element_field("|u|"), expected)
    assert r.max_displacement == pytest.approx(np.hypot(r.solution.ux, r.solution.uy).max())
    with pytest.raises(ValueError):
        r.element_field("S33")


@pytest.mark.parametrize("bad", [
    dict(mesh="circle"), dict(plane_state="3d"), dict(quadrature="half"),
    dict(E=0.0), dict(nu=0.5), dict(nu=-1.0), dict(thickness=0.0),
    dict(mesh="rect", nx=0), dict(mesh="rect", a=-1.0), dict(mesh="disk", r=0.0),
    dict(mesh="disk", ntheta=1.5),
])
def test_hertzian_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        run_hertzian(**bad)


def test_hertzian_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_hertzian(mesh="file", data_dir=tmp_path)
