"""Compare our diffusion solver with the saved FEniCS results.

FEniCS itself is not needed: these tests read the output of
`Diffusion_Model_FEniCS.py` stored in `results_from_FEniCS`. If the settings in
that script change, rerun it, commit the new results and update the constants
below.

Our solver runs on the same 100 x 100 grid with the same time step and the same
time-stepping method. The only difference left is the element type (our
quadrilaterals against FEniCS triangles), so the results should be very close
but not identical. The limits are a little above the differences measured when
the tests were written, and low enough to catch a 1% error in D.
"""

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import h5py
import numpy as np
import pytest

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.solver import backward_euler

RESULTS = Path(__file__).resolve().parents[1] / "results_from_FEniCS"

# Settings used in Diffusion_Model_FEniCS.py
N, STEPS, T = 100, 100, 1.0
A, SIGMA0, D = 10.0, 0.05, 0.01


@pytest.fixture(scope="module")
def fenics():
    """Saved FEniCS solution, with nodes sorted into our row-by-row order."""
    with h5py.File(RESULTS / "diffusion.h5", "r") as f:
        coord = f["Mesh/0/mesh/geometry"][:]
        saved = f["VisualisationVector"]
        u = np.array([saved[str(i)][:, 0] for i in range(len(saved))])

    grid = np.rint(coord * N).astype(int)
    order = np.lexsort((grid[:, 0], grid[:, 1]))  # by y, then by x
    return SimpleNamespace(coord=coord[order], u=u[:, order])


@pytest.fixture(scope="module")
def ours():
    """Our solution of the same problem, including the initial state."""
    coord, elemconn = create_rect_mesh(1.0, 1.0, N, N)
    K, M = assemble(coord, elemconn, D)
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))

    r2 = np.sum((coord - 0.5) ** 2, axis=1)
    u0 = A * np.exp(-r2 / (2 * SIGMA0**2))
    frames = [u0]
    backward_euler(
        K, M, u0, free, fixed, T / STEPS, STEPS,
        callback=lambda n, t, u: frames.append(u),
    )
    return SimpleNamespace(coord=coord, M=M, u=np.array(frames))


class TestSameProblem:
    """The comparison only means something if both solve the same problem."""

    def test_same_nodes(self, fenics, ours):
        assert fenics.coord.shape == ours.coord.shape
        assert np.allclose(fenics.coord, ours.coord, atol=1e-12)

    def test_same_times(self, fenics, ours):
        xdmf = ElementTree.parse(RESULTS / "diffusion.xdmf")
        times = [float(node.get("Value")) for node in xdmf.iter("Time")]
        assert np.allclose(times, np.linspace(0.0, T, STEPS + 1))
        assert len(fenics.u) == len(ours.u) == STEPS + 1

    def test_same_initial_condition(self, fenics, ours):
        assert np.allclose(fenics.u[0], ours.u[0], atol=1e-10)


class TestAgreesWithFenics:
    """Each check covers every time step, not just the last one."""

    def test_concentration_field(self, fenics, ours):
        def l2_norm(u):
            return np.sqrt(np.sum(u * (ours.M @ u.T).T, axis=1))

        difference = l2_norm(ours.u - fenics.u) / l2_norm(fenics.u)
        assert difference.max() < 0.003  # measured: 0.0018

    def test_peak_concentration(self, fenics, ours):
        assert np.allclose(
            ours.u.max(axis=1), fenics.u.max(axis=1), rtol=0.0025, atol=0.0
        )  # measured: 0.0016

    def test_total_mass(self, fenics, ours):
        # About 0.4% leaks out through the walls by the end, so this limit also
        # checks that both solvers lose material at the same rate.
        weights = ours.M @ np.ones(len(ours.coord))
        assert np.allclose(ours.u @ weights, fenics.u @ weights, rtol=1e-4, atol=0.0)
