"""Solver runs behind the GUI, kept free of Tk code so they can be tested."""

import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from Diffusion_Model_Simulation.fem.assembly import assemble as assemble_diffusion
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.exact import exact_solutions
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.postprocess import rel_l2_error
from Diffusion_Model_Simulation.fem.solver import backward_euler
from Hertzian_contact_model.fem import postprocess
from Hertzian_contact_model.fem.assembly import assemble as assemble_elasticity
from Hertzian_contact_model.fem.boundary import BoundaryConditions
from Hertzian_contact_model.fem.element import Quadrature
from Hertzian_contact_model.fem.material import Material, PlaneState
from Hertzian_contact_model.fem.mesh import Mesh
from Hertzian_contact_model.fem.solver import DEFAULT_LOAD_SCALE, solve

#: Peak and width of the initial Gaussian, as in the diffusion command line tool.
AMPLITUDE = 10.0
SIGMA0 = 0.05

#: Folder with the legacy Hertzian contact mesh files.
DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parent.parent / "Hertzian_contact_model" / "contact_geometry"
)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class DiffusionResult:
    """Output of :func:`run_diffusion`.

    Attributes
    ----------
    coord : ndarray of shape (n_nodes, 2)
        Node coordinates.
    elemconn : ndarray of int, shape (n_elements, 4)
        Element connectivity, **1-based**.
    times : ndarray of shape (n_frames,)
        Times of the stored frames, from 0 to ``T``.
    frames : ndarray of shape (n_frames, n_nodes)
        FEM concentration at each stored time.
    exact : ndarray of shape (n_frames, n_nodes)
        Exact (Fourier series) concentration at each stored time.
    errors : ndarray of shape (n_frames,)
        Relative L2 error of each frame against ``exact``.
    """

    coord: np.ndarray
    elemconn: np.ndarray
    times: np.ndarray
    frames: np.ndarray
    exact: np.ndarray
    errors: np.ndarray

    @property
    def max_error(self):
        """Largest relative L2 error over all frames."""
        return float(np.max(self.errors))


def run_diffusion(nx=64, D=0.01, T=1.0, steps=100, workers=1, max_frames=201,
                  progress=None, executor=None):
    """Spread a Gaussian blob on the unit square and compare with the exact solution.

    Sets up the same problem as the ``diffusion-fem`` command: a Gaussian of
    peak :data:`AMPLITUDE` and width :data:`SIGMA0` at the center of the unit
    square, with ``u = 0`` on all four walls, time-stepped with backward Euler.

    Parameters
    ----------
    nx : int, optional
        Number of elements along each side of the square (at least 2).
    D : float, optional
        Diffusion coefficient (positive).
    T : float, optional
        Final time (positive).
    steps : int, optional
        Number of backward Euler steps, so the time step is ``T / steps``.
    workers : int, optional
        Number of processes for assembly and the exact solution. 1 runs
        serially.
    max_frames : int, optional
        Largest number of frames to keep, including ``t = 0``. If ``steps``
        is larger, only every few steps are kept. The last step is always
        kept.
    progress : callable, optional
        Called as ``progress(n, steps)`` after every time step, for example
        to update a progress bar.
    executor : concurrent.futures.Executor, optional
        Pool to run assembly and the exact solution on, using ``workers``
        to size the chunks. If not given and ``workers > 1``, a process pool
        is made for this call and shut down at the end. Passing one lets the
        caller stop the work early with :func:`stop_pool`, as the GUI does
        when its window is closed.

    Returns
    -------
    DiffusionResult
        The stored frames, the exact solution and the errors.

    Raises
    ------
    ValueError
        If any argument is out of range.

    Examples
    --------
    >>> result = run_diffusion(nx=16, steps=20)
    >>> result.frames.shape
    (21, 289)
    >>> print(round(result.max_error, 3))
    0.011
    """
    _check(int(nx) == nx and nx >= 2, "nx must be a whole number of at least 2")
    _check(D > 0, "D must be positive")
    _check(T > 0, "T must be positive")
    _check(int(steps) == steps and steps >= 1, "steps must be a whole number of at least 1")
    _check(int(workers) == workers and workers >= 1, "workers must be a whole number of at least 1")
    _check(max_frames >= 2, "max_frames must be at least 2")
    nx, steps, workers = int(nx), int(steps), int(workers)

    coord, elemconn = create_rect_mesh(1.0, 1.0, nx, nx)
    stride = max(1, math.ceil(steps / (max_frames - 1)))
    dt = T / steps

    if executor is not None:
        pool = nullcontext(executor)          # the caller owns it
    elif workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers)
    else:
        pool = nullcontext()
    with pool as executor:
        K, M = assemble_diffusion(coord, elemconn, D, workers, executor)
        free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))

        r2 = (coord[:, 0] - 0.5) ** 2 + (coord[:, 1] - 0.5) ** 2
        u0 = AMPLITUDE * np.exp(-r2 / (2 * SIGMA0**2))
        frames, times = [u0], [0.0]

        def record(n, t, u):
            if n % stride == 0 or n == steps:
                frames.append(u.copy())
                times.append(t)
            if progress is not None:
                progress(n, steps)

        backward_euler(K, M, u0, free, fixed, dt, steps, callback=record)
        exact = exact_solutions(coord, times, AMPLITUDE, SIGMA0, D, workers, executor)

    errors = [rel_l2_error(M, u, ue) for u, ue in zip(frames, exact)]
    return DiffusionResult(coord, elemconn, np.array(times), np.array(frames),
                           np.array(exact), np.array(errors))


def stop_pool(pool):
    """Cancel queued tasks and end the worker processes of a process pool now.

    ``pool.shutdown()`` on its own lets tasks that already started run to
    the end, and Python waits for them before exiting, so a closed window
    could keep using the CPU. This also terminates the worker processes.

    Parameters
    ----------
    pool : concurrent.futures.ProcessPoolExecutor
        The pool to stop. Work still running on it fails with
        ``BrokenProcessPool``.
    """
    if hasattr(pool, "terminate_workers"):    # Python 3.14+
        pool.terminate_workers()
        return
    processes = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.terminate()


@dataclass
class HertzianResult:
    """Output of :func:`run_hertzian`.

    Attributes
    ----------
    mesh : Mesh
        The mesh that was solved on.
    material : Material
        The material used.
    solution : Solution
        Nodal displacements and reaction forces.
    stresses : StressResults
        Strains and stresses at each element center.
    """

    mesh: Mesh
    material: Material
    solution: object
    stresses: object
    displacement: np.ndarray = field(init=False)

    def __post_init__(self):
        self.displacement = np.hypot(self.solution.ux, self.solution.uy)

    @property
    def max_displacement(self):
        """Largest nodal displacement magnitude."""
        return float(np.max(self.displacement))

    @property
    def max_von_mises(self):
        """Largest element von Mises stress."""
        return float(np.max(self.stresses.von_mises))

    def element_field(self, name):
        """One value per element, for coloring the mesh.

        Parameters
        ----------
        name : {"von Mises", "S11", "S22", "S12", "|u|"}
            Stress component at the element center, or the mean nodal
            displacement magnitude of the element.

        Returns
        -------
        ndarray of shape (n_elements,)

        Raises
        ------
        ValueError
            If ``name`` is not one of the choices.
        """
        if name == "|u|":
            return self.displacement[self.mesh.elemconn].mean(axis=1)
        attrs = {"von Mises": "von_mises", "S11": "S11", "S22": "S22", "S12": "S12"}
        _check(name in attrs, f"unknown field {name!r}, choose from {[*attrs, '|u|']}")
        return getattr(self.stresses, attrs[name])


#: Names accepted by :meth:`HertzianResult.element_field`.
FIELDS = ("von Mises", "S11", "S22", "S12", "|u|")


def run_hertzian(mesh="disk", plane_state="strain", quadrature="full", E=1e9,
                 nu=0.3, thickness=1.0, load_scale=DEFAULT_LOAD_SCALE, a=1.0,
                 b=1.0, nx=8, ny=4, r=1.0, nr=4, ntheta=8, data_dir=None):
    """Solve the 2D elastic contact problem.

    Builds the mesh and boundary conditions the same way as the
    ``hertzian-fem`` command. For ``"rect"`` and ``"disk"`` meshes, the
    edge ``x = 0`` is a roller in x, the edge ``y = 0`` a roller in y, and a
    unit point load pushes down at the top of the y axis.

    Parameters
    ----------
    mesh : {"disk", "rect", "file"}, optional
        Quarter disk of radius ``r``, rectangle ``[0, a] x [0, b]``, or the
        legacy text files in ``data_dir``.
    plane_state : {"strain", "stress"}, optional
        Plane strain or plane stress.
    quadrature : {"full", "reduced"}, optional
        2 x 2 or 1-point Gauss integration.
    E : float, optional
        Young's modulus (positive).
    nu : float, optional
        Poisson's ratio, between -1 and 0.5.
    thickness : float, optional
        Out-of-plane thickness (positive).
    load_scale : float, optional
        Factor applied to the loads.
    a, b : float, optional
        Rectangle width and height, for ``mesh="rect"``.
    nx, ny : int, optional
        Rectangle elements along x and y, for ``mesh="rect"``.
    r : float, optional
        Disk radius, for ``mesh="disk"``.
    nr, ntheta : int, optional
        Disk elements along the radius and around the quarter circle, for
        ``mesh="disk"``.
    data_dir : str or Path, optional
        Folder with ``coord.txt``, ``elemconn.txt``, ``bc_code.txt`` and
        ``loads.txt``, for ``mesh="file"``. Defaults to
        :data:`DEFAULT_DATA_DIR`.

    Returns
    -------
    HertzianResult
        The mesh, displacements, reactions and element stresses.

    Raises
    ------
    ValueError
        If an option is not one of the choices or a number is out of range.
    FileNotFoundError
        If ``mesh="file"`` and a mesh file is missing from ``data_dir``.

    Examples
    --------
    >>> result = run_hertzian(mesh="disk", nr=4, ntheta=8)
    >>> result.mesh.n_elements
    32
    >>> print(round(result.solution.total_reaction, 6))
    500.0
    """
    _check(mesh in ("disk", "rect", "file"), "mesh must be 'disk', 'rect' or 'file'")
    _check(plane_state in ("strain", "stress"), "plane_state must be 'strain' or 'stress'")
    _check(quadrature in ("full", "reduced"), "quadrature must be 'full' or 'reduced'")
    _check(E > 0, "E must be positive")
    _check(-1 < nu < 0.5, "nu must be between -1 and 0.5")
    _check(thickness > 0, "thickness must be positive")

    if mesh == "rect":
        _check(a > 0 and b > 0, "a and b must be positive")
        _check(int(nx) == nx and int(ny) == ny and nx >= 1 and ny >= 1,
               "nx and ny must be whole numbers of at least 1")
        m = Mesh.rect(a, b, int(nx), int(ny))
        bc = BoundaryConditions.roller_point_load(m, (0.0, b))
    elif mesh == "disk":
        _check(r > 0, "r must be positive")
        _check(int(nr) == nr and int(ntheta) == ntheta and nr >= 1 and ntheta >= 1,
               "nr and ntheta must be whole numbers of at least 1")
        m = Mesh.disk(r, int(nr), int(ntheta))
        bc = BoundaryConditions.roller_point_load(m, (0.0, r))
    else:
        data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        m = Mesh.from_files(data_dir)
        bc = BoundaryConditions.from_files(data_dir)

    material = Material(E=E, nu=nu, thickness=thickness,
                        plane_state=PlaneState[plane_state.upper()])
    K = assemble_elasticity(m, material, Quadrature[quadrature.upper()])
    solution = solve(K, bc, load_scale=load_scale)
    stresses = postprocess.element_stresses(m, material, solution.u_flat)
    return HertzianResult(m, material, solution, stresses)
