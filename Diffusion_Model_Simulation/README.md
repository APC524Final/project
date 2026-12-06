# 2D Diffusion of a Gaussian Blob (FEniCS)

`Diffusion_Model_0.py` solves the 2D diffusion equation on the unit square using the finite element method (FEniCS). The concentration starts as a narrow Gaussian at the center and diffuses outward. The problem has an analytical solution. Our group's FEM solver will be benchmarked against both the numerical result and the analytical result.

## Problem

$$
\frac{\partial u}{\partial t} = D \nabla^2 u
$$

Exact solution (a Gaussian that widens and flattens over time):

$$
u(x, y, t) = \frac{\sigma_0^2}{s^2} \exp\left(-\frac{(x-0.5)^2 + (y-0.5)^2}{2 s^2}\right), \qquad s^2 = \sigma_0^2 + 2 D t
$$

## Initial Conditions and Boundary Conditions

| Item | Value |
|---|---|
| Domain | Unit square [0, 1] x [0, 1] |
| Mesh | 64 x 64 `UnitSquareMesh`, P1 (linear) elements |
| Diffusion coefficient D | 0.01 |
| Source | None |
| Initial condition | Gaussian at (0.5, 0.5), peak 1, width sigma0 = 0.05 |
| Boundary condition | Dirichlet, u = exact solution on all edges (changes with time) |
| Time | T = 2.0, 100 steps (dt = 0.02) |
| Time propagator | Backward Euler (implicit) |

## Results

The animation shows the concentration spreading out from the center from t = 0 to t = 2.

![Diffusion of a Gaussian blob](results_from_FEniCS/diffusion.gif)

## Parallel Computing in Our FEM Solver (`fem/`)

### Idea

Our solver works with independent pieces wherever it can, so those pieces can run at the same time on different CPU cores:

- **Element matrices.** Each element's diffusion matrix `Ke` and mass matrix `Me` depend only on that element's four node coordinates. All elements can therefore be computed in parallel. Only the final step, adding them into the global sparse `K` and `M`, is done serially.
- **Exact solution at each time step.** To measure the error, the analytical solution is evaluated at every time step. Each time step is independent of the others, so these evaluations also run in parallel.
- **Time stepping stays serial.** Backward Euler needs `u` at step n to compute step n+1, so this loop cannot be split across processes.

We use Python's `concurrent.futures.ProcessPoolExecutor`. It uses separate processes instead of threads, so the work is not limited by Python's GIL. The design follows the parallel version of our Hertzian contact solver.

### Implementation

- `fem/parallel.py` contains `parallel_map(worker, tasks, workers, executor)`. It applies `worker` to every task and returns the results in input order. Tasks are sent in chunks (`chunksize = len(tasks) // (4 * workers)`) to reduce communication overhead. If `workers == 1` or no executor is given, it falls back to a plain serial `map`.
- The worker functions `_element_task` (in `assembly.py`) and `_exact_task` (in `exact.py`) are defined at module level. Worker processes can only receive functions defined this way, because the functions must be picklable.
- `assemble(...)` and `exact_solutions(...)` accept optional `workers` and `executor` arguments. Their default is serial, so existing code and tests do not change.
- `cli.py` creates a single process pool and uses it for both stages. `__main__.py` has an `if __name__ == "__main__"` guard. Without it, worker processes started with "spawn" (the default on macOS and Windows) would run the solver again.

Usage:

```bash
python -m Diffusion_Model_Simulation.fem --workers 4   # 4 processes
python -m Diffusion_Model_Simulation.fem --workers 1   # serial
```

If `--workers` is not given, all CPU cores are used.

### Serial vs. Parallel Results

`benchmark_parallel.py` times the two parallel stages (assembly and 100 exact-solution evaluations) for each mesh size and number of workers. It reports the fastest of 3 runs and checks that the parallel results match the serial ones.

```bash
python -m Diffusion_Model_Simulation.benchmark_parallel
```

Results on an 18-core machine:

| Mesh (nx × nx) | Elements | Workers | Assembly [s] | Exact solution [s] | Total [s] | Speedup |
|---|---|---|---|---|---|---|
| 64 × 64 | 4,096 | serial | 0.148 | 0.081 | 0.229 | 1.00 |
| | | 2 | 0.083 | 0.050 | 0.133 | 1.73 |
| | | 4 | 0.048 | 0.028 | 0.077 | 3.00 |
| | | 18 | 0.022 | 0.019 | 0.041 | 5.64 |
| 128 × 128 | 16,384 | serial | 0.558 | 0.447 | 1.005 | 1.00 |
| | | 2 | 0.333 | 0.265 | 0.598 | 1.68 |
| | | 4 | 0.197 | 0.161 | 0.359 | 2.80 |
| | | 18 | 0.081 | 0.083 | 0.164 | 6.13 |
| 256 × 256 | 65,536 | serial | 2.256 | 1.359 | 3.615 | 1.00 |
| | | 2 | 1.371 | 0.765 | 2.137 | 1.69 |
| | | 4 | 0.778 | 0.427 | 1.205 | 3.00 |
| | | 18 | 0.333 | 0.160 | 0.494 | 7.32 |

In every case, the parallel results are identical to the serial ones.

Observations:

- **More workers give a larger speedup**, but the speedup is less than the number of workers: about 3× with 4 workers and 6–7× with 18 workers. The work done for one element is very small, so the cost of sending tasks to and from the worker processes is a large share of the total time.
- **Larger meshes benefit more.** With 18 workers the speedup grows from 5.6× (64 × 64) to 7.3× (256 × 256), because there is more work per unit of communication.
- **Pool start-up is not included** in these timings. Starting the worker processes adds a fixed cost of a fraction of a second, so on very small meshes the serial run (`--workers 1`) can be faster overall.

## Parallel Computing in FEniCS (`Diffusion_Model_FEniCS_parallel.py`)

### Idea

`Diffusion_Model_FEniCS_parallel.py` solves the same problem as `Diffusion_Model_FEniCS.py`, with the same parameters and outputs (XDMF time series and GIF), but runs on several MPI processes. FEniCS parallelizes by **domain decomposition**: the mesh is split into one part per process, and each process assembles, solves and integrates only on its own part. Processes exchange data only along the boundaries between parts.

Compared with the serial script:

- **The matrix is assembled once.** With constant D and dt, the left-hand side does not change, so only the right-hand side vector is reassembled at each step. The serial script reassembles both at every step.
- **The solver scales in parallel.** The default is CG with an algebraic multigrid preconditioner (hypre BoomerAMG). `--solver lu` uses the parallel direct solver MUMPS instead.
- **The exact solution and the error are computed in parallel.** Each process evaluates the analytical series only at the degrees of freedom it owns. `errornorm` and `norm` integrate over the local part and sum the results across processes.
- **Output is collected on rank 0.** The XDMF file is written in parallel. For the GIF, every process sends its part of the mesh and its vertex values to rank 0 once, at the end, and rank 0 draws the animation.
- **Time stepping stays serial**, as in our solver: step n+1 needs the result of step n.

Usage:

```bash
mpirun -n 4 python Diffusion_Model_FEniCS_parallel.py                # CG + AMG on 4 processes
mpirun -n 4 python Diffusion_Model_FEniCS_parallel.py --solver lu    # direct solver (MUMPS)
mpirun -n 4 python Diffusion_Model_FEniCS_parallel.py --nx 200 --no-gif
```

Results are written to `results_parallel/`. With the conda-forge build of FEniCS 2019.1.0 (Python 3.10, MPICH) on macOS, set `export FI_PROVIDER=tcp` first. Otherwise MPICH hangs during start-up.

### Serial vs. Parallel Results

Both scripts were run on the 100 × 100 mesh with 100 time steps, on the same 18-core machine, with `OMP_NUM_THREADS=1`. The FFC just-in-time compilation was already cached, so it is not included in the times. "Wall time" is the whole run, including MPI start-up, imports and the GIF (about 3 s in total). "Time loop" is the 100 steps, including the error check at every step.

| Script | Processes | Time loop [s] | Assemble RHS + solve [s] | Wall time [s] | Speedup (wall) | Speedup (time loop) | Max rel. L2 error |
|---|---|---|---|---|---|---|---|
| `Diffusion_Model_FEniCS.py` | serial | – | – | 143.0 | 1.00 | – | 0.79% |
| `Diffusion_Model_FEniCS_parallel.py` | 1 | 138.6 | 0.56 | 141.7 | 1.01 | 1.00 | 0.79% |
| | 2 | 42.2 | 0.49 | 45.5 | 3.14 | 3.28 | 0.79% |
| | 4 | 15.2 | 0.59 | 18.5 | 7.73 | 9.12 | 0.79% |
| | 8 | 7.3 | 1.10 | 10.7 | 13.36 | 18.95 | 0.79% |

The parallel solution matches the serial one at every saved time step. With the direct solver (`--solver lu`), the largest difference is 3 × 10⁻¹⁵ relative to the peak value, which is round-off. With CG it is at most 4 × 10⁻¹⁰, set by the solver tolerance of 10⁻¹⁰.

Observations:

- **The error check takes almost all the time, not the solver.** At every call, `errornorm(..., degree_rise=2)` creates a P5 function space (about 250,000 degrees of freedom), interpolates both functions into it and integrates the difference. That costs about 1.3 s per step, or 132 s of the 139 s time loop. Assembling and solving take only about 0.5 s for all 100 steps.
- **The speedup is larger than the number of processes** (about 9× on 4 processes, 19× on 8) because the cost of `errornorm` grows faster than linearly with the mesh size. In a serial test, doubling the number of cells made one call 3.3–3.6× slower: 0.11 s, 0.37 s and 1.33 s for 5,000, 10,000 and 20,000 cells. When each process gets a smaller part of the mesh, this cost drops by more than the factor of the process count.
- **The solve itself does not get faster.** With only 10,201 unknowns, each process has too little work, and communication takes longer than the time saved. "Assemble RHS + solve" stays at about 0.5 s and grows to 1.1 s on 8 processes. The direct solver on 4 processes is also slower than on 1 (1.78 s against 0.29 s). Parallel solving pays off only on much larger meshes.

## Speedup Comparison: FEniCS vs. Our FEM Solver

Both solvers were run on the same problem (100 × 100 mesh, 100 steps) on the same machine.

- **FEniCS:** times are from the table above.
- **Our solver, "parallel stages":** the assembly and exact-solution stages timed by `benchmark_parallel.py --nx 100 --workers 2 4 8`.
- **Our solver, "full run":** `python -m Diffusion_Model_Simulation.fem --nx 100 --workers N --no-gif`, including Python start-up and pool start-up.

| Processes / workers | FEniCS wall time [s] | FEniCS speedup | Our solver, parallel stages [s] | Speedup | Our solver, full run [s] | Speedup |
|---|---|---|---|---|---|---|
| serial | 143.0 | 1.00 | 0.671 | 1.00 | 0.97 | 1.00 |
| 2 | 45.5 | 3.14 | 0.401 | 1.67 | 0.86 | 1.13 |
| 4 | 18.5 | 7.73 | 0.238 | 2.82 | 0.71 | 1.37 |
| 8 | 10.7 | 13.36 | 0.144 | 4.67 | 0.66 | 1.47 |

| | FEniCS (MPI) | Our solver (process pool) |
|---|---|---|
| How the work is split | Domain decomposition: each process owns part of the mesh | Independent tasks (one per element, one per time level) are sent to worker processes |
| What runs in parallel | Assembly, linear solve, error integrals, XDMF output | Element matrices, exact solution at each time level |
| What stays serial | Time stepping, drawing the GIF | Adding element matrices into `K` and `M`, time stepping, drawing the GIF |
| Speedup on 4 / 8 processes | 7.7× / 13.4× (whole run) | 2.8× / 4.7× (parallel stages), 1.4× / 1.5× (whole run) |
| Main limit | Communication in the solve, for small meshes | Cost of sending many small tasks between processes, pool start-up |

Observations:

- **FEniCS gets the larger speedup because it has much more work to split.** The serial FEniCS run takes 143 s, nearly all of it in the error check, and that work divides cleanly across processes. Our solver finishes the same problem in under 1 s. Each task is tiny, so communication and pool start-up take a large share of the time.
- **The speedups do not show which solver is better.** The FEniCS error is integrated in a P5 space and is a much more accurate (and much more expensive) error measure than ours. Without the error check, both solvers take well under a second for the solve.
- **Both are limited by serial time stepping.** Neither approach can split the 100 Backward Euler steps across processes. For FEniCS this matters on larger meshes, where the solve is no longer negligible. For our solver it already shows in the full-run speedup: about 0.07 s of time stepping plus the serial part of assembly does not get faster with more workers.