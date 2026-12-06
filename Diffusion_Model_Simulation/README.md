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