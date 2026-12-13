# 2D Finite Element Solvers: Hertzian Contact and Transient Diffusion

A from-scratch 2D finite element code (NumPy/SciPy) with bilinear quadrilateral (Q4) elements, applied to two benchmark problems. Each solver is checked against an independent reference (FEniCS/FEniCSx results or an analytical solution), and the element-level work is parallelized with process pools.

| Problem | Package | What it solves |
|---|---|---|
| Hertzian contact | `Hertzian_contact_model/` | Linear elasticity (plane stress or plane strain) on a quarter-disk with roller supports and a point load. Selectable full 2×2 or reduced integration. |
| Diffusion | `Diffusion_Model_Simulation/` | Transient diffusion of a Gaussian blob on the unit square, with Backward Euler time stepping and time-dependent Dirichlet boundaries. Compared with the analytical solution. |

A Tkinter GUI (`fem_gui/`) wraps both solvers.

## Repository layout

```
Hertzian_contact_model/
  fem/                        solver package (mesh, element, assembly, boundary, solver, postprocess, plotting, cli)
  contact_geometry/*.txt      legacy mesh, boundary-condition, load and material files
  fem_solver_hertzian.py      parallel element routines
  fenicsx_hertzian.py         FEniCSx reference solver
  fem_results/, fenics_results/   saved outputs from each solver
  tests/
Diffusion_Model_Simulation/
  fem/                        solver package (mesh, element, assembly, boundary, solver, exact, postprocess, parallel, cli)
  Diffusion_Model_FEniCS*.py  serial and MPI FEniCS reference solvers
  benchmark_parallel.py       serial vs. parallel timings
  results_from_FEniCS/, results_from_fem/
  tests/
fem_gui/                      Tkinter front end (`fem-gui`)
examples/                     runnable demo scripts that plot their results
docs/                         Sphinx API documentation
```

`Diffusion_Model_Simulation/README.md` has the diffusion problem setup and the parallel-performance results, including the comparison with FEniCS.

## Installation

Requires Python ≥ 3.13. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # installs the project and dev dependencies (pytest, h5py)
```

Or with pip:

```bash
pip install -e .
```

This installs three commands: `hertzian-fem`, `diffusion-fem` and `fem-gui`.

The FEniCS/FEniCSx reference scripts are not needed to run the solvers. They are only used to regenerate the reference results (see the docstrings in each script; FEniCSx runs in the official Docker image). The reference outputs are committed to the repository.

## Basic usage

### Hertzian contact

Run on the legacy quarter-disk mesh, plane stress, full integration, with 4 assembly workers, writing the plots to a directory:

```bash
uv run hertzian-fem --stress --full --mesh file \
    --data-dir Hertzian_contact_model/contact_geometry \
    --workers 4 --outdir out_hertz
```

You must choose one of `--stress`/`--strain` and one of `--full`/`--reduced`. Other options:

- `--mesh rect` or `--mesh disk` generates a mesh instead of reading the files (`--nx --ny --a --b` or `--nr --ntheta --r`).
- `--load-scale` scales the loads. The default of 500 reproduces the legacy scaling; use 1 for the physical load.
- Without `--outdir`, the plots open in interactive windows.

The program prints the maximum displacement, the total reaction force and the maximum von Mises stress. It writes the reaction, deformed-mesh and edge-stress plots as PNGs.

### Diffusion

```bash
uv run diffusion-fem --nx 64 --steps 100 --T 1.0 --workers 4
```

This solves on an `nx × nx` mesh, prints the phase timings and the maximum relative L2 error against the analytical solution, and writes `results/diffusion_fem.npz` and an animated GIF. Add `--no-gif` to skip the animation. `--workers 1` runs serially; by default all CPU cores are used.

### From Python

```python
from Hertzian_contact_model.fem.cli import main as hertz
from Diffusion_Model_Simulation.fem.cli import main as diffusion

hertz(["--stress", "--full", "--mesh", "rect", "--nx", "16", "--ny", "8", "--outdir", "out"])
diffusion(["--nx", "32", "--no-gif", "--workers", "1"])
```

### GUI

```bash
uv run fem-gui
```

It has one tab per solver, and the Hertzian tab can use the legacy mesh files.

### Examples

The `examples/` directory has scripts that run the solvers from Python and plot the results (deformed mesh and stresses, FEniCS comparison, diffusion vs. the analytical solution, parallel speedup):

```bash
uv run python examples/01_hertzian_contact.py
uv run python examples/04_diffusion.py --save out   # write PNGs instead of opening windows
```

See `examples/README.md` for the full list.

## Tests

```bash
uv run pytest -m "not performance"   # what CI runs
uv run pytest                        # also runs hardware-dependent speed tests
```

The tests cover element matrices, assembly, mesh generation, patch tests, serial/parallel agreement, the analytical diffusion solution, and agreement with the saved FEniCS results.

## Documentation

API docs are built with Sphinx (CI builds them on every push):

```bash
pip install . sphinx furo sphinx-copybutton
python -m sphinx -b html docs build/html
```

## Authors

PhuongAnh Nguyen, Jack Morgenstein, Lisa Shao, Shawn Li — CSE 524.
