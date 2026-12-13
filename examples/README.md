# Examples

Runnable scripts demonstrating the two solvers. Run them from the repository root after `uv sync`:

```bash
uv run python examples/01_hertzian_contact.py
```

(or activate `.venv` and use `python`). Each script opens Matplotlib windows by default. Pass `--save DIR` to write the figures as PNG files instead, which also works without a display.

| Script | Demonstrates |
|---|---|
| `01_hertzian_contact.py` | Full Hertzian workflow on the legacy quarter-disk mesh: assemble, solve, recover stresses, plot the deformed mesh, reactions and edge stresses. |
| `02_hertzian_options.py` | Plane stress vs. plane strain and full vs. reduced integration (reduced integration gives a softer, hourglass-prone element). |
| `03_hertzian_vs_fenics.py` | Validation against the saved FEniCSx results (agreement to about 1e-15). FEniCSx is not needed. |
| `04_diffusion.py` | Gaussian diffusion with Backward Euler, compared with the analytical solution. Plots snapshots and the error history. `--gif` also writes an animation; `--nx`, `--steps`, `--T`, `--D` change the problem. |
| `05_parallel_assembly.py` | Serial vs. process-pool assembly for both solvers, with a speedup plot. Takes about 15 s. |

`_common.py` holds the small helpers the scripts share (the `--save` option and path setup).
