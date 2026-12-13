"""Diffusion: Gaussian blob on the unit square vs. the analytical solution.

Assembles the diffusion (K) and mass (M) matrices on a Q4 mesh, advances a
centered Gaussian with Backward Euler, and compares every step with the exact
solution. Shows snapshots, the error history, and optionally writes a GIF.

    python examples/04_diffusion.py [--nx 48] [--steps 100] [--gif] [--save DIR]
"""

from _common import finish, make_parser, use_headless_backend_if_saving

p = make_parser(__doc__)
p.add_argument("--nx", type=int, default=48, help="elements per side")
p.add_argument("--steps", type=int, default=100)
p.add_argument("--T", type=float, default=1.0, help="final time")
p.add_argument("--D", type=float, default=0.01, help="diffusion coefficient")
p.add_argument("--gif", action="store_true", help="also write diffusion_example.gif")
args = p.parse_args()
use_headless_backend_if_saving(args.save)

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.boundary import split_dofs
from Diffusion_Model_Simulation.fem.exact import exact_solutions
from Diffusion_Model_Simulation.fem.mesh import boundary_nodes, create_rect_mesh
from Diffusion_Model_Simulation.fem.postprocess import rel_l2_error
from Diffusion_Model_Simulation.fem.solver import backward_euler

A, SIGMA0 = 10.0, 0.05
coord, elemconn = create_rect_mesh(1.0, 1.0, args.nx, args.nx)
K, M = assemble(coord, elemconn, args.D)
free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))

u0 = A * np.exp(-np.sum((coord - 0.5) ** 2, axis=1) / (2 * SIGMA0**2))
dt = args.T / args.steps
times, fields = [], []
def record(n, t, u):
    times.append(t); fields.append(u.copy())
backward_euler(K, M, u0, free, fixed, dt, args.steps, callback=record)

exact = exact_solutions(coord, times, A, SIGMA0, args.D)
errors = np.array([rel_l2_error(M, u, ue) for u, ue in zip(fields, exact)])
print(f"{len(coord)} nodes, {len(elemconn)} elements, dt = {dt:g}")
print(f"max relative L2 error = {100 * errors.max():.2f}% (at t = {times[errors.argmax()]:.2f})")

tris = np.vstack([elemconn[:, [0, 1, 2]], elemconn[:, [0, 2, 3]]]) - 1
triang = mtri.Triangulation(coord[:, 0], coord[:, 1], tris)
picks = [0, args.steps // 4 - 1, args.steps // 2 - 1, args.steps - 1]

fig1, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, sharey=True)
for col, i in enumerate(picks):
    levels = np.linspace(0, fields[i].max(), 21)       # one color scale per time (FEM and exact share it)
    for row, (field, name) in enumerate(((fields[i], "FEM"), (exact[i], "exact"))):
        c = axes[row, col].tricontourf(triang, field, levels=levels, extend="both")
        axes[row, col].set_title(f"{name}, t = {times[i]:.2f}")
        axes[row, col].set_aspect("equal")
    cb = fig1.colorbar(c, ax=axes[:, col], orientation="horizontal", pad=0.08, shrink=0.9,
                       label=f"u (max {fields[i].max():.2f})")
    cb.set_ticks(np.round(np.linspace(0, fields[i].max(), 4), 2))

fig2, ax = plt.subplots(figsize=(6, 4))
ax.plot(times, 100 * errors)
ax.set_xlabel("t"); ax.set_ylabel("relative L2 error [%]")
ax.set_title("FEM vs. analytical solution")
ax.grid(alpha=0.3)

if args.gif:
    from pathlib import Path
    from Diffusion_Model_Simulation.fem.plotting import make_gif
    out = Path(args.save or ".")
    out.mkdir(parents=True, exist_ok=True)
    make_gif(coord, elemconn, [0.0] + times[::2], [u0] + fields[::2],
             path=str(out / "diffusion_example.gif"))
    print(f"saved {out / 'diffusion_example.gif'}")

finish({"diffusion_snapshots": fig1, "diffusion_error": fig2}, args.save)
