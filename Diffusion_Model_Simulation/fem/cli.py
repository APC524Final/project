import argparse, os, time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import numpy as np
from .mesh import create_rect_mesh, boundary_nodes
from .assembly import assemble
from .boundary import split_dofs
from .solver import backward_euler
from .exact import exact_solutions
from .postprocess import rel_l2_error

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="2D Q4 FEM diffusion solver")
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--D", type=float, default=0.01)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument(
        "--workers", type=int, default=os.cpu_count() or 1,
        help="number of worker processes for element and error calculations "
             "(default: all CPUs; use 1 for serial)",
    )
    p.add_argument("--no-gif", action="store_true", help="skip writing the GIF")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be at least 1")
    return args

def main(argv=None):
    args = parse_args(argv)
    pool = (ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1
            else nullcontext())
    with pool as executor:
        run(args, executor)

def run(args, executor=None):
    A, sigma0 = 10.0, 0.05
    coord, elemconn = create_rect_mesh(1.0, 1.0, args.nx, args.nx)

    t0 = time.perf_counter()
    K, M = assemble(coord, elemconn, args.D, args.workers, executor)
    t_asm = time.perf_counter() - t0
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))

    r2 = (coord[:, 0] - 0.5)**2 + (coord[:, 1] - 0.5)**2
    u0 = A * np.exp(-r2 / (2 * sigma0**2))

    # Time stepping is inherently sequential; keep every step so the exact
    # solutions (independent of each other) can be evaluated in parallel.
    snapshots, step_times, frames, times = [], [], [u0.copy()], [0.0]
    def record(n, t, u):
        snapshots.append(u.copy()); step_times.append(t)
        if n % 2 == 0:
            frames.append(u.copy()); times.append(t)

    dt = args.T / args.steps
    t0 = time.perf_counter()
    backward_euler(K, M, u0, free, fixed, dt, args.steps, callback=record)
    t_solve = time.perf_counter() - t0

    t0 = time.perf_counter()
    exact = exact_solutions(coord, step_times, A, sigma0, args.D,
                            args.workers, executor)
    errors = [rel_l2_error(M, u, ue) for u, ue in zip(snapshots, exact)]
    t_err = time.perf_counter() - t0

    print("workers = %d" % (args.workers if executor is not None else 1))
    print("assembly %.3fs | time stepping %.3fs | error evaluation %.3fs"
          % (t_asm, t_solve, t_err))
    print("max relative L2 error = %.2f%%" % (100 * max(errors)))

    os.makedirs("results", exist_ok=True)
    np.savez("results/diffusion_fem.npz", coord=coord, elemconn=elemconn,
             times=np.array(times), frames=np.array(frames))
    if not args.no_gif:
        from .plotting import make_gif
        make_gif(coord, elemconn, times, frames)
    return errors
