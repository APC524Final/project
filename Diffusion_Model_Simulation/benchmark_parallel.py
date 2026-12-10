"""Compare serial and parallel run times of the diffusion FEM solver.

Times the two parallelized stages, element assembly and exact-solution
evaluation, for several mesh sizes and worker counts, checks that the
parallel results equal the serial ones, and prints the speedup.

Run from this folder:
    python benchmark_parallel.py
    python benchmark_parallel.py --nx 64 128 --workers 2 4
or from the project root:
    python -m Diffusion_Model_Simulation.benchmark_parallel
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Put the project root on the import path so that
# `python benchmark_parallel.py` works from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Diffusion_Model_Simulation.fem.assembly import assemble
from Diffusion_Model_Simulation.fem.exact import exact_solutions
from Diffusion_Model_Simulation.fem.mesh import create_rect_mesh

A, SIGMA0, D = 10.0, 0.05, 0.01


def best_time(fn, repeat):
    """Return (fastest wall time over ``repeat`` runs, result of the last run)."""
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def run_stages(coord, elemconn, times, workers, executor, repeat):
    t_asm, (K, M) = best_time(
        lambda: assemble(coord, elemconn, D, workers, executor), repeat)
    t_ex, exact = best_time(
        lambda: exact_solutions(coord, times, A, SIGMA0, D, workers, executor), repeat)
    return t_asm, t_ex, (K, M, exact)


def same_results(a, b):
    K1, M1, ex1 = a
    K2, M2, ex2 = b
    return (abs(K1 - K2).max() < 1e-12 and abs(M1 - M2).max() < 1e-12
            and all(np.allclose(u, v) for u, v in zip(ex1, ex2)))


def main():
    cpus = os.cpu_count() or 1
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nx", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--workers", type=int, nargs="+",
                   default=sorted({2, 4, cpus} - {1}))
    p.add_argument("--steps", type=int, default=100,
                   help="number of time levels for the exact solution")
    p.add_argument("--repeat", type=int, default=3,
                   help="runs per case; the fastest is reported")
    args = p.parse_args()

    times = np.linspace(0.0, 1.0, args.steps + 1)[1:]
    print(f"CPUs: {cpus}, time levels: {args.steps}, best of {args.repeat} runs\n")
    header = f"{'nx':>5} {'elements':>9} {'workers':>8} {'assembly [s]':>13} " \
             f"{'exact [s]':>10} {'total [s]':>10} {'speedup':>8} {'match':>6}"
    print(header)
    print("-" * len(header))

    for nx in args.nx:
        coord, elemconn = create_rect_mesh(1.0, 1.0, nx, nx)
        t_asm, t_ex, ref = run_stages(coord, elemconn, times, 1, None, args.repeat)
        serial = t_asm + t_ex
        print(f"{nx:>5} {len(elemconn):>9} {'serial':>8} {t_asm:>13.3f} "
              f"{t_ex:>10.3f} {serial:>10.3f} {1.0:>8.2f} {'-':>6}")

        for w in args.workers:
            with ProcessPoolExecutor(max_workers=w) as ex:
                list(ex.map(abs, range(w)))  # start the workers before timing
                t_asm, t_ex, out = run_stages(coord, elemconn, times, w, ex,
                                              args.repeat)
            total = t_asm + t_ex
            ok = "yes" if same_results(ref, out) else "NO"
            print(f"{'':>5} {'':>9} {w:>8} {t_asm:>13.3f} {t_ex:>10.3f} "
                  f"{total:>10.3f} {serial / total:>8.2f} {ok:>6}")
        print()


if __name__ == "__main__":
    main()
