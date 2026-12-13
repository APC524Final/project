"""Parallel assembly: time serial vs. process-pool element assembly.

Both solvers compute element matrices independently, so assembly can be spread
over worker processes. This times each solver with 1, 2 and 4 workers and checks
the parallel result matches the serial one.

    python examples/05_parallel_assembly.py [--save DIR]
"""

import time
from concurrent.futures import ProcessPoolExecutor

from _common import LEGACY_MESH_DIR, finish, make_parser, use_headless_backend_if_saving


def best_of(fn, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def main():
    args = make_parser(__doc__).parse_args()
    use_headless_backend_if_saving(args.save)

    import matplotlib.pyplot as plt
    import numpy as np

    from Hertzian_contact_model.fem import Material, Mesh, PlaneState
    from Hertzian_contact_model.fem import assemble as assemble_hertz
    from Diffusion_Model_Simulation.fem.assembly import assemble as assemble_diff
    from Diffusion_Model_Simulation.fem.mesh import create_rect_mesh

    worker_counts = [1, 2, 4]
    hz_mesh = Mesh.rect(1.0, 1.0, 40, 40)
    material = Material.from_matprop_file(LEGACY_MESH_DIR / "matprop.txt", PlaneState.STRESS)
    coord, elemconn = create_rect_mesh(1.0, 1.0, 200, 200)

    timings = {"Hertzian (40x40)": [], "Diffusion (200x200)": []}
    ref_h = ref_d = None
    for w in worker_counts:
        with ProcessPoolExecutor(max_workers=w) as pool:   # reuse one pool for all repeats
            executor = pool if w > 1 else None
            if executor:                                    # warm up worker start-up
                list(pool.map(abs, range(w)))
            t, Kh = best_of(lambda: assemble_hertz(hz_mesh, material, workers=w, pool=executor))
            timings["Hertzian (40x40)"].append(t)
            t, (Kd, _) = best_of(lambda: assemble_diff(coord, elemconn, 0.01, w, executor))
            timings["Diffusion (200x200)"].append(t)
        if w == 1:
            ref_h, ref_d = Kh, Kd
        else:
            assert np.allclose(Kh, ref_h), "Hertzian parallel result differs"
            assert abs(Kd - ref_d).max() < 1e-12, "diffusion parallel result differs"

    print(f"{'solver':<22}" + "".join(f"{w:>10} w" for w in worker_counts))
    for name, ts in timings.items():
        print(f"{name:<22}" + "".join(f"{t:>10.3f}s" for t in ts))
        print(f"{'  speedup':<22}" + "".join(f"{ts[0] / t:>11.2f}" for t in ts))

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ts in timings.items():
        ax.plot(worker_counts, [ts[0] / t for t in ts], "o-", label=name)
    ax.plot(worker_counts, worker_counts, "k--", lw=1, label="ideal")
    ax.set_xlabel("workers"); ax.set_ylabel("assembly speedup")
    ax.set_xticks(worker_counts); ax.legend(); ax.grid(alpha=0.3)
    finish({"parallel_speedup": fig}, args.save)


if __name__ == "__main__":      # required: worker processes re-import this file on macOS/Windows
    main()
