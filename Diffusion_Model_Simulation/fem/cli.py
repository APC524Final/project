import argparse, os
import numpy as np
from .mesh import create_rect_mesh, boundary_nodes
from .assembly import assemble
from .boundary import split_dofs
from .solver import backward_euler
from .exact import exact_solution
from .postprocess import rel_l2_error

def main():
    p = argparse.ArgumentParser(description="2D Q4 FEM diffusion solver (serial)")
    p.add_argument("--nx", type=int, default=64)
    p.add_argument("--D", type=float, default=0.01)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()

    A, sigma0 = 10.0, 0.05
    coord, elemconn = create_rect_mesh(1.0, 1.0, args.nx, args.nx)
    K, M = assemble(coord, elemconn, args.D)
    free, fixed = split_dofs(len(coord), boundary_nodes(coord, 1.0, 1.0))

    r2 = (coord[:, 0] - 0.5)**2 + (coord[:, 1] - 0.5)**2
    u0 = A * np.exp(-r2 / (2 * sigma0**2))

    errors, frames, times = [], [u0.copy()], [0.0]
    def record(n, t, u):
        errors.append(rel_l2_error(M, u, exact_solution(coord, t, A, sigma0, args.D)))
        if n % 2 == 0:
            frames.append(u.copy()); times.append(t)

    dt = args.T / args.steps
    backward_euler(K, M, u0, free, fixed, dt, args.steps, callback=record)
    print("max relative L2 error = %.2f%%" % (100 * max(errors)))

    os.makedirs("results", exist_ok=True)
    np.savez("results/diffusion_fem.npz", coord=coord, elemconn=elemconn,
             times=np.array(times), frames=np.array(frames))
    from .plotting import make_gif
    make_gif(coord, elemconn, times, frames)