"""MPI-parallel version of Diffusion_Model_FEniCS.py.

How the work is split:

* Domain decomposition. Under MPI, FEniCS partitions the mesh so every process
  owns part of the cells and dofs. Assembly, the linear solve, the error
  integrals and the XDMF output all run on the local part only, with MPI
  communication at partition boundaries.
* The left-hand side matrix does not change in time (constant D and dt), so it
  is assembled once. Each step only reassembles the right-hand side vector.
* The default solver is CG + algebraic multigrid (hypre BoomerAMG), which scales
  well with the number of processes. ``--solver lu`` uses a parallel direct
  solver (MUMPS) instead, as close as possible to the serial script.
* The exact solution is evaluated by each process only at the dofs it owns.
* Each process stores the vertex values of its own part of the mesh. They are
  gathered on rank 0 once, at the end, to draw the GIF.

Time stepping itself stays sequential: step n+1 needs the result of step n.
Set OMP_NUM_THREADS=1 so MPI processes do not compete with BLAS threads.
"""

import argparse
import os

from fenics import *
import numpy as np
from time import perf_counter

comm = MPI.comm_world
rank = comm.rank
nproc = comm.size


def log(msg):
    if rank == 0:
        print(msg, flush=True)


parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--nx", type=int, default=100, help="mesh resolution (nx = ny)")
parser.add_argument("--num-steps", type=int, default=100, help="number of time steps")
parser.add_argument("--solver", choices=["cg", "lu"], default="cg",
                    help="cg: CG + AMG (default); lu: parallel direct solver")
parser.add_argument("--outdir", default="results_parallel", help="output directory")
parser.add_argument("--no-gif", action="store_true", help="skip the animation")
args = parser.parse_args()

set_log_level(LogLevel.WARNING)  # hide FEniCS "Solving linear variational problem" messages
if rank == 0:
    os.makedirs(args.outdir, exist_ok=True)
comm.barrier()

# parameters (same as Diffusion_Model_FEniCS.py)
D = 0.01           # diffusion coefficient
T = 1.0            # final time
num_steps = args.num_steps
dt = T / num_steps
nx = ny = args.nx  # mesh resolution
sigma0 = 0.05      # initial width of the Gaussian at the center
A = 10.0           # initial peak concentration

comm.barrier()
t_start = perf_counter()

mesh = UnitSquareMesh(comm, nx, ny)  # partitioned across the MPI processes
V = FunctionSpace(mesh, "P", 1)
log("processes = %d, dofs = %d, solver = %s" % (nproc, V.dim(), args.solver))

# initial condition: Gaussian with peak A and width sigma0 at the center
u_0 = Expression("A*exp(-(pow(x[0]-0.5,2) + pow(x[1]-0.5,2)) / (2*s0*s0))",
                 degree=4, s0=sigma0, A=A)
u_n = interpolate(u_0, V)

# boundary condition: u = 0 on all walls
bc = DirichletBC(V, Constant(0), "on_boundary")

# backward Euler, no source
u = TrialFunction(V)
v = TestFunction(V)
a = u*v*dx + dt*D*dot(grad(u), grad(v))*dx
L = u_n*v*dx

u_sol = Function(V, name="u")
u_sol.assign(u_n)

# The matrix is the same at every step: assemble it once. SystemAssembler
# applies the BC symmetrically, so the matrix stays SPD for CG.
assembler = SystemAssembler(a, L, bc)
A_mat = PETScMatrix(comm)
b = PETScVector(comm)
assembler.assemble(A_mat)

if args.solver == "lu":
    method = "mumps" if has_lu_solver_method("mumps") else "default"
    solver = PETScLUSolver(comm, A_mat, method)
else:
    pc = "hypre_amg" if has_krylov_solver_preconditioner("hypre_amg") else "jacobi"
    solver = PETScKrylovSolver("cg", pc)
    solver.set_operator(A_mat)
    solver.parameters["relative_tolerance"] = 1e-10
    solver.parameters["absolute_tolerance"] = 1e-14
    solver.parameters["nonzero_initial_guess"] = True  # start from previous step

# ===============================
# exact solution of this problem (Gaussian start, u = 0 on the walls), only used to check the result.
# Each process evaluates the series only at the dofs it owns.
k = np.arange(1, 60, 2)
s_k = (-1.0) ** ((k - 1) // 2)         # sin(k pi/2) = +1, -1, +1, ...
K2 = k[:, None]**2 + k[None, :]**2               # m^2 + n^2

V_e = FunctionSpace(mesh, "P", 3)          # higher-order space for an accurate error
xy_e = V_e.tabulate_dof_coordinates()      # owned dofs of this process only
Sx = np.sin(np.pi * np.outer(xy_e[:, 0], k))
Sy = np.sin(np.pi * np.outer(xy_e[:, 1], k))
u_e = Function(V_e)


def exact_solution(t):
    c = A * 8 * np.pi * sigma0**2 * np.outer(s_k, s_k) * np.exp(-(sigma0**2 / 2 + D * t) * np.pi**2 * K2)
    u_e.vector().set_local(np.sum((Sx @ c) * Sy, axis=1))
    u_e.vector().apply("insert")  # also updates ghost values
    return u_e
# ===============================


# all time steps in one file (diffusion.xdmf + diffusion.h5), written in parallel
xdmf = XDMFFile(comm, os.path.join(args.outdir, "diffusion.xdmf"))
xdmf.parameters["flush_output"] = True
xdmf.parameters["functions_share_mesh"] = True
xdmf.parameters["rewrite_function_mesh"] = False

t = 0.0
xdmf.write(u_sol, t)

times = [t]
frames = [u_sol.compute_vertex_values(mesh)]  # local vertices of this process
errors = []

comm.barrier()
t_loop = perf_counter()
t_solve = 0.0

# Solve the diffusion problem over time
for n in range(num_steps):
    t = (n + 1) * dt
    tic = perf_counter()
    assembler.assemble(b)           # only the right-hand side changes
    solver.solve(u_sol.vector(), b)
    t_solve += perf_counter() - tic
    u_n.assign(u_sol)
    # compare with the exact solution (after solving, not used by the solver)
    u_ex = exact_solution(t)
    err = errornorm(u_ex, u_sol, "L2", degree_rise=2)  # collective: global value on every rank
    rel_err = err / norm(u_ex, "L2")
    errors.append(rel_err)

    xdmf.write(u_sol, t)
    if (n + 1) % 2 == 0:
        times.append(t)
        frames.append(u_sol.compute_vertex_values(mesh))

xdmf.close()
comm.barrier()
t_end = perf_counter()

log("max relative L2 error over all steps = %.2f%%" % (100 * max(errors)))
log("setup %.3f s | time loop %.3f s (of which assemble b + solve %.3f s) | total %.3f s"
    % (t_loop - t_start, t_end - t_loop, MPI.max(comm, t_solve), t_end - t_start))

# ===============================
# Create animation: gather every process's part of the mesh and its vertex
# values on rank 0, then draw there. Vertices on partition boundaries come from
# several processes with identical values; cells belong to exactly one process.
if not args.no_gif:
    gidx = np.asarray(mesh.topology().global_indices(0), dtype=np.int64)
    local = (gidx, mesh.coordinates(), gidx[mesh.cells()], np.array(frames))
    parts = comm.gather(local, root=0)

    if rank == 0:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as tri
        from matplotlib.animation import FuncAnimation, PillowWriter

        n_vertices = mesh.num_entities_global(0)
        xy = np.empty((n_vertices, 2))
        vals = np.empty((len(frames), n_vertices))
        cells = []
        for g, x, c, f in parts:
            xy[g] = x
            vals[:, g] = f
            cells.append(c)
        triang = tri.Triangulation(xy[:, 0], xy[:, 1], np.vstack(cells))
        levels = np.linspace(0, 1, 51)

        fig, ax = plt.subplots(figsize=(6, 5))
        c = ax.tricontourf(triang, vals[0] / vals[0].max(), levels=levels, cmap="viridis")
        fig.colorbar(c, ax=ax, label="u / max u")

        def update(i):
            ax.clear()
            ax.tricontourf(triang, vals[i] / vals[i].max(), levels=levels, cmap="viridis")
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title("t = %.2f,  max u = %.3f" % (times[i], vals[i].max()))

        anim = FuncAnimation(fig, update, frames=len(vals), interval=100)
        anim.save(os.path.join(args.outdir, "diffusion.gif"), writer=PillowWriter(fps=10))
        plt.close(fig)
# ===============================
