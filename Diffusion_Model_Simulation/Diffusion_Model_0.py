from fenics import *
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import argparse
import math
from matplotlib.animation import FuncAnimation, PillowWriter

set_log_level(LogLevel.WARNING)  # hide FEniCS "Solving linear variational problem" messages
os.makedirs("results", exist_ok=True)

# parameters
D = 0.01           # diffusion coefficient

parser = argparse.ArgumentParser(description="Run the 2D diffusion simulation.")
parser.add_argument("--final-time", type=float, default=1.0)
parser.add_argument("--steps", type=int, default=100)
args = parser.parse_args()

if not math.isfinite(args.final_time) or args.final_time <= 0:
    parser.error("--final-time must be a finite number greater than zero")
if args.steps <= 0:
    parser.error("--steps must be greater than zero")

T = args.final_time
num_steps = args.steps

dt = T / num_steps
nx = ny = 100       # mesh resolution
sigma0 = 0.05      # initial width of the Gaussian at the center
A = 10.0           # initial peak concentration

mesh = UnitSquareMesh(nx, ny)
V = FunctionSpace(mesh, "P", 1)

# initial condition: Gaussian with peak 1 and width sigma0 at the center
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

# ===============================
# exact solution of this problem (Gaussian start, u = 0 on the walls), only used to check the result.
k = np.arange(1, 60, 2)                          
s_k = (-1.0) ** ((k - 1) // 2)         # sin(k pi/2) = +1, -1, +1, ...
K2 = k[:, None]**2 + k[None, :]**2               # m^2 + n^2

V_e = FunctionSpace(mesh, "P", 3)          # higher-order space for an accurate error
xy_e = V_e.tabulate_dof_coordinates()
Sx = np.sin(np.pi * np.outer(xy_e[:, 0], k))     
Sy = np.sin(np.pi * np.outer(xy_e[:, 1], k))     
u_e = Function(V_e)

def exact_solution(t):
    c = A * 8 * np.pi * sigma0**2 * np.outer(s_k, s_k) * np.exp(-(sigma0**2 / 2 + D * t) * np.pi**2 * K2)
    u_e.vector().set_local(np.sum((Sx @ c) * Sy, axis=1))
    u_e.vector().apply("insert")
    return u_e
# ===============================

# all time steps in one file (diffusion.xdmf + diffusion.h5)
xdmf = XDMFFile("results/diffusion.xdmf")
xdmf.parameters["flush_output"] = True
xdmf.parameters["functions_share_mesh"] = True
xdmf.parameters["rewrite_function_mesh"] = False

t = 0.0
xdmf.write(u_sol, t)

times = [t]
frames = [u_sol.compute_vertex_values(mesh)]
errors = []

# Solve the diffusion problem over time
for n in range(num_steps):
    t = (n + 1) * dt
    solve(a == L, u_sol, bc)
    u_n.assign(u_sol)
    # compare with the exact solution (after solving, not used by the solver)
    u_ex = exact_solution(t)
    err = errornorm(u_ex, u_sol, "L2", degree_rise=2)
    rel_err = err / norm(u_ex, "L2")
    errors.append(rel_err)

    xdmf.write(u_sol, t)
    if (n + 1) % 2 == 0 or n + 1 == num_steps:
        times.append(t)
        frames.append(u_sol.compute_vertex_values(mesh))

xdmf.close()
print("max relative L2 error over all steps = %.2f%%" % (100 * max(errors)))

# ===============================
# Create animation
xy = mesh.coordinates()
triang = tri.Triangulation(xy[:, 0], xy[:, 1], mesh.cells())
levels = np.linspace(0, 1, 51)

fig, ax = plt.subplots(figsize=(6, 5))
c = ax.tricontourf(triang, frames[0] / frames[0].max(), levels=levels, cmap="viridis")
fig.colorbar(c, ax=ax, label="u / max u")

def update(i):
    ax.clear()
    ax.tricontourf(triang, frames[i] / frames[i].max(), levels=levels, cmap="viridis")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("t = %.2f,  max u = %.3f" % (times[i], frames[i].max()))

anim = FuncAnimation(fig, update, frames=len(frames), interval=100)
anim.save("results/diffusion.gif", writer=PillowWriter(fps=10))
plt.close(fig)
# ===============================
