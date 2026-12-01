import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.animation import FuncAnimation, PillowWriter

def make_gif(coord, elemconn, times, frames, path="results/diffusion_fem.gif"):
    tris = np.vstack([elemconn[:, [0, 1, 2]], elemconn[:, [0, 2, 3]]]) - 1
    triang = tri.Triangulation(coord[:, 0], coord[:, 1], tris)
    levels = np.linspace(0, 1, 51)

    fig, ax = plt.subplots(figsize=(6, 5))
    c = ax.tricontourf(triang, frames[0] / frames[0].max(), levels=levels, cmap="viridis")
    fig.colorbar(c, ax=ax, label="u / max u")

    def update(i):
        ax.clear()
        ax.tricontourf(triang, frames[i] / frames[i].max(), levels=levels, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title("t = %.2f,  max u = %.3f" % (times[i], frames[i].max()))

    anim = FuncAnimation(fig, update, frames=len(frames), interval=100)
    anim.save(path, writer=PillowWriter(fps=10))
    plt.close(fig)