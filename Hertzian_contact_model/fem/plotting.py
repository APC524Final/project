"""All matplotlib visualization for the solver. No numerics here."""

import matplotlib.pyplot as plt
import numpy as np

from .mesh import Mesh
from .results import Solution, StressResults


def plot_reactions(solution, component="y", title=None):
    """Reaction forces at the fixed DOFs of one component vs. global DOF number."""
    fixed = solution.fixed_dofs
    select = np.where(fixed % 2 == (0 if component == "x" else 1))[0]
    fig = plt.figure()
    plt.plot(fixed[select] + 1, solution.reactions[select], "b*:")
    plt.xlabel("Global DOF number (1-based)")
    plt.ylabel(f"Reaction force {component}")
    plt.title(title or f"Reaction force {component.upper()} and DOF number")
    return fig


def plot_deformed_mesh(mesh, solution, scale=100.0):
    """Undeformed (dashed) and deformed (solid) element outlines."""
    ux, uy = solution.ux, solution.uy
    fig = plt.figure()
    for nodes in mesh.elemconn:
        x = mesh.coords[nodes, 0]
        y = mesh.coords[nodes, 1]
        plt.plot(np.append(x, x[0]), np.append(y, y[0]), "k--")
        xd = x + scale * ux[nodes]
        yd = y + scale * uy[nodes]
        plt.plot(np.append(xd, xd[0]), np.append(yd, yd[0]), "r-")
    plt.title(f"Undeformed (dashed) and deformed mesh, {scale:g}x scale")
    plt.axis("equal")
    return fig


def plot_edge_stress(mesh, stresses, edge="x=0"):
    """S11/S22 of the elements lying on an edge, vs. position along the edge.

    edge="x=0" plots the vertical edge (stress vs. y), edge="y=0" the
    horizontal edge (stress vs. x), matching the original solver's plots.
    """
    axis = 0 if edge == "x=0" else 1
    other = 1 - axis
    edge_elements = mesh.elements_on(axis, 0.0)
    edge_nodes = mesh.nodes_on(axis, 0.0)

    S_edge = stresses.S11[edge_elements]
    T_edge = stresses.S22[edge_elements]
    pos = mesh.coords[edge_nodes, other]

    fig = plt.figure()
    m = min(len(edge_elements), len(pos) - 1)
    plt.plot(S_edge[:m], pos[1 : m + 1], "r*--")
    plt.plot(T_edge[:m], pos[1 : m + 1], "b*--")
    plt.ylabel("y" if axis == 0 else "x")
    plt.xlabel("Stress")
    plt.legend(["S11", "S22"], loc="best")
    if axis == 0:
        plt.title("Stress distribution at x=0 and y varies (vertical distribution)")
    else:
        plt.title("Stress distribution at y=0 and x varies (horizontal distribution)")
    return fig


def attach_quit_handler(key="q"):
    """Close all figures when `key` is pressed in any open figure."""
    def _on_key(event):
        if event.key == key:
            plt.close("all")

    for num in plt.get_fignums():
        plt.figure(num).canvas.mpl_connect("key_press_event", _on_key)


def show():
    plt.show()
