"""Visualize finite-element meshes and solver results with Matplotlib.

Each ``plot_*`` function creates and returns a new figure without calling
``show``. Call ``show()`` after creating the desired figures. This module
uses existing displacements, reactions, and stresses; it does not solve for
them.
"""

import matplotlib.pyplot as plt
import numpy as np

from .mesh import Mesh
from .results import Solution, StressResults


def plot_reactions(solution, component="y", title=None):
    """Plot reaction force against global degree-of-freedom (DOF) number.

    Parameters
    ----------
    solution : Solution
        Solver result with zero-based ``fixed_dofs`` and corresponding
        ``reactions`` in the same order. DOFs are interleaved by node:
        even indices represent x and odd indices represent y.
    component : {"x", "y"}, default "y"
        Reaction component to plot. The plot displays one-based DOF numbers.
    title : str or None, default None
        Custom figure title. If omitted or empty, use a component-specific
        title.

    Returns
    -------
    matplotlib.figure.Figure
        Figure showing the reactions at the selected fixed DOFs.
    """
    fixed = solution.fixed_dofs
    select = np.where(fixed % 2 == (0 if component == "x" else 1))[0]
    fig = plt.figure()
    plt.plot(fixed[select] + 1, solution.reactions[select], "b*:")
    plt.xlabel("Global DOF number (1-based)")
    plt.ylabel(f"Reaction force {component}")
    plt.title(title or f"Reaction force {component.upper()} and DOF number")
    return fig


def plot_deformed_mesh(mesh, solution, scale=100.0):
    """Overlay displaced element outlines on the original mesh.

    Parameters
    ----------
    mesh : Mesh
        Mesh providing nodal coordinates and element connectivity. Each
        outline connects the nodes of an element in connectivity order
        and closes back to its first node.
    solution : Solution
        Nodal displacement components ``ux`` and ``uy``, indexed in the
        same node order as the mesh.
    scale : float, default 100.0
        Factor applied to displacements before adding them to the original
        coordinates. Use 1.0 to show displacements without magnification.
        The mesh and stored displacements are unchanged.

    Returns
    -------
    matplotlib.figure.Figure
        Equal-aspect plot with dashed black original outlines and solid
        red displaced outlines.
    """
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
    """Plot element stresses along a coordinate-zero edge of the mesh.

    Parameters
    ----------
    mesh : Mesh
        Mesh providing coordinates and the element and node indices on
        the selected edge.
    stresses : StressResults
        Element-wise ``S11`` and ``S22`` values in mesh element order.
    edge : {"x=0", "y=0"}, default "x=0"
        Edge to sample. Position along the edge is the y coordinate for
        ``"x=0"`` and the x coordinate for ``"y=0"``.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with stress on the horizontal axis and position along the
        edge on the vertical axis. S11 is red and S22 is blue.

    Notes
    -----
    Element stresses are paired, in mesh query order, with edge-node
    positions starting at the second returned node. Only available pairs
    are plotted; stresses are not interpolated to nodes.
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
    """Bind a close-all shortcut to each currently open pyplot figure.

    Parameters
    ----------
    key : str, default "q"
        Matplotlib key identifier to match. Pressing this key in a bound
        figure closes all pyplot figures open at the time of the keypress.

    Notes
    -----
    Call this after creating the figures that should accept the shortcut.
    Figures created later do not automatically receive the handler.
    """
    def _on_key(event):
        if event.key == key:
            plt.close("all")

    for num in plt.get_fignums():
        plt.figure(num).canvas.mpl_connect("key_press_event", _on_key)


def show():
    """Display all open figures using Matplotlib's active backend.

    Delegates to ``matplotlib.pyplot.show()`` without overriding its
    default blocking behavior.
    """
    plt.show()
