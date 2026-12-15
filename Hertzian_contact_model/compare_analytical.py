"""Compare the numpy fem package's quarter-disk solution to the closed-form
analytical solution (disk under two diametral point loads).

Solves the legacy quarter-disk problem (``contact_geometry/*.txt``, R=1)
with the in-repo Q4 solver, then plots S11 and S22 along the x=0 symmetry
edge against :func:`fem.analytical.disk_point_load_stress`, shading the
region close to the load point where the point-load singularity makes the
comparison meaningless.

dolfinx is not pip-installable, so the FEniCSx curve is not solved here
in-process. Instead, if ``fenics_results/stresses.csv`` exists (written by
running ``fenicsx_hertzian.py`` inside the official Docker image -- see
that script's docstring), its per-element S11/S22 are overlaid too.

``fenics_results/`` is the shared golden reference also used by
``tests/test_fenics.py`` and ``examples/03_hertzian_vs_fenics.py``, both of
which expect a **plane-stress** run -- so this script uses plane stress too,
to stay consistent with that reference rather than silently regenerating it
under different physics. Regenerate it with:

    docker run --rm -v "$(pwd)":/work -w /work \\
        --user "$(id -u):$(id -g)" \\
        --entrypoint python ghcr.io/fenics/dolfinx/lab:v0.10.0 \\
        Hertzian_contact_model/fenicsx_hertzian.py --stress --compare \\
        --outdir Hertzian_contact_model/fenics_results

from the repo root.
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fem import (
    BoundaryConditions,
    Material,
    Mesh,
    PlaneState,
    assemble,
    disk_point_load_stress,
    element_stresses,
    quarter_model_total_load,
    solve,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contact_geometry")
FENICS_STRESSES_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fenics_results", "stresses.csv"
)
NEAR_LOAD_FRACTION = 0.15  # fraction of R around the load point to exclude/shade


def load_fenics_stresses(path):
    """Per-element S11/S22 from a ``fenicsx_hertzian.py`` run, or None.

    Row order matches ``mesh.elemconn`` (both come from the same
    ``contact_geometry/elemconn.txt``), so the result can be indexed with
    the same element indices as the in-repo solver's stresses.
    """
    if not os.path.exists(path):
        return None
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 1], data[:, 2]


def edge_elements(mesh, axis, value):
    """Element indices along the mesh edge axis=value, sorted by the other
    coordinate, plus their centroids."""
    elems = mesh.elements_on(axis, value)
    centroids = mesh.coords[mesh.elemconn[elems]].mean(axis=1)
    order = np.argsort(centroids[:, 1 - axis])
    return elems[order], centroids[order]


def main():
    plane_state = PlaneState.STRESS
    mesh = Mesh.from_files(DATA_DIR)
    bc = BoundaryConditions.from_files(DATA_DIR)
    material = Material.from_matprop_file(f"{DATA_DIR}/matprop.txt", plane_state)

    solution = solve(assemble(mesh, material), bc)
    stresses = element_stresses(mesh, material, solution.u_flat)

    R = float(mesh.coords[:, 1].max())
    load_node = int(np.argmax(np.abs(bc.loads[:, 1])))
    load_value = bc.loads[load_node, 1]
    F = quarter_model_total_load(load_value, solution.load_scale)

    elems, centroids = edge_elements(mesh, axis=0, value=0.0)
    x_c, y_c = centroids[:, 0], centroids[:, 1]
    S11_fem, S22_fem = stresses.S11[elems], stresses.S22[elems]
    S11_ana, S22_ana, _ = disk_point_load_stress(x_c, y_c, R, F, material.thickness)

    fenics_stresses = load_fenics_stresses(FENICS_STRESSES_CSV)
    have_fenics = fenics_stresses is not None
    if have_fenics:
        S11_all, S22_all = fenics_stresses
        S11_fenics, S22_fenics = S11_all[elems], S22_all[elems]

    y_dense = np.linspace(0.0, R * 0.999, 400)
    S11_dense, S22_dense, _ = disk_point_load_stress(0.0, y_dense, R, F, material.thickness)

    near_load = R - R * NEAR_LOAD_FRACTION
    dense_away = y_dense <= near_load
    fem_away = y_c <= near_load

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, S_fem, S_fenics, S_dense, label in (
        (axes[0], S11_fem, S11_fenics if have_fenics else None, S11_dense, "S11"),
        (axes[1], S22_fem, S22_fenics if have_fenics else None, S22_dense, "S22"),
    ):
        ax.axvspan(near_load / R, 1.0, color="0.85", zorder=0, label="near load")
        ax.plot(y_dense / R, S_dense, "-", color="black", lw=1.5, label="Analytical")
        ax.plot(
            y_c / R,
            S_fem,
            "o",
            mfc="none",
            mec="#1f77b4",
            ms=10,
            mew=1.5,
            label="FEM package (ours)",
        )
        if S_fenics is not None:
            # FEniCSx agrees with the in-repo solver to ~1e-15 relative, so
            # this marker sits inside the open FEM circle above, confirming
            # the two solvers coincide rather than offering a visibly
            # different curve.
            ax.plot(
                y_c / R,
                S_fenics,
                ".",
                color="#f38249ff",
                ms=7,
                mew=1.5,
                zorder=5,
                label="FEniCSx",
            )
        ax.set_xlabel("y / R")
        ax.set_ylabel(f"{label}  [Pa]")
        ax.set_title(f"{label} along x = 0")
        ax.legend(loc="best", fontsize=8)

        # scale off the away-from-load range (both curve and FEM points) so
        # the singularity doesn't flatten the rest; it still renders, just
        # clipped by the axis limits
        lo = min(S_dense[dense_away].min(), S_fem[fem_away].min())
        hi = max(S_dense[dense_away].max(), S_fem[fem_away].max())
        pad = 0.15 * max(hi - lo, abs(hi), 1.0)
        ax.set_ylim(lo - pad, hi + pad)

    # fig.suptitle(
    #     f"Full disk under diametral point load F = {F:g} N, R = {R:g} m "
    #     "(modeled as 1/4 by symmetry)"
    # )
    fig.tight_layout()

    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fem_results")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "analytical_comparison.png")
    fig.savefig(outpath, dpi=150)
    print(f"wrote {outpath}")


if __name__ == "__main__":
    main()
