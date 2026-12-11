"""FEniCSx (dolfinx) solver for the Hertzian contact quarter-disk model.

Solves the same coupled 2D linear-elasticity problem as the
``Hertzian_contact_model.fem`` package on the legacy quad mesh read from
``contact_geometry/*.txt``:

- ux = 0 on the x = 0 edge and uy = 0 on the y = 0 edge (roller supports),
- a point load at the loaded node of ``loads.txt`` scaled by ``--load-scale``
  (default 500 reproduces the legacy ``* 1000 * 0.5`` scaling),
- plane stress (thickness 0.001) or plane strain (thickness from
  ``matprop.txt``), matching ``fem.material.Material``.

Both solvers use the same Q4 Galerkin discretization with (exact) 2x2
Gauss integration, so with ``--compare`` the nodal displacements agree
to near machine precision.

FEniCSx is not pip-installable; run this script inside the official
Docker image with the repository mounted (``--user`` keeps the output
files owned by your user instead of root):

    docker run --rm -v "$(pwd)":/work -w /work \\
        --user "$(id -u):$(id -g)" \\
        --entrypoint python ghcr.io/fenics/dolfinx/lab:v0.10.0 \\
        Hertzian_contact_model/fenicsx_hertzian.py --stress --compare

PNG figures and CSV files are written to ``--outdir``.
"""

import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_LOAD_SCALE = 500.0
STRESS_THICKNESS = 0.001
GEOM_TOL = 1e-9


def parse_args(argv=None):
    """Command-line interface (mirrors the fem package's CLI)."""
    parser = argparse.ArgumentParser(
        description="FEniCSx (dolfinx) solver for the Hertzian contact "
        "quarter-disk model (coupled 2D linear elasticity)"
    )
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--stress", action="store_true", help="plane stress")
    g.add_argument("--strain", action="store_true", help="plane strain")
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument(
        "--data-dir",
        default=os.path.join(here, "contact_geometry"),
        help="directory holding the legacy .txt files (default: the "
        "contact_geometry folder next to this script)",
    )
    parser.add_argument(
        "--load-scale",
        type=float,
        default=DEFAULT_LOAD_SCALE,
        help="factor applied to the loads (default 500 reproduces the "
        "legacy *1000*0.5 scaling)",
    )
    parser.add_argument(
        "--deform-scale",
        type=float,
        default=100.0,
        help="displacement magnification for the deformed-mesh plot "
        "(default: 100)",
    )
    parser.add_argument(
        "--outdir",
        default="fenics_results",
        help="output directory for figures and CSV files "
        "(default: fenics_results)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also solve with the numpy fem package and report differences",
    )
    return parser.parse_args(argv)


def load_data(data_dir):
    """Read the legacy mesh, BC, load, and material files."""
    coord = np.loadtxt(f"{data_dir}/coord.txt", comments=["#", "%"], ndmin=2)
    elemconn = (
        np.loadtxt(
            f"{data_dir}/elemconn.txt", comments=["#", "%"], ndmin=2
        ).astype(np.int64)
        - 1
    )
    bc_code = np.loadtxt(f"{data_dir}/bc_code.txt", comments=["#", "%"], ndmin=2)
    loads = np.loadtxt(f"{data_dir}/loads.txt", comments=["#", "%"], ndmin=2)
    matprop = np.loadtxt(
        f"{data_dir}/matprop.txt", comments=["#", "%"], delimiter=","
    )
    return coord, elemconn, bc_code, loads, matprop


def constitutive(matprop, plane_stress):
    """Return (D, lam, mu, thickness) for the chosen plane state.

    D is the 3x3 constitutive matrix relating engineering strains
    [eps_xx, eps_yy, gamma_xy] to stresses [S11, S22, S12], identical to
    fem.material.Material.D. The Lamé parameters reproduce D through the
    weak form t * (2*mu*eps:eps + lam*div*div).
    """
    E, nu = matprop[2], matprop[1]
    mu = E / (2.0 * (1.0 + nu))
    if plane_stress:
        lam = E * nu / (1.0 - nu**2)
        thickness = STRESS_THICKNESS
        D = (E / (1.0 - nu**2)) * np.array(
            [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]]
        )
    else:
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        thickness = matprop[0]
        D = (E / ((1.0 + nu) * (1.0 - 2.0 * nu))) * np.array(
            [
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
            ]
        )
    return D, lam, mu, thickness


def quad_areas(coord, elemconn):
    """Area of each quadrilateral via the two-triangle shoelace formula."""
    p = coord[elemconn]
    a1 = 0.5 * np.abs(
        p[:, 0, 0] * (p[:, 1, 1] - p[:, 2, 1])
        + p[:, 1, 0] * (p[:, 2, 1] - p[:, 0, 1])
        + p[:, 2, 0] * (p[:, 0, 1] - p[:, 1, 1])
    )
    a2 = 0.5 * np.abs(
        p[:, 0, 0] * (p[:, 2, 1] - p[:, 3, 1])
        + p[:, 2, 0] * (p[:, 3, 1] - p[:, 0, 1])
        + p[:, 3, 0] * (p[:, 0, 1] - p[:, 2, 1])
    )
    return a1 + a2


def map_to_file_nodes(coord, scalar_function):
    """Evaluate a scalar dolfinx Function at the nodes of the legacy mesh.

    Matches each node of coord.txt to the nearest DOF of the collapsed
    scalar space, so results are ordered like the input files regardless
    of dolfinx's internal DOF numbering.
    """
    dof_coords = scalar_function.function_space.tabulate_dof_coordinates()[
        :, :2
    ]
    dist2 = ((dof_coords[:, None, :] - coord[None, :, :]) ** 2).sum(axis=2)
    if dist2.min(axis=0).max() > 1e-12:
        raise RuntimeError("could not match every legacy node to a DOF")
    return np.real(scalar_function.x.array)[dist2.argmin(axis=0)]


def solve_dolfinx(coord, elemconn, bc_code, loads, matprop, plane_stress, load_scale):
    """Solve the coupled 2D elasticity problem with FEniCSx.

    Returns (ux, uy, reactions, fixed_dofs) where ux and uy are ordered
    like the rows of coord.txt, reactions are the constraint forces at
    the fixed DOFs, and fixed_dofs are their indices in the full system.
    """
    import basix
    import dolfinx
    from dolfinx import fem
    from dolfinx.fem.petsc import assemble_matrix, assemble_vector, set_bc
    from dolfinx.mesh import create_mesh
    from mpi4py import MPI
    from petsc4py import PETSc
    import ufl

    print(f"dolfinx version: {dolfinx.__version__}")

    # dolfinx orders quad corner dofs z-like: (0,0), (1,0), (0,1), (1,1)
    # on the reference cell, while the legacy elemconn is counter-
    # clockwise, so the last two nodes of every cell are swapped.
    cells = elemconn[:, [0, 1, 3, 2]]
    coord_element = basix.create_element(
        basix.ElementFamily.P, basix.CellType.quadrilateral, 1
    )
    domain = create_mesh(
        MPI.COMM_WORLD,
        cells.astype(np.int64),
        coord_element,
        coord.astype(np.float64),
    )

    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    _, lam, mu, t = constitutive(matprop, plane_stress)

    def eps(w):
        return ufl.sym(ufl.grad(w))

    # Custom 2x2 Gauss rule identical to the fem package's Quadrature.FULL
    # (points +-1/sqrt(3) mapped from [-1, 1] to the [0, 1] reference
    # cell), so both solvers assemble the same discrete system.
    g = 1.0 / np.sqrt(3.0)
    gauss = ((1.0 - g) / 2.0, (1.0 + g) / 2.0)
    metadata = {
        "quadrature_rule": "custom",
        "quadrature_points": np.array(
            [[xi, eta] for xi in gauss for eta in gauss]
        ),
        "quadrature_weights": np.full(4, 0.25),
    }
    dx = ufl.Measure("dx", domain=domain, metadata=metadata)
    a = (
        2.0 * mu * ufl.inner(eps(u), eps(v)) + lam * ufl.div(u) * ufl.div(v)
    ) * t * dx
    zero = fem.Constant(domain, (0.0, 0.0))
    L = ufl.dot(zero, v) * dx

    def on_x0(x):
        return np.isclose(x[0], 0.0, atol=GEOM_TOL)

    def on_y0(x):
        return np.isclose(x[1], 0.0, atol=GEOM_TOL)

    Vx, _ = V.sub(0).collapse()
    Vy, _ = V.sub(1).collapse()
    dofs_x, _ = fem.locate_dofs_geometrical((V.sub(0), Vx), on_x0)
    dofs_y, _ = fem.locate_dofs_geometrical((V.sub(1), Vy), on_y0)

    n_fix_x = int((bc_code[:, 0] != 0).sum())
    n_fix_y = int((bc_code[:, 1] != 0).sum())
    if len(dofs_x) != n_fix_x or len(dofs_y) != n_fix_y:
        raise RuntimeError(
            f"BC mismatch: dolfinx fixed ({len(dofs_x)}, {len(dofs_y)}) DOFs,"
            f" bc_code.txt has ({n_fix_x}, {n_fix_y})"
        )

    zero_scalar = fem.Constant(domain, PETSc.ScalarType(0.0))
    bcs = [
        fem.dirichletbc(zero_scalar, dofs_x, V.sub(0)),
        fem.dirichletbc(zero_scalar, dofs_y, V.sub(1)),
    ]

    b = assemble_vector(fem.form(L))
    f_full = b.array.copy()
    for node, comp in np.argwhere(np.abs(loads) > 0.0):
        target = coord[int(node)]

        def at_point(x, target=target):
            return np.isclose(x[0], target[0], atol=GEOM_TOL) & np.isclose(
                x[1], target[1], atol=GEOM_TOL
            )

        sub = V.sub(int(comp))
        sub_c, _ = sub.collapse()
        dofs, _ = fem.locate_dofs_geometrical((sub, sub_c), at_point)
        if len(dofs) != 1:
            raise RuntimeError(
                f"expected 1 DOF for the load at node {int(node) + 1},"
                f" found {len(dofs)}"
            )
        f_full[dofs] += loads[int(node), int(comp)] * load_scale
    b.setArray(f_full)
    b.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
    set_bc(b, bcs)

    A = assemble_matrix(fem.form(a), bcs=bcs)
    A.assemble()
    A_full = assemble_matrix(fem.form(a))
    A_full.assemble()

    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.setFromOptions()
    uh = fem.Function(V)
    ksp.solve(b, uh.x.petsc_vec)
    uh.x.scatter_forward()

    ux_f = uh.sub(0).collapse()
    uy_f = uh.sub(1).collapse()
    ux = map_to_file_nodes(coord, ux_f)
    uy = map_to_file_nodes(coord, uy_f)

    r = A_full.createVecLeft()
    A_full.mult(uh.x.petsc_vec, r)
    reactions_full = np.real(r.array) - np.real(f_full)
    fixed_dofs = np.concatenate([dofs_x, dofs_y]).astype(np.int64)
    reactions = reactions_full[fixed_dofs]
    return ux, uy, reactions, fixed_dofs


def element_strains_stresses(coord, elemconn, D, ux, uy):
    """Strains and stresses at the center of each Q4 element.

    For straight-edged Q4 elements the Jacobian is constant, so the
    strain is constant over the element and the center value equals the
    per-element value used by the legacy solver.
    """
    strains = np.zeros((elemconn.shape[0], 3))
    dN = np.array([[-1.0, 1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]]) / 4.0
    for e, nodes in enumerate(elemconn):
        grad = np.linalg.solve(dN @ coord[nodes], dN)
        B = np.zeros((3, 8))
        B[0, 0::2] = grad[0]
        B[1, 1::2] = grad[1]
        B[2, 0::2] = grad[1]
        B[2, 1::2] = grad[0]
        u_e = np.empty(8)
        u_e[0::2] = ux[nodes]
        u_e[1::2] = uy[nodes]
        strains[e] = B @ u_e
    return strains, strains @ D.T


def invariants(S11, S22, S12):
    """In-plane principal stresses and von Mises equivalent stress."""
    center = (S11 + S22) / 2.0
    radius = np.sqrt(((S11 - S22) / 2.0) ** 2 + S12**2)
    von_mises = np.sqrt(S11**2 + S22**2 - S11 * S22 + 3.0 * S12**2)
    return center + radius, center - radius, von_mises


def edge_elements(coord, elemconn, axis, value=0.0):
    """Elements with exactly two nodes on the line coord[:, axis] == value."""
    on_edge = np.where(np.abs(coord[:, axis] - value) < GEOM_TOL)[0]
    return np.where(np.isin(elemconn, on_edge).sum(axis=1) == 2)[0]


def plot_deformed(coord, elemconn, ux, uy, scale, path):
    plt.figure()
    for nodes in elemconn:
        x, y = coord[nodes, 0], coord[nodes, 1]
        plt.plot(np.append(x, x[0]), np.append(y, y[0]), "k--")
        plt.plot(
            np.append(x + scale * ux[nodes], x[0] + scale * ux[nodes][0]),
            np.append(y + scale * uy[nodes], y[0] + scale * uy[nodes][0]),
            "r-",
        )
    plt.title(f"Undeformed (dashed) and deformed mesh, {scale:g}x scale")
    plt.axis("equal")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_edge_stress(coord, elemconn, S11, S22, edge, path):
    """S11/S22 through the elements touching the x=0 or y=0 edge."""
    axis = 0 if edge == "x=0" else 1
    elements = edge_elements(coord, elemconn, axis)
    pos = coord[elemconn[elements]].mean(axis=1)[:, axis]
    plt.figure()
    plt.plot(pos, S11[elements], "r*--", label="S11")
    plt.plot(pos, S22[elements], "b*--", label="S22")
    plt.xlabel("y" if edge == "x=0" else "x")
    plt.ylabel("Stress")
    plt.legend()
    plt.title(f"Stress distribution at {edge}")
    plt.savefig(path, dpi=150)
    plt.close()


def plot_reactions(fixed_dofs, reactions, path):
    plt.figure()
    plt.plot(fixed_dofs, reactions, "b*:")
    plt.xlabel("DOF index")
    plt.ylabel("Reaction force")
    plt.title("Reaction forces at fixed DOFs")
    plt.savefig(path, dpi=150)
    plt.close()


def save_csv(outdir, coord, ux, uy, S11, S22, S12, s_max, s_min, von_mises):
    with open(f"{outdir}/displacements.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node", "x", "y", "ux", "uy"])
        for i in range(coord.shape[0]):
            writer.writerow([i + 1, *coord[i], ux[i], uy[i]])
    with open(f"{outdir}/stresses.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["element", "S11", "S22", "S12", "s_max", "s_min", "von_mises"]
        )
        for e in range(S11.shape[0]):
            writer.writerow(
                [e + 1, S11[e], S22[e], S12[e], s_max[e], s_min[e], von_mises[e]]
            )


def run_compare(data_dir, plane_stress, load_scale, ux, uy, von_mises):
    """Solve the same problem with the numpy fem package and compare.

    Both solvers discretize identically (Q4 elements, exact
    quadrature), so differences should be at solver-tolerance level.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fem import (
        BoundaryConditions,
        Material,
        Mesh,
        PlaneState,
        assemble,
        element_stresses,
        solve as np_solve,
    )

    state = PlaneState.STRESS if plane_stress else PlaneState.STRAIN
    mesh = Mesh.from_files(data_dir)
    bc = BoundaryConditions.from_files(data_dir)
    material = Material.from_matprop_file(f"{data_dir}/matprop.txt", state)
    solution = np_solve(assemble(mesh, material), bc, load_scale=load_scale)
    print(
        "fem package: max nodal displacement "
        f"{np.max(np.hypot(solution.ux, solution.uy)):.6g}, total reaction "
        f"{solution.total_reaction:.6g}"
    )

    dux = np.abs(solution.ux - ux).max()
    duy = np.abs(solution.uy - uy).max()
    umax = max(np.abs(solution.u).max(), 1e-30)
    print(
        f"compare: max |d ux| = {dux:.3e}, max |d uy| = {duy:.3e} (relative "
        f"{max(dux, duy) / umax:.3e})"
    )

    results = element_stresses(mesh, material, solution.u_flat)
    dv = np.abs(results.von_mises - von_mises).max()
    smax = max(np.abs(results.von_mises).max(), 1e-30)
    print(f"compare: max |d von Mises| = {dv:.3e} (relative {dv / smax:.3e})")


def main(argv=None):
    args = parse_args(argv)
    coord, elemconn, bc_code, loads, matprop = load_data(args.data_dir)

    areas = quad_areas(coord, elemconn)
    print(
        f"Mesh: {coord.shape[0]} nodes, {elemconn.shape[0]} elements, total "
        f"area {areas.sum():.6f} (quarter disk pi/4 = {np.pi / 4:.6f})"
    )
    if areas.min() <= 0.0:
        raise RuntimeError("mesh contains a degenerate element")

    plane_stress = args.stress
    D, _, _, thickness = constitutive(matprop, plane_stress)
    state = "plane stress" if plane_stress else "plane strain"
    print(f"Plane state: {state}, thickness: {thickness:.6g}")
    print(f"Material: E = {matprop[2]:.6g}, nu = {matprop[1]:.6g}")
    print(f"Load scale: {args.load_scale}")

    ux, uy, reactions, fixed_dofs = solve_dolfinx(
        coord, elemconn, bc_code, loads, matprop, plane_stress, args.load_scale
    )

    strains, stresses = element_strains_stresses(coord, elemconn, D, ux, uy)
    S11, S22, S12 = stresses[:, 0], stresses[:, 1], stresses[:, 2]
    s_max, s_min, von_mises = invariants(S11, S22, S12)

    print(f"Max nodal displacement: {np.max(np.hypot(ux, uy)):.6g}")
    print(f"Total reaction force: {reactions.sum():.6g}")
    print(f"Max von Mises stress: {von_mises.max():.6g}")

    os.makedirs(args.outdir, exist_ok=True)
    save_csv(args.outdir, coord, ux, uy, S11, S22, S12, s_max, s_min, von_mises)
    plot_deformed(
        coord, elemconn, ux, uy, args.deform_scale, f"{args.outdir}/deformed.png"
    )
    plot_edge_stress(
        coord, elemconn, S11, S22, "x=0", f"{args.outdir}/stress_x0.png"
    )
    plot_edge_stress(
        coord, elemconn, S11, S22, "y=0", f"{args.outdir}/stress_y0.png"
    )
    plot_reactions(fixed_dofs, reactions, f"{args.outdir}/reactions.png")
    print(f"Figures and CSV files written to {args.outdir}/")

    if args.compare:
        run_compare(args.data_dir, plane_stress, args.load_scale, ux, uy, von_mises)


if __name__ == "__main__":
    main()
