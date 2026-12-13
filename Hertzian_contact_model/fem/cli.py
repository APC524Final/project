"""Command-line interface for the 2D Q4 elasticity solver."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from . import plotting, postprocess
from .assembly import assemble
from .boundary import BoundaryConditions
from .element import Quadrature
from .material import Material, PlaneState
from .mesh import Mesh
from .solver import DEFAULT_LOAD_SCALE, solve


def parse_args(argv=None):
    """Parse command-line options for the 2D Q4 elasticity solver.

    Exactly one plane state (--stress or --strain) and one integration rule
    (--reduced or --full) must be selected.

    Args:
        argv (list[str] | None): Argument strings excluding the program name.
            If None, read the arguments from sys.argv[1:].

    Returns:
        argparse.Namespace: Parsed solver, mesh, and plotting options.
    """
    
    parser = argparse.ArgumentParser(
        description="2D Q4 finite element solver for elasticity"
    )
    g1 = parser.add_mutually_exclusive_group(required=True)
    g1.add_argument("--stress", action="store_true", help="plane stress")
    g1.add_argument("--strain", action="store_true", help="plane strain")
    g2 = parser.add_mutually_exclusive_group(required=True)
    g2.add_argument("--reduced", action="store_true", help="reduced integration")
    g2.add_argument("--full", action="store_true", help="full 2x2 integration")
    parser.add_argument(
        "--mesh",
        choices=["file", "rect", "disk"],
        default="file",
        help="mesh source: legacy text files or a programmatic builder (default: file)",
    )
    parser.add_argument(
        "--data-dir", default=".", help="directory holding the legacy .txt files (default: .)"
    )
    parser.add_argument(
        "--load-scale",
        type=float,
        default=DEFAULT_LOAD_SCALE,
        help="factor applied to the loads (default 500 reproduces the "
        f"legacy *1000*0.5 scaling; use 1 for physical loads), default: {DEFAULT_LOAD_SCALE}",
    )
    parser.add_argument("--deform-scale", type=float, default=100.0)
    parser.add_argument(
        "--outdir",
        default=None,
        help="write the result plots as PNG files to this directory "
        "instead of showing them interactively",
    )
    parser.add_argument(
        "--workers", type=int, default=1, metavar="N",
        help="number of assembly worker processes (default: 1, serial)",
    )
    rect = parser.add_argument_group("rect mesh options")
    rect.add_argument("--a", type=float, default=1.0)
    rect.add_argument("--b", type=float, default=1.0)
    rect.add_argument("--nx", type=int, default=8)
    rect.add_argument("--ny", type=int, default=4)
    disk = parser.add_argument_group("disk mesh options")
    disk.add_argument("--r", type=float, default=1.0)
    disk.add_argument("--nr", type=int, default=4)
    disk.add_argument("--ntheta", type=int, default=8)
    return parser.parse_args(argv)


def build_mesh_and_bc(args):
    """Load or generate a mesh and its boundary conditions.

    Args:
        args (argparse.Namespace): Options from parse_args. File meshes use
            data_dir for both the mesh and the boundary conditions. Generated
            rectangles and disks use roller supports with a point load at
            (0, b) and (0, r), respectively.

    Returns:
        tuple[Mesh, BoundaryConditions]: The mesh and its boundary conditions.
    """
    if args.mesh == "file":
        mesh = Mesh.from_files(args.data_dir)
        bc = BoundaryConditions.from_files(args.data_dir)
    elif args.mesh == "rect":
        mesh = Mesh.rect(args.a, args.b, args.nx, args.ny)
        bc = BoundaryConditions.roller_point_load(mesh, (0.0, args.b))
    else:
        mesh = Mesh.disk(args.r, args.nr, args.ntheta)
        bc = BoundaryConditions.roller_point_load(mesh, (0.0, args.r))
    return mesh, bc


def run(args):
    """Solve the configured elasticity problem and report the results.

    Read material properties from matprop.txt in the data directory for every
    mesh type. Assemble and solve the system, compute element stresses, and
    print summary statistics. Save plots as PNG files if an output directory
    is specified; otherwise, display them interactively.

    Args:
        args (argparse.Namespace): Solver configuration from parse_args.

    Returns:
        tuple: The mesh, material, displacement and reaction solution, and
            element stress results, in that order.
    """
    plane_state = PlaneState.STRESS if args.stress else PlaneState.STRAIN
    quadrature = Quadrature.REDUCED if args.reduced else Quadrature.FULL

    mesh, bc = build_mesh_and_bc(args)
    material = Material.from_matprop_file(
        f"{args.data_dir}/matprop.txt", plane_state
    )

    print(f"Mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements ({args.mesh})")
    print(f"Plane state: {plane_state.name}, quadrature: {quadrature.name}")
    print(f"Load scale: {args.load_scale}")
    print("Material stiffness matrix D:")
    print(material.D)

    K = assemble(mesh, material, quadrature, workers=args.workers)
    solution = solve(K, bc, load_scale=args.load_scale)

    max_disp = np.max(np.hypot(solution.ux, solution.uy))
    print(f"Max nodal displacement: {max_disp:.6g}")
    print(f"Total reaction force: {solution.total_reaction:.6g}")

    stresses = postprocess.element_stresses(mesh, material, solution.u_flat)
    print(f"Max von Mises stress: {np.max(stresses.von_mises):.6g}")

    figures = [
        (plotting.plot_reactions(solution, "x"), "reactions_x.png"),
        (plotting.plot_reactions(solution, "y"), "reactions_y.png"),
        (
            plotting.plot_deformed_mesh(mesh, solution, scale=args.deform_scale),
            "deformed.png",
        ),
        (plotting.plot_edge_stress(mesh, stresses, edge="x=0"), "stress_x0.png"),
        (plotting.plot_edge_stress(mesh, stresses, edge="y=0"), "stress_y0.png"),
    ]
    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        for fig, name in figures:
            fig.savefig(os.path.join(args.outdir, name), dpi=150)
            plt.close(fig)
        print(f"Result plots written to {args.outdir}/")
    else:
        plotting.attach_quit_handler()
        plotting.show()
    return mesh, material, solution, stresses


def main(argv=None):
    """Parse command-line arguments and run the elasticity solver.

    Args:
        argv (list[str] | None): Argument strings excluding the program name.
            If None, use the arguments supplied on the command line.
    """
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
