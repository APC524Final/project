"""Hertzian contact: solve the quarter-disk problem and plot the results.

Reads the legacy mesh in Hertzian_contact_model/contact_geometry, assembles the
Q4 stiffness matrix (plane stress, full 2x2 integration), solves for the
displacements, recovers element stresses and plots them.

    python examples/01_hertzian_contact.py            # open windows
    python examples/01_hertzian_contact.py --save out # write PNGs instead
"""

from _common import LEGACY_MESH_DIR, finish, make_parser, use_headless_backend_if_saving

args = make_parser(__doc__).parse_args()
use_headless_backend_if_saving(args.save)

import numpy as np

from Hertzian_contact_model.fem import (
    BoundaryConditions, Material, Mesh, PlaneState, Quadrature,
    assemble, element_stresses, solve,
)
from Hertzian_contact_model.fem import plotting

mesh = Mesh.from_files(LEGACY_MESH_DIR)
bc = BoundaryConditions.from_files(LEGACY_MESH_DIR)
material = Material.from_matprop_file(LEGACY_MESH_DIR / "matprop.txt", PlaneState.STRESS)

K = assemble(mesh, material, Quadrature.FULL)
solution = solve(K, bc)                      # default load scale reproduces the legacy loads
stresses = element_stresses(mesh, material, solution.u_flat)

print(f"mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements")
print(f"max |u|           = {np.max(np.hypot(solution.ux, solution.uy)):.4e}")
print(f"total reaction    = {solution.total_reaction:.4e}")
print(f"max von Mises     = {np.max(stresses.von_mises):.4e}")

figs = {
    "hertz_deformed": plotting.plot_deformed_mesh(mesh, solution, scale=100.0),
    "hertz_reactions_y": plotting.plot_reactions(solution, "y"),
    "hertz_stress_x0": plotting.plot_edge_stress(mesh, stresses, edge="x=0"),
    "hertz_stress_y0": plotting.plot_edge_stress(mesh, stresses, edge="y=0"),
}
finish(figs, args.save)
