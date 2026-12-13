"""Hertzian contact: effect of plane state and integration rule.

Solves the legacy quarter-disk mesh four ways (plane stress / plane strain x
full / reduced integration) and compares the peak displacement and von Mises
stress. Reduced integration under-integrates the Q4 element, which makes the
model softer (larger displacements) and can introduce hourglass modes.

    python examples/02_hertzian_options.py [--save DIR]
"""

from _common import LEGACY_MESH_DIR, finish, make_parser, use_headless_backend_if_saving

args = make_parser(__doc__).parse_args()
use_headless_backend_if_saving(args.save)

import matplotlib.pyplot as plt
import numpy as np

from Hertzian_contact_model.fem import (
    BoundaryConditions, Material, Mesh, PlaneState, Quadrature,
    assemble, element_stresses, solve,
)

mesh = Mesh.from_files(LEGACY_MESH_DIR)
bc = BoundaryConditions.from_files(LEGACY_MESH_DIR)

labels, max_u, max_vm = [], [], []
print(f"{'case':<26}{'max |u|':>14}{'max von Mises':>16}")
for state in (PlaneState.STRESS, PlaneState.STRAIN):
    material = Material.from_matprop_file(LEGACY_MESH_DIR / "matprop.txt", state)
    for rule in (Quadrature.FULL, Quadrature.REDUCED):
        sol = solve(assemble(mesh, material, rule), bc, load_scale=500.0)
        st = element_stresses(mesh, material, sol.u_flat)
        label = f"{state.name.lower()}, {rule.name.lower()}"
        u, vm = np.max(np.hypot(sol.ux, sol.uy)), np.max(st.von_mises)
        print(f"{label:<26}{u:>14.4e}{vm:>16.4e}")
        labels.append(label); max_u.append(u); max_vm.append(vm)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, vals, name in zip(axes, (max_u, max_vm), ("max |u|", "max von Mises stress")):
    ax.bar(range(4), vals, color="tab:blue")
    ax.set_xticks(range(4), labels, rotation=25, ha="right")
    ax.set_title(name)
fig.tight_layout()
finish({"hertz_options": fig}, args.save)
