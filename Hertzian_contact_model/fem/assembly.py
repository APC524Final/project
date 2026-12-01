"""Global stiffness assembly for the interleaved 2-DOF-per-node system."""

import numpy as np

from .element import Q4Element, Quadrature
from .material import Material
from .mesh import Mesh


def assemble(mesh, material, quadrature=Quadrature.FULL):
    """Assemble the global stiffness matrix.

    Parameters
    ----------
    mesh : Mesh
    material : Material (its 3x3 constitutive matrix and thickness are used)
    quadrature : Quadrature.FULL or Quadrature.REDUCED

    Returns
    -------
    (2*n_nodes, 2*n_nodes) symmetric positive-(semi)definite matrix with
    DOFs interleaved as [x0, y0, x1, y1, ...].
    """
    n_dof = 2 * mesh.n_nodes
    K = np.zeros((n_dof, n_dof))
    D = material.D
    for nodes in mesh.elemconn:
        element = Q4Element(mesh.coords[nodes])
        k_e = element.stiffness(D, material.thickness, quadrature)
        dofs = Q4Element.dof_map(nodes)
        rows = np.repeat(dofs, Q4Element.N_DOF)
        cols = np.tile(dofs, Q4Element.N_DOF)
        np.add.at(K, (rows, cols), k_e.ravel())
    return K
