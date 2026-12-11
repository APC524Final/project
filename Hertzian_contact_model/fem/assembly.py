"""Global stiffness assembly for the interleaved 2-DOF-per-node system."""

import numpy as np

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from .element import Q4Element, Quadrature
from .material import Material
from .mesh import Mesh


def _assemble_serial(mesh, material, quadrature=Quadrature.FULL):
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


def _stiffness_block(element_coords, *, D, thickness, quadrature):
    """Compute element matrices for one contiguous block, in input order."""
    nd = Q4Element.N_DOF
    matrices = np.empty((len(element_coords), nd, nd))
    for i, coords in enumerate(element_coords):
        matrices[i] = Q4Element(coords).stiffness(D, thickness, quadrature)
    return matrices


def assemble(mesh, material, quadrature=Quadrature.FULL, *, workers=1, pool=None):
    """Assemble dense K. workers=1 uses the original serial implementation.

    With workers > 1, `pool` may be a caller-owned ProcessPoolExecutor.
    If omitted, this call creates and closes its own pool.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")

    ne = mesh.n_elements
    if workers == 1 or ne < 2:
        return _assemble_serial(mesh, material, quadrature)

    workers = min(workers, ne)
    if pool is None:
        with ProcessPoolExecutor(max_workers=workers) as owned_pool:
            return assemble(
                mesh, material, quadrature, workers=workers, pool=owned_pool
            )

    # Batch elements: one process task per element would make IPC expensive.
    block_size = (ne + 4 * workers - 1) // (4 * workers)
    blocks = [
        mesh.elemconn[start : start + block_size]
        for start in range(0, ne, block_size)
    ]
    kernel = partial(
        _stiffness_block,
        D=material.D,
        thickness=material.thickness,
        quadrature=quadrature,
    )

    ndof = 2 * mesh.n_nodes
    K = np.zeros((ndof, ndof))
    nd = Q4Element.N_DOF

    # Send only the coordinates needed for each block, never the global K.
    # map yields results in input order, not worker completion order.
    results = pool.map(kernel, (mesh.coords[nodes] for nodes in blocks))
    for nodes, matrices in zip(blocks, results):
        dofs = (2 * nodes[:, :, None] + np.arange(2)).reshape(-1, nd)
        # Broadcast to (block_length, 8, 8). add.at, unlike advanced
        # indexing with +=, accumulates repeated indices correctly.
        np.add.at(K, (dofs[:, :, None], dofs[:, None, :]), matrices)

    return K
