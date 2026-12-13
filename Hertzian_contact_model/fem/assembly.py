"""Global stiffness assembly for the interleaved 2-DOF-per-node system."""

import numpy as np

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from .element import Q4Element, Quadrature
from .material import Material
from .mesh import Mesh


def _stiffness_block(element_coords, *, D, thickness, quadrature):
    """Compute element matrices for one contiguous block, in input order."""
    nd = Q4Element.N_DOF
    matrices = np.empty((len(element_coords), nd, nd))
    for i, coords in enumerate(element_coords):
        matrices[i] = Q4Element(coords).stiffness(D, thickness, quadrature)
    return matrices


def assemble(mesh, material, quadrature=Quadrature.FULL, *, workers=1, pool=None):
    """Assemble the global stiffness matrix K (dense, interleaved DOFs).

    Serial and parallel runs follow the same path: elements are split into
    blocks, each block's element matrices are computed by
    ``_stiffness_block``, and the blocks are scattered into K in order. The
    only difference is where the blocks run: in this process when
    ``workers == 1``, otherwise on a process pool.

    Parameters
    ----------
    mesh : Mesh
    material : Material
    quadrature : Quadrature.FULL or Quadrature.REDUCED
    workers : int
        Number of worker processes (at least 1). 1 computes the blocks in
        the calling process.
    pool : concurrent.futures.ProcessPoolExecutor, optional
        Caller-owned pool, used when ``workers > 1``. If omitted, this call
        creates and closes its own pool.

    Returns
    -------
    (2*n_nodes, 2*n_nodes) symmetric positive-(semi)definite matrix with
    DOFs interleaved as [x0, y0, x1, y1, ...].
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")

    ne = mesh.n_elements
    workers = max(1, min(workers, ne))
    if workers > 1 and pool is None:
        with ProcessPoolExecutor(max_workers=workers) as owned_pool:
            return assemble(
                mesh, material, quadrature, workers=workers, pool=owned_pool
            )

    # Batch elements: one process task per element would make IPC expensive.
    block_size = max(1, (ne + 4 * workers - 1) // (4 * workers))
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
    block_coords = (mesh.coords[nodes] for nodes in blocks)
    run = pool.map if workers > 1 else map
    results = run(kernel, block_coords)
    for nodes, matrices in zip(blocks, results):
        dofs = (2 * nodes[:, :, None] + np.arange(2)).reshape(-1, nd)
        # Broadcast to (block_length, 8, 8). add.at, unlike advanced
        # indexing with +=, accumulates repeated indices correctly.
        np.add.at(K, (dofs[:, :, None], dofs[:, None, :]), matrices)

    return K
