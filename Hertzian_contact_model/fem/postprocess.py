"""Post-processing: element strains, stresses, and invariants."""

import numpy as np

from .element import Q4Element
from .material import Material
from .mesh import Mesh
from .results import StressResults


def element_strains(mesh, u_flat):
    """Engineering strains at each element center.

    Evaluates [eps_xx, eps_yy, gamma_xy] at the element center
    (xi = eta = 0) of every Q4 element using the strain-displacement
    matrix B.

    Parameters
    ----------
    mesh : Mesh
        Quadrilateral mesh with ``coords`` of shape (n_nodes, 2) and
        ``elemconn`` of shape (n_elements, 4), 0-based.
    u_flat : (2*n_nodes,) array_like
        Interleaved nodal displacements [ux0, uy0, ux1, uy1, ...],
        e.g. :attr:`Solution.u_flat
        <Hertzian_contact_model.fem.results.Solution.u_flat>`.

    Returns
    -------
    strains : (n_elements, 3) ndarray
        One row [eps_xx, eps_yy, gamma_xy] per element, ordered like
        ``mesh.elemconn``.

    Raises
    ------
    IndexError
        If ``u_flat`` is shorter than ``2 * mesh.n_nodes``.
    numpy.linalg.LinAlgError
        If an element is degenerate (zero area), because inverting its
        Jacobian fails.

    See Also
    --------
    element_stresses : Turn these strains into stresses and invariants.
    """
    strains = np.zeros((mesh.n_elements, 3))
    for e, nodes in enumerate(mesh.elemconn):
        element = Q4Element(mesh.coords[nodes])
        u_e = u_flat[Q4Element.dof_map(nodes)]
        strains[e] = element.B(0.0, 0.0) @ u_e
    return strains


def element_stresses(mesh, material, u_flat):
    """Strains, stresses, and invariants at each element center.

    Computes the strains with :func:`element_strains`, maps them to
    stresses through the material's constitutive matrix, and derives
    the in-plane principal stresses (Mohr's circle) and von Mises
    equivalent stress.

    Parameters
    ----------
    mesh : Mesh
        Quadrilateral mesh (see :func:`element_strains`).
    material : Material
        Linear isotropic material; its plane state (stress or strain)
        selects the constitutive matrix ``material.D``.
    u_flat : (2*n_nodes,) array_like
        Interleaved nodal displacements (see :func:`element_strains`).

    Returns
    -------
    StressResults
        Dataclass with per-element arrays ``eps_xx``, ``eps_yy``,
        ``gamma_xy``, ``S11``, ``S22``, ``S12``, ``s_max``, ``s_min``,
        and ``von_mises``, each of shape (n_elements,).

    Raises
    ------
    IndexError
        If ``u_flat`` is shorter than ``2 * mesh.n_nodes``.
    numpy.linalg.LinAlgError
        If an element is degenerate (zero area).

    Examples
    --------
    Solve a one-element patch and post-process it:

    >>> from Hertzian_contact_model.fem import (
    ...     BoundaryConditions, Material, Mesh, PlaneState,
    ...     assemble, element_stresses, solve)
    >>> mesh = Mesh.rect(1.0, 1.0, 1, 1)
    >>> material = Material(E=1000.0, nu=0.0, plane_state=PlaneState.STRESS)
    >>> bc = BoundaryConditions.none(mesh.n_nodes)
    >>> bc.fix_node(0)
    >>> bc.fix_node(1)
    >>> bc.point_load(2, fy=-100.0)
    >>> solution = solve(assemble(mesh, material), bc, load_scale=1.0)
    >>> results = element_stresses(mesh, material, solution.u_flat)
    >>> results.von_mises.shape
    (1,)

    See Also
    --------
    solve : Produces the ``u_flat`` consumed here.
    """
    strains = element_strains(mesh, u_flat)
    stresses = strains @ material.D.T

    s0, s1, s2 = stresses[:, 0], stresses[:, 1], stresses[:, 2]
    center = (s0 + s1) / 2
    radius = np.sqrt(((s0 - s1) / 2) ** 2 + s2**2)
    von_mises = np.sqrt(s0**2 + s1**2 - s0 * s1 + 3 * s2**2)

    return StressResults(
        eps_xx=strains[:, 0],
        eps_yy=strains[:, 1],
        gamma_xy=strains[:, 2],
        S11=s0,
        S22=s1,
        S12=s2,
        s_max=center + radius,
        s_min=center - radius,
        von_mises=von_mises,
    )


def principal_stresses(S11, S22, S12):
    """Maximum and minimum in-plane principal stresses (Mohr's circle).

    Parameters
    ----------
    S11, S22, S12 : float or ndarray
        In-plane stress components, where ``S12`` is the tensor shear
        component.

    Returns
    -------
    s_max, s_min : float or ndarray
        Principal stresses ``center + radius`` and ``center - radius``
        with ``center = (S11 + S22) / 2`` and
        ``radius = sqrt(((S11 - S22) / 2)**2 + S12**2)``.

    Examples
    --------
    Uniaxial tension returns the applied stress and zero:

    >>> s_max, s_min = principal_stresses(1.0, 0.0, 0.0)
    >>> float(s_max), float(s_min)
    (1.0, 0.0)
    """
    center = (S11 + S22) / 2
    radius = np.sqrt(((S11 - S22) / 2) ** 2 + S12**2)
    return center + radius, center - radius


def von_mises_stress(S11, S22, S12):
    """In-plane von Mises equivalent stress.

    Computes ``sqrt(S11**2 + S22**2 - S11*S22 + 3*S12**2)``, which is
    real for any real stress state.

    Parameters
    ----------
    S11, S22, S12 : float or ndarray
        In-plane stress components.

    Returns
    -------
    float or ndarray
        Equivalent stress, with the broadcast shape of the inputs.

    Examples
    --------
    Under uniaxial tension the equivalent stress equals the applied
    stress, and under pure shear it is sqrt(3) * tau:

    >>> float(von_mises_stress(1.0, 0.0, 0.0))
    1.0
    >>> float(von_mises_stress(0.0, 0.0, 1.0))
    1.7320508075688772
    """
    return np.sqrt(S11**2 + S22**2 - S11 * S22 + 3 * S12**2)
