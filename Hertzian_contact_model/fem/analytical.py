"""Closed-form stresses for a disk compressed by two diametral point loads.

Classical elasticity solution (Timoshenko & Goodier, *Theory of Elasticity*,
3rd ed., Art. 135): a disk of radius ``R`` and thickness ``t`` is compressed
by two equal, opposite, concentrated forces of magnitude ``F`` applied at
the ends of a diameter. It is obtained by superposing two Flamant
(point-load-on-a-half-plane) fields, one centered at each load point, plus a
uniform equibiaxial term that cancels the residual traction the two Flamant
fields leave on the actual circular boundary.

This is the exact problem the Hertzian quarter-disk FEM model represents:
symmetry about ``x=0`` and ``y=0`` reduces the full disk to one quadrant, so
the nodal force applied at ``(0, R)`` in the FEM model is half of ``F``
(see :func:`quarter_model_total_load`).
"""

import numpy as np


def disk_point_load_stress(x, y, R, F, t):
    """In-plane stresses at (x, y) for a disk under diametral point loads.

    Parameters
    ----------
    x, y : float or ndarray
        Position relative to the disk center. The load points are at
        ``(0, R)`` and ``(0, -R)``.
    R : float
        Disk radius.
    F : float
        Magnitude of each diametral point load (the full load on the
        physical disk, not the half-load a symmetry-reduced FEM model
        applies -- see :func:`quarter_model_total_load`).
    t : float
        Thickness.

    Returns
    -------
    sigma_x, sigma_y, tau_xy : float or ndarray
        In-plane stress components, broadcasting over ``x``, ``y``.

    Examples
    --------
    At the disk center the classical Brazilian-test ratio holds: a
    tensile ``sigma_x`` and a compressive ``sigma_y`` three times as large.

    >>> sx, sy, txy = disk_point_load_stress(0.0, 0.0, R=1.0, F=1000.0, t=1.0)
    >>> round(float(sx), 6), round(float(sy / sx), 6), round(float(txy), 6)
    (318.309886, -3.0, 0.0)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    D = 2.0 * R

    r1_sq = x**2 + (y - R) ** 2
    r2_sq = x**2 + (y + R) ** 2
    r1_4 = r1_sq**2
    r2_4 = r2_sq**2

    c = 2.0 * F / (np.pi * t)
    sigma_x = c * (x**2 * (y - R) / r1_4 - x**2 * (y + R) / r2_4 + 1.0 / D)
    sigma_y = c * ((y - R) ** 3 / r1_4 - (y + R) ** 3 / r2_4 + 1.0 / D)
    tau_xy = c * (x * (y - R) ** 2 / r1_4 - x * (y + R) ** 2 / r2_4)
    return sigma_x, sigma_y, tau_xy


def quarter_model_total_load(load_value, load_scale):
    """Full diametral load ``F`` for a quarter-disk FEM model's nodal load.

    The quarter model's point load sits exactly on the ``x=0`` symmetry
    cut, so its nodal force (``load_value * load_scale``) is only half of
    the load on the physical disk.

    Examples
    --------
    >>> quarter_model_total_load(load_value=-1.0, load_scale=500.0)
    1000.0
    """
    return 2.0 * abs(load_value * load_scale)
