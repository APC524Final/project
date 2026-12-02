import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

USE_MESH_FILE = True
# MESH = {"type": "rect", "a": 1.0, "b": 1.0, "nx": 8, "ny": 4}
# MESH = {"type": "disk", "r": 1.0, "nr": 4, "ntheta": 8}


def create_rect_mesh(a, b, nx, ny):
    xs = np.linspace(0.0, a, nx + 1)
    ys = np.linspace(0.0, b, ny + 1)
    coord = np.array([[x, y] for y in ys for x in xs])
    elemconn = np.zeros((nx * ny, 4), dtype=int)
    e = 0
    for j in range(ny):
        for i in range(nx):
            n1 = j * (nx + 1) + i + 1
            elemconn[e] = [n1, n1 + 1, n1 + nx + 2, n1 + nx + 1]
            e += 1
    return coord, elemconn


def create_disk_mesh(r, nr, ntheta):
    coord = [[0.0, 0.0]]
    for k in range(1, nr + 1):
        rk = r * k / nr
        for l in range(ntheta + 1):
            theta = np.pi / 2 * l / ntheta
            coord.append([rk * np.cos(theta), rk * np.sin(theta)])
    coord = np.array(coord)

    def node(k, l):
        return (k - 1) * (ntheta + 1) + l + 2

    elemconn = []
    for l in range(ntheta):
        elemconn.append([1, 1, node(1, l), node(1, l + 1)])
    for k in range(1, nr):
        for l in range(ntheta):
            elemconn.append(
                [node(k, l), node(k + 1, l), node(k + 1, l + 1), node(k, l + 1)]
            )
    return coord, np.array(elemconn, dtype=int)


def create_mesh(MESH):
    if MESH["type"] == "rect":
        coord, elemconn = create_rect_mesh(
            MESH["a"], MESH["b"], MESH["nx"], MESH["ny"]
        )
        load_pos = (0.0, MESH["b"])
    elif MESH["type"] == "disk":
        coord, elemconn = create_disk_mesh(
            MESH["r"], MESH["nr"], MESH["ntheta"]
        )
        load_pos = (0.0, MESH["r"])
    else:
        raise ValueError(f"Unknown mesh type: {MESH['type']}")

    # x fixed on x=0 edge, y fixed on y=0 edge (origin gets both)
    bc_code = np.zeros((coord.shape[0], 2))
    bc_code[abs(coord[:, 0]) < 1e-9, 0] = 1
    bc_code[abs(coord[:, 1]) < 1e-9, 1] = 1

    # Point load at the corner node, which gets x fixed / y free
    # (same treatment as node 10 in the original data files)
    loads = np.zeros((coord.shape[0], 2))
    load_node = int(
        np.argmin(np.sum((coord - np.asarray(load_pos)) ** 2, axis=1))
    )
    loads[load_node, 1] = -1.0
    bc_code[load_node] = [1.0, 0.0]

    return coord, elemconn, bc_code, loads


def elasticity(matprop, planechoice):
    n = matprop[1]
    E = matprop[2]
    if planechoice == 1:  # plane stress
        Mod = (E / (1 - n**2)) * np.array(
            [[1, n, 0], [n, 1, 0], [0, 0, (1 - n) / 2]]
        )
    else:  # plane strain
        Mod = (E / ((1 + n) * (1 - 2 * n))) * np.array(
            [[1 - n, n, 0], [n, 1 - n, 0], [0, 0, 1 - 2 * n]]
        )
    return Mod

# define shape function derivatives for a 4-node quadrilateral element
def shape_derivs(xi, eta):
    dNxi = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
    dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
    return dNxi, dNeta


def b_matrix(xi, eta, coord_ele):
    dNxi, dNeta = shape_derivs(xi, eta)
    Jmat = (
        0.25
        * np.array(
            [
                [-1 + eta, 1 - eta, 1 + eta, -1 - eta],
                [-1 + xi, -1 - xi, 1 + xi, 1 - xi],
            ]
        )
        @ coord_ele
    )
    invJ = np.linalg.inv(Jmat)
    alpha = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 1, 0]])
    beta = np.block([[invJ, np.zeros((2, 2))], [np.zeros((2, 2)), invJ]])
    gamma = np.zeros((4, 8))
    for k in range(4):
        gamma[0, 2 * k] = dNxi[k]
        gamma[1, 2 * k] = dNeta[k]
        gamma[2, 2 * k + 1] = dNxi[k]
        gamma[3, 2 * k + 1] = dNeta[k]
    return alpha @ beta @ gamma, Jmat


def gaussint(coord_ele, Mod, t, intchoice):
    def func(xi, eta):
        B, Jmat = b_matrix(xi, eta, coord_ele)
        return B.T @ Mod @ B * np.linalg.det(Jmat)

    if intchoice == 2:  # full order, 2x2 points
        g = 1 / np.sqrt(3)
        k = np.zeros((8, 8))
        for xi in (g, -g):
            for eta in (g, -g):
                k = k + func(xi, eta)
        return k * t
    else:  # reduced order, single point (w = 2 * 2 = 4)
        return 4 * t * func(0.0, 0.0)


def _element_precompute(task):
    """Compute the center strain-displacement matrix and stiffness of one Q4 element.

    Parameters
    ----------
    task : tuple
        ``(coord_ele, Mod, thickness, intchoice)``. ``coord_ele`` contains
        the four (x, y) coordinates in local node order, with shape (4, 2).
        ``Mod`` is the (3, 3) constitutive matrix, and ``thickness`` is the
        scalar element thickness. An ``intchoice`` of 2 selects 2-by-2 Gauss
        integration; any other integer selects one-point integration.

    Returns
    -------
    B0 : numpy.ndarray, shape (3, 8)
        Strain-displacement matrix at the natural coordinates (0, 0).
        Columns correspond to interleaved x and y degrees of freedom.
    ke : numpy.ndarray, shape (8, 8)
        Thickness-scaled element stiffness matrix in the same DOF order.

    Raises
    ------
    TypeError
        If the task cannot be unpacked or its entries do not support the
        required numeric operations.
    ValueError
        If the task does not contain four entries or array dimensions are
        incompatible with the matrix operations.
    numpy.linalg.LinAlgError
        If the Jacobian cannot be inverted at the center or at a selected
        integration point.
    """
    coord_ele, Mod, thickness, intchoice = task
    B0, _ = b_matrix(0.0, 0.0, coord_ele)
    ke = gaussint(coord_ele, Mod, thickness, intchoice)
    return B0, ke


def _element_stress(task):
    """Compute the in-plane strain and stress of one Q4 element.

    Parameters
    ----------
    task : tuple
        ``(connectivity, B, Mod, ux, uy)``. ``connectivity`` is a (4,)
        integer array of one-based global node IDs in local element order.
        ``B`` is the (3, 8) strain-displacement matrix at the evaluation
        point (the element center in this solver). ``Mod`` is the (3, 3)
        constitutive matrix. ``ux`` and ``uy`` are one-dimensional arrays
        of global nodal displacements, each ordered by node ID.

    Returns
    -------
    strain : numpy.ndarray, shape (3,)
        Strain components (epsilon_xx, epsilon_yy, gamma_xy), where gamma_xy
        is engineering shear strain.
    stress : numpy.ndarray, shape (3,)
        Stress components (sigma_xx, sigma_yy, tau_xy) at the same point.

    Raises
    ------
    TypeError
        If the task cannot be unpacked or its entries do not support the
        required indexing or arithmetic.
    ValueError
        If the task does not contain five entries, the selected displacements
        cannot be assigned to the element DOFs, or matrix dimensions are
        incompatible.
    IndexError
        If the converted node indices are invalid for either displacement
        array. Node IDs are not validated: an ID of zero becomes index -1
        and can silently select the last node.
    """
    connectivity, B, Mod, ux, uy = task
    index_x, index_y = findindx(8)
    u_element = np.zeros(8)
    nodes = connectivity - 1
    u_element[index_x] = ux[nodes]
    u_element[index_y] = uy[nodes]
    strain = B @ u_element
    return strain, Mod @ strain


def parallel_map(worker, tasks, workers, executor=None):
    """Apply a worker to each task and collect results in input order.

    Parameters
    ----------
    executor : concurrent.futures.ProcessPoolExecutor or None
        Existing executor to use for parallel execution. If None, run
        serially regardless of ``workers``. This function does not create
        or shut down an executor.
    worker : callable
        Function accepting one task as its sole argument. For a process
        pool, the worker, task arguments, and results must be picklable.
    tasks : iterable
        Inputs to ``worker``. Parallel execution also requires ``len(tasks)``
        to compute the chunk size; serial execution needs only an iterable.
    workers : int
        Expected number of workers (at least 1). A value of 1 forces serial
        execution. Otherwise, this number determines the chunk size, not
        the number of processes in the supplied executor.

    Returns
    -------
    list
        One worker result per task, in the order the tasks were supplied.

    Raises
    ------
    TypeError
        If the tasks are not iterable, lack a length in parallel mode,
        or the worker cannot be called with a task.
    ZeroDivisionError
        If ``workers`` is zero and an executor is supplied.
    RuntimeError
        If the executor cannot accept work, for example after shutdown
        or when its process pool is broken.
    Exception
        Exceptions from task iteration, worker execution, or process-pool
        serialization are propagated to the caller.

    Examples
    --------
    >>> parallel_map(None, abs, [-3, 1, -2], workers=1)
    [3, 1, 2]
    """
    if workers == 1 or executor is None:
        return list(map(worker, tasks))
    # chunksize reduces scheduling overhead for large meshes.
    chunksize = max(1, len(tasks) // (workers * 4))
    return list(executor.map(worker, tasks, chunksize=chunksize))


def findindx(total_node):
    array = np.arange(1, total_node + 1)
    index_y = array[array % 2 == 0] - 1
    index_x = array[array % 2 == 1] - 1
    return index_x, index_y


def global_mat_create(elemconn, total_node, k_collection):
    k_global = np.zeros((total_node, total_node))
    for j in range(elemconn.shape[0]):
        element = elemconn[j] - 1
        rows = np.repeat(element, element.size)
        cols = np.tile(element, element.size)
        np.add.at(k_global, (rows, cols), k_collection[j].ravel())
    return k_global


def find_disp(k_global, bc_code, loads, NumNodes):
    bc_code = np.asarray(bc_code).ravel()
    loads = np.asarray(loads).ravel()
    free_indx = np.where(bc_code == 0)[0]
    fixed_indx = np.where(bc_code == 1)[0]
    k_global_trunc = k_global[np.ix_(free_indx, free_indx)]
    f_trunc = loads[free_indx] * 1000 * 0.5 # half of the load in N
    u_trunc = np.linalg.solve(k_global_trunc, f_trunc)
    u = np.zeros(NumNodes)
    u[free_indx] = u_trunc
    f_full = k_global @ u
    f_reaction = f_full[fixed_indx]
    plt.figure()
    plt.plot(fixed_indx + 1, f_reaction, "b*:")
    return u, f_reaction


def find_stress(elemconn, NumElements, Mod, B_col, ux, uy, workers=1, executor=None):
    tasks = [
        (elemconn[i], B_col[i], Mod, ux, uy)
        for i in range(NumElements)
    ]
    results = parallel_map(_element_stress, tasks, workers, executor)
    strains = np.asarray([item[0] for item in results])
    elem_stress = np.asarray([item[1] for item in results])
    S11 = elem_stress[:, 0]
    S22 = elem_stress[:, 1]
    epsi_xx = strains[:, 0]
    epsi_yy = strains[:, 1]
    return elem_stress, S11, S22, epsi_xx, epsi_yy


def show_displacements(elemconn, coord, ut, ux, uy, scale=100):
    plt.figure()
    for ele in elemconn:
        nodes = ele - 1
        x = coord[nodes, 0]
        y = coord[nodes, 1]
        plt.plot(np.append(x, x[0]), np.append(y, y[0]), "k--")
        xd = x + scale * ux[nodes]
        yd = y + scale * uy[nodes]
        plt.plot(np.append(xd, xd[0]), np.append(yd, yd[0]), "r-")
    plt.title("Undeformed (dashed) and deformed mesh, 100x scale")
    plt.axis("equal")


def _close_all_on_q(event):
    if event.key == "q":
        plt.close("all")


def parse_args():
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
        "--workers", type=int, default=os.cpu_count() or 1,
        help="number of worker processes for element calculations (default: all CPUs; use 1 for serial)",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main():
    args = parse_args()
    matprop = np.loadtxt("matprop.txt", comments=["#", "%"], delimiter=",")

    if USE_MESH_FILE:
        coord = np.loadtxt("coord.txt", comments=["#", "%"])
        elemconn = np.loadtxt("elemconn.txt", comments=["#", "%"]).astype(int)
        bc_code = np.loadtxt("bc_code.txt", comments=["#", "%"])
        loads = np.loadtxt("loads.txt", comments=["#", "%"])
    else:
        coord, elemconn, bc_code, loads = create_mesh(MESH)

    # Plane Stress or Strain
    planechoice = 1 if args.stress else 2
    # Thickness does not vary, so t = t. For plane strain, t = matprop(1).
    if planechoice == 1:  # plane stress
        t = 0.001
    else:  # plane strain
        t = matprop[0]

    # Full or reduced integration
    intchoice = 1 if args.reduced else 2

    dof = loads.shape[1]
    NumNodes = coord.shape[0]
    NumElements = elemconn.shape[0]
    total_mat = NumNodes * dof

    # Group coord based on Q4
    coord_col = [coord[ele - 1] for ele in elemconn]

    Mod = elasticity(matprop, planechoice)
    print(Mod)

    # B matrix (at element center) and stiffness matrix via Gauss integration
    element_tasks = [
        (coord_col[i], Mod, t, intchoice) for i in range(NumElements)
    ]
    element_results = parallel_map(_element_precompute, element_tasks, args.workers)
    B_col = [result[0] for result in element_results]
    k_func = [result[1] for result in element_results]

    # Separate K into x and y
    x_ind, y_ind = findindx(8)
    k_x_collection = [k[np.ix_(x_ind, x_ind)] for k in k_func]
    k_y_collection = [k[np.ix_(y_ind, y_ind)] for k in k_func]

    k_global_x = global_mat_create(elemconn, NumNodes, k_x_collection)
    k_global_y = global_mat_create(elemconn, NumNodes, k_y_collection)

    x_load = loads[:, 0]
    y_load = loads[:, 1]
    x_bc = bc_code[:, 0]
    y_bc = bc_code[:, 1]

    ux, f_reaction_x = find_disp(k_global_x, x_bc, x_load, NumNodes)
    plt.title("Reaction force X and node number")
    uy, f_reaction_y = find_disp(k_global_y, y_bc, y_load, NumNodes)
    plt.title("Reaction force Y and node number")
    sum_f = np.sum(f_reaction_x) + np.sum(f_reaction_y)
    print(sum_f)

    elem_stress, S11, S22, epsi_xx, epsi_yy = find_stress(
        elemconn, NumElements, Mod, B_col, ux, uy, args.workers
    )

    n = matprop[1]
    if planechoice == 1:  # plane stress
        ut = -n * (ux + uy)
        S33 = np.zeros(NumNodes)
    else:  # plane strain
        ut = np.zeros(NumNodes)
        S33 = n * (S11 + S22)

    # Principal stress
    diff = (S11 - S22) ** 2 / 4
    shear_sq = elem_stress[:, 2] ** 2
    mean_stress = (S11 + S22) / 2
    principal_radius = np.sqrt(diff + shear_sq)
    stress_max = mean_stress + principal_radius
    stress_min = mean_stress - principal_radius

    # Von Mises stress (vectorized over all elements)
    stress_vm = np.sqrt(
        S11**2 + S22**2 - S11 * S22 + 3 * elem_stress[:, 2] ** 2
    )

    # Plot displacement dist, under 100x scale
    show_displacements(elemconn, coord, ut, ux, uy)

    # Elements on the vertical edge x = 0
    nodeX_zero = np.where(coord[:, 0] == 0)[0]
    vert_ele = []
    for i in range(NumElements):
        if np.sum(np.isin(nodeX_zero, elemconn[i] - 1)) == 2:
            vert_ele.append(i)
    vert_ele = np.array(vert_ele, dtype=int)

    SSx1zero = S11[vert_ele]
    SSy1zero = S22[vert_ele]
    ratio1 = coord[nodeX_zero, 1]
    plt.figure()
    m = min(len(SSx1zero), len(ratio1) - 1)
    plt.plot(SSx1zero[:m], ratio1[1 : m + 1], "r*--")
    plt.plot(SSy1zero[:m], ratio1[1 : m + 1], "b*--")
    plt.ylabel("y/b")
    plt.xlabel("Stress")
    plt.legend(["S11", "S22"], loc="best")
    plt.title("Stress distribution at x=0 and y varies to b (vertical distribution)")

    # Elements on the horizontal edge y = 0
    nodeY_zero = np.where(coord[:, 1] == 0)[0]
    hor_ele = []
    for i in range(NumElements):
        if np.sum(np.isin(nodeY_zero, elemconn[i] - 1)) == 2:
            hor_ele.append(i)
    hor_ele = np.array(hor_ele, dtype=int)

    SSx2zero = S11[hor_ele]
    SSy2zero = S22[hor_ele]
    ratio2 = coord[nodeY_zero, 0]
    plt.figure()
    m = min(len(SSx2zero), len(ratio2) - 1)
    plt.plot(SSx2zero[:m], ratio2[1 : m + 1], "r*--")
    plt.plot(SSy2zero[:m], ratio2[1 : m + 1], "b*--")
    plt.ylabel("x/a")
    plt.xlabel("Stress")
    plt.legend(["S11", "S22"], loc="best")
    plt.title("Stress distribution at y=0 and x varies to a (horizontal distribution)")

    for num in plt.get_fignums():
        plt.figure(num).canvas.mpl_connect("key_press_event", _close_all_on_q)

    plt.show()


if __name__ == "__main__":
    main()
