import numpy as np

def create_rect_mesh(a, b, nx, ny):
    xs = np.linspace(0.0, a, nx + 1)
    ys = np.linspace(0.0, b, ny + 1)
    coord = np.array([[x, y] for y in ys for x in xs])
    elemconn = np.zeros((nx * ny, 4), dtype=int)
    e = 0
    for j in range(ny):
        for i in range(nx):
            n1 = j * (nx + 1) + i + 1               # 1-based, same as Hertzian
            elemconn[e] = [n1, n1 + 1, n1 + nx + 2, n1 + nx + 1]
            e += 1
    return coord, elemconn

def boundary_nodes(coord, a, b, tol=1e-9):
    x, y = coord[:, 0], coord[:, 1]
    on = (abs(x) < tol) | (abs(x - a) < tol) | (abs(y) < tol) | (abs(y - b) < tol)
    return np.where(on)[0]                           # 0-based indices