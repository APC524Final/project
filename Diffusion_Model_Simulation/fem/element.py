import numpy as np

g = 1 / np.sqrt(3)
GAUSS_2x2 = [(-g, -g), (g, -g), (g, g), (-g, g)]     # all weights = 1

def shape_funcs(xi, eta):
    return 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                            (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])

def shape_derivs(xi, eta):                           # 2x4: [dN/dxi; dN/deta]
    dNxi  = np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)]) / 4
    dNeta = np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]) / 4
    return np.vstack([dNxi, dNeta])

def element_matrices(coord_ele, D):
    Ke = np.zeros((4, 4))
    Me = np.zeros((4, 4))
    for xi, eta in GAUSS_2x2:
        N = shape_funcs(xi, eta)
        dN = shape_derivs(xi, eta)
        J = dN @ coord_ele                           # 2x2 Jacobian
        detJ = np.linalg.det(J)
        B = np.linalg.solve(J, dN)                   # 2x4: [dN/dx; dN/dy]
        Ke += D * (B.T @ B) * detJ                   # diffusion "stiffness"
        Me += np.outer(N, N) * detJ                  # mass (capacity)
    return Ke, Me