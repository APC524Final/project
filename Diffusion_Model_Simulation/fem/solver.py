import numpy as np
from scipy.sparse.linalg import splu

def backward_euler(K, M, u0, free, fixed, dt, num_steps, callback=None):
    A = (M + dt * K).tocsr()
    lu = splu(A[free][:, free].tocsc())              # factorize once
    u = u0.copy()
    u[fixed] = 0.0                                   # Dirichlet u = 0
    for n in range(num_steps):
        rhs = (M @ u)[free]                          # for nonzero BC, subtract A[free][:, fixed] @ u_bc
        u_new = np.zeros_like(u)
        u_new[free] = lu.solve(rhs)
        u = u_new
        if callback:
            callback(n + 1, (n + 1) * dt, u)
    return u