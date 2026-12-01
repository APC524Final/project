import numpy as np

def exact_solution(coord, t, A, sigma0, D, kmax=60):
    k = np.arange(1, kmax, 2)
    s_k = (-1.0) ** ((k - 1) // 2)
    K2 = k[:, None]**2 + k[None, :]**2
    Sx = np.sin(np.pi * np.outer(coord[:, 0], k))
    Sy = np.sin(np.pi * np.outer(coord[:, 1], k))
    c = A * 8 * np.pi * sigma0**2 * np.outer(s_k, s_k) * np.exp(-(sigma0**2/2 + D*t) * np.pi**2 * K2)
    return np.sum((Sx @ c) * Sy, axis=1)