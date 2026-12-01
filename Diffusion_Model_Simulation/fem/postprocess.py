import numpy as np

def rel_l2_error(M, u_h, u_ex):
    e = u_h - u_ex
    return np.sqrt(e @ (M @ e)) / np.sqrt(u_ex @ (M @ u_ex))