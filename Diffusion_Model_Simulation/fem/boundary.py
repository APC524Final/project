import numpy as np

def split_dofs(n_nodes, fixed):
    free = np.setdiff1d(np.arange(n_nodes), fixed)
    return free, np.asarray(fixed)