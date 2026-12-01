import numpy as np
import scipy.sparse as sp
from .element import element_matrices

def assemble(coord, elemconn, D):
    n = coord.shape[0]
    rows, cols, kv, mv = [], [], [], []
    for conn in elemconn:
        nodes = conn - 1
        Ke, Me = element_matrices(coord[nodes], D)
        rows.append(np.repeat(nodes, 4))
        cols.append(np.tile(nodes, 4))
        kv.append(Ke.ravel())
        mv.append(Me.ravel())
    r, c = np.concatenate(rows), np.concatenate(cols)
    K = sp.coo_matrix((np.concatenate(kv), (r, c)), shape=(n, n)).tocsr()  # duplicates get summed
    M = sp.coo_matrix((np.concatenate(mv), (r, c)), shape=(n, n)).tocsr()
    return K, M