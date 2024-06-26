import jax.numpy as jnp

from jax.tree_util import tree_map, tree_reduce
from jax import jit, vmap
from jax.lax import dot_general, top_k
from functools import partial

@partial(jit, static_argnums=(1,))
def TT_from_dense(A, r):
    r0 = 1
    C = A.copy()
    TT_cores = []
    for k in range(C.ndim-1):
        C = C.reshape(r0*A.shape[k], -1, order="F")
        U, S, V = jnp.linalg.svd(C, full_matrices=False)
        TT_cores.append(U[:, :r].reshape(r0, A.shape[k], r, order="F") if r0 != 1 else U[:, :r].reshape(A.shape[k], r, order="F"))
        C = (V[:r] * jnp.expand_dims(S[:r], 1))
        r0 = r
    TT_cores.append(C)
    return TT_cores

def TT_evaluate(cores):
    return tree_reduce(lambda a, b: dot_general(a, b, (((a.ndim-1,), (1,)), ((0,), (0,)))), cores[1:], cores[0])

def TT_evaluate_at(cores, indices):
    cores_ = [c[:, :, i] for c, i in zip(cores[1:], indices[1:])]
    return tree_reduce(lambda a, b: dot_general(a, b, (((a.ndim-1,), (1,)), ((0,), (0,)))), cores_, cores[0][:, indices[0]])

def TT_orth(cores):
    # warning: this is not going to work for last core (m, n) with n < m
    cores_ = []
    R = jnp.stack([jnp.eye(cores[-1].shape[-1]),]*cores[0].shape[0])
    for i in range(len(cores)-1, 0, -1):
        core = dot_general(cores[i], jnp.transpose(R, (0, 2, 1)), (((cores[i].ndim-1,), (1,)), ((0,), (0,))))
        Q, R = jnp.linalg.qr(jnp.transpose(core.reshape(cores[i].shape[0], cores[i].shape[1], -1, order="F"), (0, 2, 1)))
        cores_.append(jnp.transpose(Q, (0, 2, 1)).reshape(cores[i].shape, order="F"))
    cores_.append(dot_general(cores[0], jnp.transpose(R, (0, 2, 1)), (((2,), (1,)), ((0,), (0,)))))
    return cores_[::-1]

def TT_svd(cores):
    cores_ = cores.copy()
    sigmas = []
    for i in range(len(cores)-1):
        U, S, V = jnp.linalg.svd(cores_[i].reshape(cores_[i].shape[0], -1, cores_[i].shape[-1], order="F"), full_matrices=False)
        cores_[i] = U.reshape(cores_[i].shape, order="F")
        cores_[i+1] = dot_general((V * jnp.expand_dims(S, 2)), cores_[i+1], (((2,), (1,)), ((0,), (0,))))
        sigmas.append(S)
    sigmas.append(jnp.linalg.svd(cores_[-1], full_matrices=False)[1])
    return cores_, sigmas

def TT_concatenate(c1, c2):
    core = jnp.zeros([c1.shape[0]+c2.shape[0], c1.shape[1], c1.shape[2]+c2.shape[2]])
    core = core.at[:c1.shape[0], :, :c1.shape[2]].set(c1)
    core = core.at[c1.shape[0]:, :, c1.shape[2]:].set(c2)
    return core

def TT_filter_cores(cores1, cores2, dominant_ind):
    left_core = [jnp.concatenate([cores1[0], cores2[0]], 1)[:, dominant_ind[0]]]
    mid_cores = tree_map(lambda a, b, i, j: TT_concatenate(a, b)[i][..., j], cores1[1:-1], cores2[1:-1], dominant_ind[:-2], dominant_ind[1:-1])
    right_core = [jnp.concatenate([cores1[-1], cores2[-1]], 0)[dominant_ind[-1], :]]
    return left_core + mid_cores + right_core

def TT_add_compress(cores1, cores2):
    r = cores1[0].shape[2]
    cores1 = TT_orth(cores1)
    cores2 = TT_orth(cores2)
    cores1, sigmas1 = TT_svd(cores1)
    cores2, sigmas2 = TT_svd(cores2)
    dominant_ind = tree_map(lambda a, b: vmap(top_k, in_axes=(0, None))(jnp.concatenate([a, b], 1), r)[1], sigmas1, sigmas2)
    return vmap(TT_filter_cores, in_axes=(0, 0, 0))(cores1, cores2, dominant_ind)

def TT_add(cores1, cores2):
    cores = [jnp.zeros((cores1[0].shape[0], cores1[0].shape[1] + cores2[0].shape[1]))]
    cores += [jnp.zeros((cores1[i].shape[0] + cores2[i].shape[0], cores1[i].shape[1], cores1[i].shape[2] + cores2[i].shape[2])) for i in range(1, len(cores1)-1)]
    cores += [jnp.zeros((cores1[-1].shape[0] + cores2[-1].shape[0], cores2[-1].shape[1]))]

    cores[0] = cores[0].at[:, :cores1[0].shape[1]].set(cores1[0])
    cores[0] = cores[0].at[:, cores1[0].shape[1]:].set(cores2[0])

    for i in range(1, len(cores)-1):
        cores[i] = cores[i].at[cores1[i].shape[0]:, :, cores1[i].shape[2]:].set(cores1[i])
        cores[i] = cores[i].at[:cores1[i].shape[0], :, :cores1[i].shape[2]].set(cores2[i])

    cores[-1] = cores[-1].at[cores1[-1].shape[0]:].set(cores1[-1])
    cores[-1] = cores[-1].at[:cores1[-1].shape[0]].set(cores2[-1])
    return cores

def TT_contraction(cores1, cores2):
    r = jnp.sum(jnp.expand_dims(cores1[0], 2)*jnp.expand_dims(cores2[0], 1), axis=0)
    for i in range(1, len(cores1)):
        r = dot_general(r, cores1[i], (((0,), (0,)), ((), ())))
        r = dot_general(r, cores2[i], (((0, 1), (0, 1)), ((), ())))
    return r