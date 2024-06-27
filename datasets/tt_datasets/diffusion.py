import jax.numpy as jnp
import ttt.tt as tt

from jax import random, vmap, config, jit
from jax.tree_util import tree_map
from jax.nn import softplus
from jax.lax import dot_general, scan
from datasets.tt_datasets.convection import get_tt_coordinates, pad_tt

def get_weights_1(M, alpha=0.99):
    h = alpha * jnp.pi / jnp.sqrt(M)
    k = jnp.arange(-M, M+1, 1)*h
    a = -softplus(k)
    w = h / (1 + jnp.exp(-k))
    return jnp.expand_dims(a, 0), jnp.expand_dims(w, 0)

def get_weights_2(M):
    h = jnp.log(4*jnp.pi*M) / M
    k = jnp.arange(-M, M+1, 1)*h
    a = -softplus(jnp.sinh(k))
    w = h *jnp.cosh(k) / (1 + jnp.exp(-jnp.sinh(k)))
    return jnp.expand_dims(a, 0), jnp.expand_dims(w, 0)

def TT_orth_(cores):
    R = jnp.eye(cores[-1].shape[-1])
    for i in range(len(cores)-1, 0, -1):
        core = dot_general(cores[i], R.T, (((cores[i].ndim-1,), (0,)), ((), ())))
        Q, R = jnp.linalg.qr(core.reshape(cores[i].shape[0], -1, order="F").T)
        cores[i] = Q.T.reshape(cores[i].shape, order="F")
    cores[0] = dot_general(cores[0], R.T, (((1,), (0,)), ((), ())))
    return cores

def TT_compress(cores, r):
    cores = TT_orth_(cores)
    new_shapes = [[cores[0].shape[0], r],] + [[r, f, r] for f in tree_map(lambda a: jnp.shape(a)[1], cores[1:-1])] + [[r, cores[-1].shape[-1]],]
    for i in range(len(cores)-1):
            U, S, V = jnp.linalg.svd(cores[i].reshape(-1, cores[i].shape[-1], order="F"), full_matrices=False)
            cores[i] = U[:, :r].reshape(new_shapes[i], order="F")
            cores[i+1] = dot_general((V[:r] * jnp.expand_dims(S[:r], 1)), cores[i+1], (((1,), (0,)), ((), ())))
    return cores

def get_eig(x, M):
    k = jnp.expand_dims(jnp.arange(1, M+1), 1)
    lmbda = jnp.pi*k
    phi = jnp.sin(lmbda*jnp.expand_dims(x, 0))
    return phi, lmbda

def transform_coeff(c, lmbda, a):
    return jnp.exp(a*lmbda**2)*c

def evaluate_f(c, phi):
    return jnp.sum(c*phi, 0)

def get_coefficients_1d(key, lmbda, l, p):
    c = jnp.sqrt(lmbda.shape[0])*random.normal(key, lmbda.shape) / (1 + lmbda**2/l)**p
    return c

def get_rank_1_data(key, lmbda, l, p, d, a, phi, w):
    keys = random.split(key, d)
    c = vmap(get_coefficients_1d, in_axes=(0, None, None, None))(keys, lmbda, l, p)
    f = vmap(evaluate_f, in_axes=(0, None))(c, phi)
    c_ = jnp.expand_dims(vmap(transform_coeff, in_axes=(0, None, None))(c, lmbda, a), 2)
    f_ = vmap(lambda a, b: vmap(evaluate_f, in_axes=(2, None), out_axes=1)(a, b), in_axes=(0, None))(c_, phi)
    tt_f = [f[0].reshape(-1, 1),] + [f[i].reshape(1, -1, 1) for i in range(1, d-1)] + [f[d-1].reshape(1, -1),]
    tt_f_ = [f_[0]*w,] + [jnp.transpose(vmap(jnp.diag)(f_[i]), (1, 0, 2)) for i in range(1, d-1)] + [f_[d-1].T,]
    return tt_f, tt_f_

def get_rank_n_data(key, lmbda, l, p, d, a, phi, w, rank, max_rank):
    keys = random.split(key, rank)
    tt_f, tt_f_ = get_rank_1_data(keys[0], lmbda, l, p, d, a, phi, w)
    for key in keys[1:]:
        tt_f_p, tt_f_p_ = get_rank_1_data(key, lmbda, l, p, d, a, phi, w)
        tt_f = tt.TT_add(tt_f, tt_f_p)
        tt_f_ = tt.TT_add(tt_f_, tt_f_p_)
        if tt_f[0].shape[-1] > max_rank:
            tt_f = TT_compress(tt_f, max_rank)
        if tt_f_[0].shape[-1] > max_rank:
            tt_f_ = TT_compress(tt_f_, max_rank)
    tt_f = tree_map(lambda x: jnp.expand_dims(x, 0), tt_f)
    tt_f_ = tree_map(lambda x: jnp.expand_dims(x, 0), tt_f_)
    tt_f_scale, tt_f_scale_ = (jnp.sqrt(vmap(tt.TT_contraction)(tt_f, tt_f)))**(1/d), (jnp.sqrt(vmap(tt.TT_contraction)(tt_f_, tt_f_)))**(1/d)
    return tt_f, tt_f_, tt_f_scale, tt_f_scale_

def tt_diffusion(key, d, N_samples, N_terms, l2_norm, max_rank, M=20, K=200, N_x=100, l=1, p=1, alpha = 0.99):
    x = jnp.linspace(0, 1, N_x)
    phi, lmbda = get_eig(x, K)
    a, w = get_weights_1(M, alpha=alpha)
    get_data = lambda carry, key: (None, get_rank_n_data(key, lmbda, l, p, d, a, phi, w, N_terms, max_rank))
    keys = random.split(key, N_samples)
    _, (features, targets, features_scales, targets_scales) = scan(get_data, None, keys)
    if l2_norm:
        features_scale = jnp.max(features_scales)
        targets_scale = jnp.max(targets_scales)
        features = tree_map(lambda x: x/features_scale, features)
        targets = tree_map(lambda x: x/targets_scale, targets)

    coords = get_tt_coordinates(x, d)
    
    n = max(coords[0].shape[2], features[0].shape[3])
    features = vmap(vmap(pad_tt, in_axes=(0, None)), in_axes=(0, None))(features, n)
    coords = vmap(pad_tt, in_axes=(0, None))(coords, n)
    
    return features, targets, coords