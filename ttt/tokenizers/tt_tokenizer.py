import jax.numpy as jnp
import equinox as eqx

from jax.tree_util import tree_map
from jax.lax import dot_general
from jax import random, vmap
from ttt.tt import TT_contraction

def get_left_token(cores, core, params):
    res = dot_general(core, cores[0], (((1,), (0,)), ((), ())))
    res = dot_general(res, params[0][:res.shape[1]], (((1,), (0,)), ((), ())))
    for j in range(1, len(cores)):
        res = dot_general(res, cores[j], (((1,), (0,)), ((), ())))
        res = dot_general(res, params[j][:, :res.shape[2]], (((1, 2), (0, 1)), ((), ())))
    return res

def get_mid_token(cores, core, params, i):
    res = dot_general(cores[0], params[0][:cores[0].shape[0]], (((0,), (0,)), ((), ())))
    for j in range(1, i):
        res = dot_general(res, cores[j], (((0,), (0,)), ((), ())))
        res = dot_general(res, params[j][:, :res.shape[1]], (((0, 1), (0, 1)), ((), ())))
    res = dot_general(res, core, (((0,), (0,)), ((), ())))
    res = jnp.transpose(res, (1, 2, 0))
    for j in range(i, len(cores)):
        res = dot_general(res, cores[j], (((1,), (0,)), ((), ())))
        res = dot_general(res, params[j][:, :res.shape[2]], (((1, 2), (0, 1)), ((), ())))
    return res

def get_right_token(cores, core, params):
    res = dot_general(cores[0], params[0][:cores[0].shape[0]], (((0,), (0,)), ((), ())))
    for j in range(1, len(cores)):
        res = dot_general(res, cores[j], (((0,), (0,)), ((), ())))
        res = dot_general(res, params[j][:, :res.shape[1]], (((0, 1), (0, 1)), ((), ())))
    res = dot_general(res, core, (((0,), (0,)), ((), ())))
    return res

def TT_u1(cores):
    cores_ = []
    R = jnp.stack([jnp.eye(cores[-1].shape[-1]),]*cores[0].shape[0])
    for i in range(len(cores)-1, 0, -1):
        core = dot_general(cores[i], jnp.transpose(R, (0, 2, 1)), (((cores[i].ndim-1,), (1,)), ((0,), (0,))))
        Q, R = jnp.linalg.qr(jnp.transpose(core.reshape(cores[i].shape[0], cores[i].shape[1], -1, order="F"), (0, 2, 1)))
        cores_.append(jnp.transpose(Q, (0, 2, 1)).reshape(cores[i].shape, order="F"))
    cores_.append(dot_general(cores[0], jnp.transpose(R, (0, 2, 1)), (((2,), (1,)), ((0,), (0,)))))
    Q, R = jnp.linalg.qr(jnp.transpose(cores_[0].reshape(cores_[0].shape[0], cores_[0].shape[1], -1, order="F"), (0, 2, 1)))
    cores_[0] = jnp.conj(jnp.transpose(Q, (0, 2, 1))).reshape(cores_[0].shape, order="F")
    return cores_[::-1]

def init_TT(key, r, n, f, d, dtype):
    keys = random.split(key, d)
    shapes = [[f, n, r], ] + [[f, r, n, r], ]*(d-2) + [[f, r, n],]
    cores = [random.normal(k, s, dtype=dtype) for s, k in zip(shapes, keys)]
    # orthogonal_cores = TT_u1(cores)
    orthogonal_cores = cores
    norm = 1/jnp.sqrt(vmap(TT_contraction)(orthogonal_cores, tree_map(jnp.conj, orthogonal_cores)))**(1/d)
    orthogonal_cores = tree_map(lambda a: vmap(lambda a, b: a*b, in_axes=(0, 0))(a, norm), orthogonal_cores)
    return orthogonal_cores

def init_contraction(key, r, n, f, d, dtype=jnp.float32):
    keys = random.split(key, (d, ))
    params = [init_TT(key, r, n, f, d-1, dtype=dtype) for key in keys]
    return params

class TT_tokenizer(eqx.Module):
    params: list

    def __init__(self, rank, N_modes, N_features, D, key, dtype=jnp.float32):
        keys = random.split(key)
        re = init_contraction(keys[0], rank, N_modes, N_features, D, dtype=dtype)
        imag = init_contraction(keys[1], rank, N_modes, N_features, D, dtype=dtype)
        self.params = tree_map(lambda a, b: a + 1j*b, re, imag)
    
    def __call__(self, cores, N_modes):
        n = self.params[0][0].shape[1]
        fft_cores = self.get_fft_cores(cores)
        l = [vmap(lambda a, b, c: vmap(get_left_token, in_axes=(0, 0, None))(a, b, c), in_axes=(None, None, 0))(self.truncate_cores_right(fft_cores[1:], n), fft_cores[0][:, :N_modes, :], self.params[0])]
        mid = [vmap(lambda a, b, c, d: vmap(get_mid_token, in_axes=(0, 0, None, None))(a, b, c, d), in_axes=(None, None, 0, None))(self.truncate_cores_left(fft_cores[:i], n) + self.truncate_cores_right(fft_cores[i+1:], n), fft_cores[i][:, :, :N_modes], self.params[i], i) for i in range(1, len(self.params[0]))]
        r = [vmap(lambda a, b, c: vmap(get_right_token, in_axes=(0, 0, None))(a, b, c), in_axes=(None, None, 0))(self.truncate_cores_left(fft_cores[:-1], n), fft_cores[-1][:, :, :N_modes], self.params[-1])]
        tokens = l + mid + r
        N_max = max(tree_map(lambda x: x.shape[2], tokens))
        tokens = tree_map(lambda x: jnp.pad(x, ((0, 0), (0, 0), (0, N_max - x.shape[2]))), tokens)
        tokens = jnp.stack(tokens, 2)
        return tokens

    def truncate_cores_right(self, cores, N_modes):
        cores = tree_map(lambda x: x[:, :, :N_modes], cores)
        return cores

    def truncate_cores_left(self, cores, N_modes):
        left_core = [cores[0][:, :N_modes, :]]
        cores = self.truncate_cores_right(cores[1:], N_modes)
        return left_core + cores

    def get_fft_cores(self, cores):
        left_core = [jnp.fft.rfft(cores[0], axis=1),]
        cores = tree_map(lambda x: jnp.fft.rfft(x, axis=2), cores[1:])
        return left_core + cores