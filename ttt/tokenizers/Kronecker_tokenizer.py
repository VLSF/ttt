import jax.numpy as jnp
import equinox as eqx

from jax.tree_util import tree_map
from jax.lax import dot_general
from jax import random, vmap

def Kronecker_left_token(cores, core, weights):
    res = core
    for i in range(len(cores)):
        ind_1 = cores[i].ndim-2 if i != len(cores)-1 else 1
        core_ = dot_general(cores[i], weights[i][:cores[i].shape[ind_1]], (((ind_1,), (0,)), ((), ())))
        res = dot_general(res, core_, (((res.ndim-1), (0,)), ((), ())))
    return res

def Kronecker_mid_token(cores, core, weights, skip_index):
    res = dot_general(cores[0], weights[0][:cores[0].shape[0]], (((0,), (0,)), ((), ())))
    for i in range(1, skip_index):
        ind_1 = cores[i].ndim-2 if i != len(cores)-1 else 1
        core_ = dot_general(cores[i], weights[i][:cores[i].shape[ind_1]], (((ind_1,), (0,)), ((), ())))
        res = dot_general(res, core_, (((res.ndim-1), (0,)), ((), ())))
    res = dot_general(res, core, (((res.ndim-1), (0,)), ((), ())))
    for i in range(skip_index, len(cores)):
        ind_1 = cores[i].ndim-2 if i != len(cores)-1 else 1
        core_ = dot_general(cores[i], weights[i][:cores[i].shape[ind_1]], (((ind_1,), (0,)), ((), ())))
        res = dot_general(res, core_, (((res.ndim-1), (0,)), ((), ())))
    return res

def Kronecker_right_token(cores, core, weights):
    res = dot_general(cores[0], weights[0][:cores[0].shape[0]], (((0,), (0,)), ((), ())))
    for i in range(1, len(cores)):
        ind_1 = cores[i].ndim-2 if i != len(cores)-1 else 1
        core_ = dot_general(cores[i], weights[i][:cores[i].shape[ind_1]], (((ind_1,), (0,)), ((), ())))
        res = dot_general(res, core_, (((res.ndim-1), (0,)), ((), ())))
    res = dot_general(res, core, (((res.ndim-1), (0,)), ((), ())))
    return res

def init_params(key, r, n, f, d, dtype):
    keys = random.split(key, d)
    params = [random.normal(key, (f, n), dtype=dtype) / jnp.sqrt(n) / (2*r*d)**(1/d) for key in keys]
    return params

def init_contraction(key, r, n, f, d, dtype=jnp.float32):
    keys = random.split(key, d)
    params = [init_params(key, r, n, f, d-1, dtype) for key in keys]
    return params

class Kronecker_tokenizer(eqx.Module):
    params: list

    def __init__(self, rank, N_modes, N_features, D, key, dtype=jnp.complex64):
        self.params = init_contraction(key, rank, N_modes, N_features, D, dtype=dtype)
    
    def __call__(self, cores, N_modes):
        n = self.params[0][0].shape[1]
        fft_cores = self.get_fft_cores(cores)
        l = [vmap(lambda a, b, c: vmap(Kronecker_left_token, in_axes=(0, 0, None))(a, b, c), in_axes=(None, None, 0))(self.truncate_cores_right(fft_cores[1:], n), fft_cores[0][:, :N_modes, :], self.params[0])]
        mid = [vmap(lambda a, b, c, d: vmap(Kronecker_mid_token, in_axes=(0, 0, None, None))(a, b, c, d), in_axes=(None, None, 0, None))(self.truncate_cores_left(fft_cores[:i], n) + self.truncate_cores_right(fft_cores[i+1:], n), fft_cores[i][:, :, :N_modes], self.params[i], i) for i in range(1, len(self.params[0]))]
        r = [vmap(lambda a, b, c: vmap(Kronecker_right_token, in_axes=(0, 0, None))(a, b, c), in_axes=(None, None, 0))(self.truncate_cores_left(fft_cores[:-1], n), fft_cores[-1][:, :, :N_modes], self.params[-1])]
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
        left_core = [jnp.fft.rfft(cores[0], axis=1, norm="ortho"),]
        cores = tree_map(lambda x: jnp.fft.rfft(x, axis=2, norm="ortho"), cores[1:])
        return left_core + cores