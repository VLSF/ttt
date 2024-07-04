import jax.numpy as jnp
import equinox as eqx

from jax.tree_util import tree_map
from jax.lax import dot_general
from jax import random

def get_left_feature(u_in, params):
    p = dot_general(params[-2], params[-1][..., 0], (((2,), (0,)), ((), ())))
    p = dot_general(p[:, :u_in[-1].shape[2]], u_in[-1][:, :, :p.shape[1]], (((1,), (2,)), ((), ())))
    p = jnp.transpose(p, (1, 0, 2))
    
    for i in range(len(u_in)-2, 0, -1):
        p = dot_general(p, params[i], (((1,), (2, )), ((), ())))
        p = dot_general(p[:, :, :, :u_in[i].shape[2]], u_in[i][:, :, :p.shape[3]], (((1, 3), (3, 2)), ((0,), (0,))))
    p = dot_general(p, params[0], (((1,), (2,)), ((0,), (0,))))
    p = dot_general(p, u_in[0], (((1,), (2,)), ((0,), (0,))))
    return p

def get_right_feature(u_in, params):
    p = dot_general(params[1][:, :u_in[0].shape[1]], u_in[0][:, :params[1].shape[1]], (((1,), (1,)), ((), ())))
    p = jnp.transpose(p, (2, 0, 1, 3))
    for i in range(1, len(u_in)-1):
        p = dot_general(p, params[i+1], (((2,), (0,)), ((), ())))
        p = dot_general(p[:, :, :, :u_in[i].shape[2]], u_in[i][:, :, :p.shape[3]], (((2, 3), (1, 2)), ((0,), (0,))))
    p = dot_general(p, params[-1][:, -1], (((2,), (0,)), ((), ())))
    p = dot_general(p, u_in[-1], (((2,), (1,)), ((0,), (0,))))
    p = dot_general(params[0], p, (((2,), (1,)), ((0,), (0,))))
    return p

def get_mid_feature(u_in, params, k):
    p = dot_general(params[-2], params[-1][..., 0], (((2,), (0,)), ((), ())))
    p = dot_general(p[:, :u_in[-1].shape[2]], u_in[-1][:, :, :p.shape[1]], (((1,), (2,)), ((), ())))
    p = jnp.transpose(p, (1, 0, 2))
    
    for i in range(len(u_in)-2, k, -1):
        p = dot_general(p, params[i], (((1,), (2, )), ((), ())))
        p = dot_general(p[:, :, :, :u_in[i].shape[2]], u_in[i][:, :, :p.shape[3]], (((1, 3), (3, 2)), ((0,), (0,))))
    
    q = dot_general(params[1][:, :u_in[0].shape[1]], u_in[0][:, :params[1].shape[1]], (((1,), (1,)), ((), ())))
    q = jnp.transpose(q, (2, 0, 1, 3))
    for i in range(1, k):
        q = dot_general(q, params[i+1], (((2,), (0,)), ((), ())))
        q = dot_general(q[:, :, :, :u_in[i].shape[2]], u_in[i][:, :, :q.shape[3]], (((2, 3), (1, 2)), ((0,), (0,))))
    p = dot_general(q, p, (((2,), (1,)), ((0,), (0,))))
    p = dot_general(p, u_in[k], (((2, 3), (1, 3)), ((0,), (0,))))
    p = dot_general(params[0], p, (((2,), (1,)), ((0,), (0,))))
    return p

def get_features(u_in, params):
    features = [get_left_feature(u_in, params)] + [get_mid_feature(u_in, params, k) for k in range(1, len(u_in)-1)] + [get_right_feature(u_in, params)]
    N_max = max(tree_map(lambda x: x.shape[2], features))
    features = tree_map(lambda x: jnp.pad(x, ((0, 0), (0, 0), (0, N_max-x.shape[2]))), features)
    return jnp.stack(features)

class d_tt_encoder_2(eqx.Module):
    params: list

    def __init__(self, N_in, N_out, r, N_modes, d, key):
        shapes = [(N_in, N_out, r)] + [(r, N_modes, r)]*(d-1) + [(r, d)]
        keys = random.split(key, len(shapes))
        self.params = [random.normal(key, s, dtype=jnp.complex64) * jnp.sqrt(1/(r*N_modes)) for key, s in zip(keys, shapes)]

    def __call__(self, u_in):
        u_in = [jnp.fft.rfft(u_in[0], norm='ortho', axis=1)] + tree_map(lambda x: jnp.fft.rfft(x, norm='ortho', axis=2), u_in[1:])
        return get_features(u_in, self.params)