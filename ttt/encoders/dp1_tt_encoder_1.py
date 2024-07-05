import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general
from jax.tree_util import tree_map

def get_features(u_in, params):
    p = dot_general(params[0][:, :, :u_in[0].shape[1]], u_in[0][:, :params[0].shape[2]], (((2,), (1,)), ((0,), (0,))))
    for i in range(1, len(u_in)):
        p = dot_general(p, params[i], (((2,), (2,)), ((0, 1), (0, 1))))
        p = dot_general(p[:, :, :, :u_in[i].shape[2]], u_in[i][:, :, :p.shape[3]], (((2, 3), (1, 2)), ((0,), (0,))))
    p = dot_general(p, params[-1], (((2,), (2,)), ((0, 1), (0, 1))))
    return p

class dp1_tt_encoder_1(eqx.Module):
    params: list
    def __init__(self, N_in, N_out, r, N_modes, d, key):
        shapes = [(N_in, N_out, N_modes[0], r)] + [(N_in, N_out, r, N_modes[0], r)]*(d-1) + [(N_in, N_out, r, N_modes[1])]
        keys = random.split(key, len(shapes))
        self.params = [random.normal(key, s, dtype=jnp.complex64) * jnp.sqrt(1/(r*N_modes[0])) for key, s in zip(keys, shapes)]

    def __call__(self, u_in):
        u_in = [jnp.fft.rfft(u_in[0], norm='ortho', axis=1)] + tree_map(lambda x: jnp.fft.rfft(x, norm='ortho', axis=2), u_in[1:])
        return get_features(u_in, self.params)