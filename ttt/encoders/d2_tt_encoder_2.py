import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general

class d2_tt_encoder_2(eqx.Module):
    params: list

    def __init__(self, N_in, N_out, r_p, N_modes, d, key):
        keys = random.split(key, 2)
        self.params = [
            random.normal(keys[0], (N_out, r_p), dtype=jnp.complex64) * jnp.sqrt(1 / r_p),
            random.normal(keys[1], (N_in, r_p, N_modes, d), dtype=jnp.complex64) * jnp.sqrt(1 / (r_p*N_modes))
        ]

    def __call__(self, u_in):
        u_in = [jnp.fft.rfft(u_in[0], norm='ortho', axis=1), jnp.fft.rfft(u_in[1], norm='ortho', axis=2)]
        feature_0 = dot_general(self.params[1][:, :, :u_in[1].shape[2], 0], u_in[1][:, :, :self.params[1].shape[2]], (((2,), (2,)), ((0,), (0,))))
        feature_0 = dot_general(feature_0, u_in[0], (((2,), (2,)), ((0,), (0,))))
        feature_1 = dot_general(self.params[1][:, :, :u_in[0].shape[1], 1], u_in[0][:, :self.params[1].shape[2]], (((2,), (1,)), ((0,), (0,))))
        feature_1 = dot_general(feature_1, u_in[1], (((2,), (1,)), ((0,), (0,))))
        N_max = max(feature_0.shape[2], feature_1.shape[2])
        features = jnp.stack([
            jnp.pad(feature_0, ((0, 0), (0, 0), (0, N_max-feature_0.shape[2]))),
            jnp.pad(feature_1, ((0, 0), (0, 0), (0, N_max-feature_1.shape[2])))
        ]) 
        features = jnp.transpose(dot_general(self.params[0], features, (((1,), (2,)), ((), ()))), (1, 2, 0, 3))
        return features