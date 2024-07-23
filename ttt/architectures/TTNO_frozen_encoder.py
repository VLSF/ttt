import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general
from jax.tree_util import tree_map
from jax.nn import gelu

from ttt.encoders import d2_tt_encoder_1, d2_tt_encoder_2, d_tt_encoder_1, d_tt_encoder_2
from ttt.architectures import MLP

class TTNO(eqx.Module):
    encoder_: jnp.array
    kernel: jnp.array
    MLPs: eqx.Module
    decoder: jnp.array
    
    def __init__(self, N_modes, N_features, D, N_layers, rank, tokenizer, key):
        keys = random.split(key, 3 + N_layers + 1)
        self.encoder_ = random.normal(keys[0], (D, N_features[0], N_features[1], N_features[2]), dtype=jnp.complex64) * jnp.sqrt(1/(N_features[1]*N_features[0]*D*N_features[2]))
        self.kernel = random.normal(keys[2], (N_layers, N_features[2], N_features[2], N_modes[1]), dtype=jnp.complex64)*jnp.sqrt(2/N_features[2])
        self.MLPs = [MLP.MLP(N_features[2], 2, key) for key in keys[3:N_layers+3]]
        self.decoder = random.normal(keys[-1], (N_features[2], D, N_features[-1], rank[1], rank[1]), dtype=jnp.complex64) * jnp.sqrt(1/N_features[2]) * (1/rank[1]) * (1/rank[1])**(1/D)
        
    def get_encoder(self, N_modes, N_features, D, N_layers, rank, tokenizer, key):
        keys = random.split(key, 3 + N_layers + 1)
        if D == 2:
            if tokenizer == "1":
                encoder = d2_tt_encoder_1.d2_tt_encoder_1(N_features[0], N_features[1], N_modes[0], D, keys[1])
            else:
                encoder = d2_tt_encoder_2.d2_tt_encoder_2(N_features[0], N_features[1], rank[0], N_modes[0], D, keys[1])
        else:
            if tokenizer == "1":
                encoder = d_tt_encoder_1.d_tt_encoder_1(N_features[0], N_features[1], rank[0], N_modes[0], D, keys[1])
            else:
                encoder = d_tt_encoder_2.d_tt_encoder_2(N_features[0], N_features[1], rank[0], N_modes[0], D, keys[1])
        return encoder
    
    def __call__(self, tokens, u):
        x_shapes = [u[0].shape[1]] + tree_map(lambda x: x.shape[2], u[1:])
        tokens = dot_general(self.encoder_, tokens, (((0, 1, 2), (0, 1, 2)), ((), ())))
        for i in range(self.kernel.shape[0]):
            u = gelu(self.spectral_conv(tokens, self.kernel[i], max(x_shapes)))
            u = self.MLPs[i].call_1d(u)
            tokens += jnp.fft.rfft(u, axis=1, norm="ortho")
        v = jnp.moveaxis(dot_general(self.decoder, tokens, (((0,), (0,)), ((), ()))), 4, 3)
        v = [jnp.fft.irfft(v[0][:, 0], axis=1, n=x_shapes[0], norm="ortho")] + tree_map(lambda x, s: jnp.fft.irfft(x, axis=2, n=s, norm="ortho"), [*v[1:-1]], x_shapes[1:-1]) + [jnp.fft.irfft(v[-1][..., 0], axis=2, n=x_shapes[-1], norm="ortho")]
        return v

    def encode(self, u, x, encoder):
        u = tree_map(lambda a, b: jnp.concatenate([a, b], 0), u, x)
        tokens = encoder(u)
        return tokens

    def encode_ivp(self, u, x, encoder):
        v_ = jnp.zeros((u[-1].shape[0], u[-1].shape[1], x[-1].shape[2])) + jnp.expand_dims(u[-1], u[-1].ndim)
        v = u[:-1] + [v_]
        return self.encode(v, x, encoder)

    def spectral_conv(self, v, A, N):
        v = dot_general(A, v[:, :A.shape[2]], (((1,), (0,)), ((2,), (1,)))).T
        v = jnp.fft.irfft(v, axis=1, n=N, norm="ortho")
        return v