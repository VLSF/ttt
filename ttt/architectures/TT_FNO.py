import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general
from jax.tree_util import tree_map
from jax.nn import gelu

from ttt.tokenizers import tt_tokenizer, Kronecker_tokenizer
from ttt.architectures import MLP

class tt_layer_norm(eqx.Module):
    scale: list

    def __init__(self, N_features, rank, d):
        self.scale = [jnp.ones((N_features, 1, rank)) / rank]
        self.scale += [jnp.ones((N_features, rank, 1, rank)) / (2*rank) for _ in range(d-2)] 
        self.scale += [jnp.ones((N_features, rank, 1)) / rank]

    def __call__(self, v):
        v = [v[0] / jnp.linalg.norm(v[0], axis=1, keepdims=True, ord=jnp.inf)] + tree_map(lambda x: x / jnp.linalg.norm(x, axis=2, keepdims=True, ord=jnp.inf), v[1:])
        v = tree_map(lambda a, b: a*b, v, self.scale)
        return v

class TT_FNO(eqx.Module):
    tokenizer: eqx.Module
    encoder: eqx.Module
    kernel: jnp.array
    MLPs: eqx.Module
    decoder: jnp.array
    tt_norm: eqx.Module

    def __init__(self, N_modes, N_features, D, N_layers, rank, key, N_MLP=2, dtype=jnp.complex64, tokenizer="tt", tt_norm="id"):
        keys = random.split(key, 3 + N_layers + 1)
        self.encoder = random.normal(keys[0], (N_features[2], N_features[1], N_features[0], D), dtype=dtype) * jnp.sqrt(1/(N_features[1]*N_features[0]*D*N_features[2]))
        if tokenizer == "tt":
            self.tokenizer = tt_tokenizer.TT_tokenizer(rank[0], N_modes[0], N_features[1], D, keys[1])
        elif tokenizer == "Kronecker":
            self.tokenizer = Kronecker_tokenizer.Kronecker_tokenizer(rank[0], N_modes[0], N_features[1], D, keys[1])
        self.kernel = random.normal(keys[2], (N_layers, N_features[2], N_features[2], N_modes[1]), dtype=dtype)*jnp.sqrt(2/N_features[2])
        self.MLPs = [MLP.MLP(N_features[2], 2, key) for key in keys[3:N_layers+3]]
        self.decoder = random.normal(keys[-1], (N_features[2], D, N_features[-1], rank[1], rank[1]), dtype=dtype) * jnp.sqrt(1/N_features[2]) * (1/rank[1]) * (1/rank[1])**(1/D)
        if tt_norm == "id":
            self.tt_norm = eqx.nn.Identity()
        else:
            self.tt_norm = tt_layer_norm(N_features[-1], rank[1], D)
    
    def __call__(self, u, x):
        x_shapes = [u[0].shape[1]] + tree_map(lambda x: x.shape[2], u[1:])
        u = tree_map(lambda a, b: jnp.concatenate([a, b], 0), u, x)
        tokens = self.tokenizer(u, max(x_shapes))
        tokens = dot_general(self.encoder, tokens, (((1, 2, 3), (0, 1, 2)), ((), ())))
        for i in range(self.kernel.shape[0]):
            u = gelu(self.spectral_conv(tokens, self.kernel[i], max(x_shapes)))
            u = self.MLPs[i].call_1d(u)
            tokens += jnp.fft.rfft(u, axis=1, norm="ortho")
        v = jnp.moveaxis(dot_general(self.decoder, tokens, (((0,), (0,)), ((), ()))), 4, 3)
        v = [jnp.fft.irfft(v[0][:, 0], axis=1, n=x_shapes[0], norm="ortho")] + tree_map(lambda x, s: jnp.fft.irfft(x, axis=2, n=s, norm="ortho"), [*v[1:-1]], x_shapes[1:-1]) + [jnp.fft.irfft(v[-1][..., 0], axis=2, n=x_shapes[-1], norm="ortho")]
        v = self.tt_norm(v)
        return v

    def ivp_call(self, u, x):
        v_ = jnp.zeros((u[-1].shape[0], u[-1].shape[1], x[-1].shape[2])) + jnp.expand_dims(u[-1], u[-1].ndim)
        v = u[:-1] + [v_]
        return self.__call__(v, x)

    def spectral_conv(self, v, A, N):
        v = dot_general(A, v[:, :A.shape[2]], (((1,), (0,)), ((2,), (1,)))).T
        v = jnp.fft.irfft(v, axis=1, n=N, norm="ortho")
        return v