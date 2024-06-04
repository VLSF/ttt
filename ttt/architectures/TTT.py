import jax.numpy as jnp
import equinox as eqx

from jax import random, vmap
from jax.lax import dot_general
from jax.tree_util import tree_map

from ttt.tokenizers import tt_tokenizer, Kronecker_tokenizer
from ttt.attention import c_attention, c_flatten_attention, x_attention
from ttt.architectures import MLP
from ttt import layer_norm

class TT_encoder(eqx.Module):
    A: jnp.array
    b: jnp.array

    def __init__(self, N_in, N_out, key):
        self.A = random.normal(key, (N_out, N_in)) *jnp.sqrt(1/N_in)
        self.b = jnp.zeros((N_out, 1, 1))

    def __call__(self, u):
        res = [dot_general(self.A, u[0], (((1,), (0,)), ((), ()))) + self.b]
        res += tree_map(lambda x: dot_general(self.A, x, (((1,), (0,)), ((), ()))) + jnp.expand_dims(self.b, 1), u[1:-1])
        res += [dot_general(self.A, u[-1], (((1,), (0,)), ((), ()))) + self.b]
        return res

class TTT(eqx.Module):
    tokenizer: eqx.Module
    attention: list
    encoder: eqx.Module
    decoder: eqx.Module

    def __init__(self, N_modes, N_features, D, N_layers, rank, key, N_MLP=2, tokenizer="tt", attention="c", layer_norm_1="c", layer_norm_2="x"):
        keys = random.split(key, 2 + N_layers + 1)
        self.encoder = TT_encoder(N_features[0], N_features[1], keys[0])
        if tokenizer == "tt":
            self.tokenizer = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features[1], D, keys[1])
        elif tokenizer == "Kronecker":
            self.tokenizer = Kronecker_tokenizer.Kronecker_tokenizer(N_modes, N_features[1], D, keys[1])
        if attention == "c":
            self.attention = [c_attention.c_attention(N_features[1], N_modes, N_MLP, key, layer_norm=layer_norm_1) for key in keys[2:N_layers+2]]
        else:
            self.attention = [x_attention.x_attention(N_features[1], N_modes, N_MLP, key, layer_norm_1=layer_norm_1, layer_norm_2=layer_norm_2) for key in keys[2:N_layers+2]]
        self.decoder = MLP.normalize_conv(eqx.nn.Conv(1, N_features[1], N_features[-1]*rank**2, 1, key=key))
    
    def __call__(self, u, x):
        u = tree_map(lambda a, b: jnp.concatenate([a, b], 0), u, x)
        u = self.encoder(u)
        tokens = self.tokenizer(u, u[0].shape[1])
        for attention in self.attention:
            tokens = attention(tokens)
        tokens = jnp.fft.irfft(tokens, axis=2, n=u[0].shape[1])
        tokens = vmap(self.decoder)(tokens)
        v = tokens.reshape(tokens.shape[0], -1, u[0].shape[2], u[0].shape[2], u[0].shape[1])
        v = jnp.transpose(v , (0, 1, 2, 4, 3))
        v = [v[0][:, 0]] + [*v[1:-1]] + [v[-1][..., 0]]
        return v