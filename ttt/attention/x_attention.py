import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general
from jax.nn import softmax
from ttt import layer_norm
from ttt.architectures import MLP

class x_attention(eqx.Module):
    layer_norm: list
    QKV: jnp.array
    MLP: eqx.Module

    def __init__(self, N_features, N_modes, N_MLP, key, layer_norm_1="c", layer_norm_2="x", dtype=jnp.complex64):
        keys = random.split(key)
        if layer_norm_1 == "c":
            self.layer_norm = [layer_norm.layer_norm_c(N_features, N_modes), ]
        elif layer_norm_1 == "cf":
            self.layer_norm = [layer_norm.layer_norm_cf(N_features, N_modes), ]
        elif layer_norm_1 == "c2":
            self.layer_norm = [layer_norm.layer_norm_c2(N_features, N_modes), ]
        else:
            self.layer_norm = [eqx.nn.Identity(), ]
        if layer_norm_2 == "x":
            self.layer_norm += [layer_norm.layer_norm_x(N_features, N_modes),]
        else:
            self.layer_norm += [eqx.nn.Identity(), ]
        self.QKV = random.normal(keys[0], (3, N_features, N_features, N_modes), dtype=dtype) * jnp.sqrt(1/N_features)
        self.MLP = MLP.MLP(N_features, N_MLP, keys[1])

    def __call__(self, tokens):
        tokens_ = self.layer_norm[0](tokens[:, :, :self.QKV.shape[-1]])
        qkv = dot_general(self.QKV, tokens_, (((2,), (1,)), ((3,), (2,))))
        qk = softmax(dot_general(jnp.conj(qkv[:, 0]), qkv[:, 1], (((1,), (1,)), ((0,), (0,)))), axis=1)
        qk = jnp.fft.irfft(qk, axis=0, n=tokens.shape[2]*2 - 2)
        v = jnp.fft.irfft(qkv[:, 2], axis=0, n=tokens.shape[2]*2 - 2)
        v = jnp.transpose(dot_general(v, qk, (((2,), (1,)), ((0,), (0,)))), (2, 1, 0))
        tokens = jnp.fft.irfft(tokens, axis=2, n=tokens.shape[2]*2 - 2) + v
        tokens_ = self.MLP(self.layer_norm[1](tokens))
        tokens = tokens + tokens_ 
        tokens = jnp.fft.rfft(tokens, axis=2)
        return tokens