import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.lax import dot_general
from jax.nn import softmax
from ttt import layer_norm
from ttt.architectures import MLP

class c_flatten_attention(eqx.Module):
    layer_norm: list
    QKV: jnp.array
    MLP: eqx.Module

    def __init__(self, N_features, N_modes, N_MLP, key, layer_norm="c"):
        keys = random.split(key)
        if layer_norm == "c":
            self.layer_norm = [layer_norm.layer_norm_c(N_features, N_modes), layer_norm.layer_norm_c(N_features, N_modes)]
        elif layer_norm == "cf":
            self.layer_norm = [layer_norm.layer_norm_cf(N_features, N_modes), layer_norm.layer_norm_cf(N_features, N_modes)]
        elif layer_norm == "c2":
            self.layer_norm = [layer_norm.layer_norm_c2(N_features, N_modes), layer_norm.layer_norm_c2(N_features, N_modes)]
        else:
            self.layer_norm = [eqx.nn.Identity(), eqx.nn.Identity()]
        self.QKV = random.normal(keys[0], (3, N_features*N_modes, N_features*N_modes)) * jnp.sqrt(1/(N_features*N_modes))
        self.MLP = MLP.MLP(N_features, N_MLP, keys[1])

    def __call__(self, tokens):
        tokens_ = self.layer_norm[0](tokens[:, :, : (self.QKV.shape[-1]//tokens.shape[1])])
        tokens_ = tokens_.reshape(tokens_.shape[0], -1)
        qkv = dot_general(self.QKV, tokens_, (((2,), (1,)), ((), ())))
        qk = softmax(dot_general(jnp.conj(qkv[0]), qkv[1], (((0,), (0,)), ((), ()))), axis=1)
        v = jnp.transpose(dot_general(qkv[2], qk, (((1,), (1,)), ((), ())))).reshape(tokens.shape[0], tokens.shape[1], -1)
        tokens = tokens.at[:, :, :v.shape[-1]].set(tokens[:, :, :v.shape[-1]] + v)
        tokens_ = jnp.fft.irfft(self.layer_norm[1](tokens), axis=2, n=tokens.shape[2]*2 - 2)
        tokens_ = self.MLP(tokens_)
        tokens = tokens + jnp.fft.rfft(tokens_, axis=2)
        return tokens