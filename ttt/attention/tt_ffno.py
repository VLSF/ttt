import jax.numpy as jnp
import equinox as eqx

from jax.lax import dot_general
from jax import random, vmap
from ttt import tt_tokenizer, Kronecker_tokenizer, TT_add_compress
from jax.nn import gelu

def normalize_conv(A):
    A = eqx.tree_at(lambda x: x.weight, A, A.weight*jnp.sqrt(2/A.weight.shape[1]))
    A = eqx.tree_at(lambda x: x.bias, A, jnp.zeros_like(A.bias))
    return A

class MLP(eqx.Module):
    convs: list

    def __init__(self, N_features, N_layers, key):
        keys = random.split(key, N_layers)
        self.convs = [normalize_conv(eqx.nn.Conv(1, N_features, N_features, 1, key=key)) for key in keys]
    
    def __call__(self, u):
        for conv in self.convs:
            u = gelu(vmap(conv)(u))
        return u

class TT_FFNO(eqx.Module):
    tokenizer: eqx.Module
    MLP: eqx.Module
    decoder: eqx.Module
    A: jnp.array

    def __init__(self, rank, N_modes, N_features, D, key, N_MLP=2, tokenizer="TT", dtype=jnp.complex64):
        keys = random.split(key, 3)
        if tokenizer == "TT":
            self.tokenizer = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features, D, keys[0])
        else:
            self.tokenizer = Kronecker_tokenizer.Kronecker_tokenizer(N_modes, N_features, D, keys[0])
        self.A = random.normal(keys[1], [N_features, N_features, N_modes, D], dtype=dtype)*jnp.sqrt(2/N_features)
        self.MLP = MLP(N_features, N_MLP, keys[2])
        self.decoder = normalize_conv(eqx.nn.Conv(1, N_features, N_features*rank**2, 1, key=key))

    def __call__(self, u):
        v = self.tokenizer(u, self.A.shape[2])
        v = self.spectral_conv(v, self.A, u[0].shape[1])
        v = self.MLP(v)
        v = vmap(self.decoder)(v)
        v = v.reshape(v.shape[0], u[0].shape[0], u[0].shape[2], u[0].shape[2], -1)
        v = jnp.transpose(v, (0, 1, 2, 4, 3))
        v = [v[0][:, 0]] + [*v[1:-1]] + [v[-1][..., 0]]
        u = TT_add_compress(u, v)
        return u 

    def spectral_conv(self, v, A, N):
        u = []
        for i in range(A.shape[-1]):
            u_ = dot_general(A[:, :, :, i], v[i], (((1,), (0,)), ((2, ), (1, )))).T
            u_ = jnp.fft.irfft(u_, axis=1, n=N)
            u.append(u_)
        u = jnp.stack(u)
        return u