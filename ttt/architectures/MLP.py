import jax.numpy as jnp
import equinox as eqx

from jax import random, vmap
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

    def call_1d(self, u):
        for conv in self.convs:
            u = gelu(conv(u))
        return u