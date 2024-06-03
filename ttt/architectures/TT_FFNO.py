import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.tree_util import tree_map
from ttt.attention import tt_ffno
from ttt.architectures import TTT

class TT_FFNO(eqx.Module):
    attention: list
    encoder: eqx.Module
    decoder: eqx.Module

    def __init__(self, N_modes, N_features, D, N_layers, rank, key, N_MLP=2, tokenizer="tt"):
        keys = random.split(key, 1 + N_layers + 1)
        self.encoder = TTT.TT_encoder(N_features[0], N_features[1], keys[0])
        tokenizer = "TT" if tokenizer == "tt" else "Kronecker"
        self.attention = [tt_ffno.TT_FFNO(rank, N_modes, N_features[1], D, key, tokenizer=tokenizer) for key in keys[1:N_layers+1]]
        self.decoder = TTT.TT_encoder(N_features[1], N_features[2], keys[-1])
    
    def __call__(self, u, x):
        u = tree_map(lambda a, b: jnp.concatenate([a, b], 0), u, x)
        u = self.encoder(u)
        for attention in self.attention:
            u = attention(u)
        u = self.decoder(u)
        return u