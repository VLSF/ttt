import jax.numpy as jnp
import equinox as eqx

class layer_norm_x(eqx.Module):
    mu: jnp.array
    sigma: jnp.array

    def __init__(self, N_features, N_modes):
        self.mu = jnp.zeros((1, N_features, 1))
        self.sigma = jnp.ones((1, N_features, 1))

    def __call__(self, tokens, reg=1e-6):
        mean = jnp.mean(tokens, axis=(1,), keepdims=True)
        std = jnp.sqrt(jnp.var(tokens, axis=(1,), keepdims=True))
        tokens = ((tokens - mean)/(std + reg))*self.sigma + self.mu
        return tokens

class layer_norm_c(eqx.Module):
    mu: jnp.array
    sigma: jnp.array

    def __init__(self, N_features, N_modes, dtype=jnp.complex64):
        self.mu = jnp.zeros((1, N_features, N_modes), dtype=dtype)
        self.sigma = jnp.ones((1, N_features, N_modes), dtype=dtype)

    def __call__(self, tokens, reg=1e-6):
        mean = jnp.mean(tokens, axis=(1,), keepdims=True)
        std = jnp.sqrt(jnp.var(tokens, axis=(1,), keepdims=True))
        tokens = (tokens - mean)/(std + reg)
        tokens = tokens.at[:, :, :self.mu.shape[2]].set(tokens[:, :, :self.mu.shape[2]]*self.sigma + self.mu)
        return tokens

class layer_norm_cf(eqx.Module):
    mu: jnp.array
    sigma: jnp.array

    def __init__(self, N_features, N_modes, dtype=jnp.complex64):
        self.mu = jnp.zeros((1, N_features, N_modes), dtype=dtype)
        self.sigma = jnp.ones((1, N_features, N_modes), dtype=dtype)

    def __call__(self, tokens, reg=1e-6):
        mean = jnp.mean(tokens, axis=(1, 2), keepdims=True)
        std = jnp.sqrt(jnp.var(tokens, axis=(1, 2), keepdims=True))
        tokens = (tokens - mean)/(std + reg)
        tokens = tokens.at[:, :, :self.mu.shape[2]].set(tokens[:, :, :self.mu.shape[2]]*self.sigma + self.mu)
        return tokens

class layer_norm_c2(eqx.Module):
    mu: jnp.array
    sigma: jnp.array

    def __init__(self, N_features, N_modes, dtype=jnp.complex64):
        self.mu = jnp.zeros((1, N_features, 1), dtype=dtype)
        self.sigma = jnp.ones((1, N_features, 1), dtype=dtype)

    def __call__(self, tokens, reg=1e-6):
        mean = jnp.mean(tokens, axis=(1,), keepdims=True)
        std = jnp.sqrt(jnp.var(tokens, axis=(1,), keepdims=True))
        tokens = (tokens - mean)/(std + reg)
        tokens = tokens*self.sigma + self.mu
        return tokens