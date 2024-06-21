import jax.numpy as jnp

from jax import vmap
from jax.lax import scan
from ttt.tt import TT_from_dense, TT_orth

def dense_dense(features, targets, global_features):
    D = features.ndim
    features_norm = jnp.max(jnp.abs(features), axis=[*filter(lambda x: x !=1, range(features.ndim))], keepdims=True)
    targets_norm = jnp.max(jnp.abs(targets), axis=[*filter(lambda x: x !=1, range(targets.ndim))], keepdims=True)
    global_features_norm = jnp.max(jnp.abs(global_features), axis=[*filter(lambda x: x != 0, range(global_features.ndim))], keepdims=True)
    return features / features_norm, targets / targets_norm, global_features / global_features_norm

def dense_TT(features, targets, global_features, r, orth=False):
    features_, targets_, global_features_ = dense_dense(features, targets, global_features)
    if orth:
        get_tt = lambda carry, field: (carry, TT_orth(vmap(TT_from_dense, in_axes=(0, None))(field, r)))
    else:
        get_tt = lambda carry, field: (carry, vmap(TT_from_dense, in_axes=(0, None))(field, r))
    features_ = scan(get_tt, None, features_)[1]
    targets_ = scan(get_tt, None, targets_)[1]
    global_features_ = vmap(TT_from_dense, in_axes=(0, None))(global_features_, r)
    return features_, targets_, global_features_

def dense_dense_ivp(targets, global_features):
    D = features.ndim
    targets_norm = jnp.max(jnp.abs(targets), axis=[*filter(lambda x: x !=1, range(targets.ndim))], keepdims=True)
    global_features_norm = jnp.max(jnp.abs(global_features), axis=[*filter(lambda x: x != 0, range(global_features.ndim))], keepdims=True)
    return targets / targets_norm, global_features / global_features_norm

def dense_TT_ivp(targets, global_features, r, orth=False):
    targets_, global_features_ = dense_dense_ivp(targets, global_features)
    if orth:
        get_tt = lambda carry, field: (carry, TT_orth(vmap(TT_from_dense, in_axes=(0, None))(field, r)))
    else:
        get_tt = lambda carry, field: (carry, vmap(TT_from_dense, in_axes=(0, None))(field, r))
    targets_ = scan(get_tt, None, targets_)[1]
    global_features_ = vmap(TT_from_dense, in_axes=(0, None))(global_features_, r)
    return targets_, global_features_