import jax.numpy as jnp

from jax.tree_util import tree_map
from jax import  vmap, config
from ttt.tt import (
    TT_from_dense,
    TT_evaluate,
    TT_evaluate_at,
    TT_orth,
    TT_svd,
    TT_concatenate,
    TT_filter_cores,
    TT_add_compress,
    TT_contraction,
    TT_add
)

config.update("jax_enable_x64", True)

def TT_get_example():
    x = jnp.linspace(0, 1, 50)
    y = jnp.linspace(0, 1, 35)
    z = jnp.linspace(0, 1, 17)
    t = jnp.linspace(0, 1, 21)
    X, Y, Z, T = jnp.meshgrid(x, y, z, t, indexing="ij")
    f = jnp.cos(3*jnp.pi*X)*T - jnp.sin(jnp.pi*(Y + 3*Z))*(1-T)
    g = jnp.sin(jnp.pi*X)*Y + Z*T
    rho = jnp.tanh(jnp.pi*X)*Y + X*Z*T
    stacked_func = jnp.stack([f, g, rho])
    
    r = 20
    TT_cores_f = TT_from_dense(f, r)
    TT_cores_g = TT_from_dense(g, r)
    TT_cores_rho = TT_from_dense(rho, r)
    
    TT_cores = tree_map(lambda a, b, c: jnp.stack([a, b, c]), TT_cores_f, TT_cores_g, TT_cores_rho)
    return TT_cores, stacked_func

def test_TT_from_dense():
    TT_cores, stacked_func = TT_get_example()
    shapes_ = tree_map(jnp.shape, TT_cores)
    shapes = [(3, 50, 20), (3, 20, 35, 20), (3, 20, 17, 20), (3, 20, 21)]
    compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
    assert sum(compare_shapes) == len(compare_shapes)

def test_TT_evaluate():
    TT_cores, stacked_func = TT_get_example()
    res = TT_evaluate(TT_cores)
    error = jnp.linalg.norm((res - stacked_func).reshape(res.shape[0], -1), axis=1) / jnp.linalg.norm((stacked_func).reshape(res.shape[0], -1), axis=1)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_orth():
    TT_cores, stacked_func = TT_get_example()
    TT_cores_orth = TT_orth(TT_cores)
    res = TT_evaluate(TT_cores_orth)
    error = jnp.linalg.norm((res - stacked_func).reshape(res.shape[0], -1), axis=1) / jnp.linalg.norm((stacked_func).reshape(res.shape[0], -1), axis=1)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_svd():
    TT_cores, stacked_func = TT_get_example()
    TT_cores_svd, sigmas = TT_svd(TT_cores)
    res = TT_evaluate(TT_cores_svd)
    error = jnp.linalg.norm((res - stacked_func).reshape(res.shape[0], -1), axis=1) / jnp.linalg.norm((stacked_func).reshape(res.shape[0], -1), axis=1)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_add_compress():
    TT_cores, stacked_func = TT_get_example()
    TT_added = TT_add_compress(TT_cores, TT_cores)
    res = TT_evaluate(TT_added)
    error = jnp.linalg.norm((res - 2*stacked_func).reshape(res.shape[0], -1), axis=1) / jnp.linalg.norm((2*stacked_func).reshape(res.shape[0], -1), axis=1)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_contraction():
    TT_cores, stacked_func = TT_get_example()
    res = vmap(TT_contraction, in_axes=(0, 0))(TT_cores, TT_cores)
    res_ = jnp.sum((stacked_func**2).reshape(stacked_func.shape[0], -1), axis=1)
    error = jnp.abs(res - res_) / jnp.abs(res_)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_evaluate_at():
    TT_cores, stacked_func = TT_get_example()
    indices = jnp.array([
        [0, 1, 35, 17],
        [33, 2, 27, 11]
    ])
    
    res = vmap(TT_evaluate_at, in_axes=(None, 0), out_axes=1)(TT_cores, indices)
    vals = stacked_func[:, indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]]
    error = jnp.mean(jnp.abs(res - vals), axis=1)
    assert jnp.allclose(error, jnp.zeros_like(error), atol=1e-12)

def test_TT_add():
    TT_cores, stacked_func = TT_get_example()
    TT_cores_x2 = vmap(TT_add, in_axes=(0, 0))(TT_cores, TT_cores)
    res = TT_evaluate(TT_cores_x2)
    error = jnp.linalg.norm((res - 2*stacked_func).reshape(-1,)) / jnp.linalg.norm((2*stacked_func).reshape(-1,))
    assert error.item() <= 1e-12