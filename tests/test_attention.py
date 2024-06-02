import jax.numpy as jnp

from jax.tree_util import tree_map
from jax import  vmap, random
from ttt import tt_ffno

def test_tt_ffno():
    rank = 20
    N_modes = 32
    N_x = 100
    N_features = 21
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = tt_ffno.TT_FFNO(rank, N_modes, N_features, D, key, tokenizer="TT")
    cores_1 = model(cores)
    model = tt_ffno.TT_FFNO(rank, N_modes, N_features, D, key, tokenizer="Kronecker")
    cores_2 = model(cores)
    
    shapes = tree_map(jnp.shape, cores)
    shapes_1 = tree_map(jnp.shape, cores_1)
    shapes_2 = tree_map(jnp.shape, cores_2)
    compare_shapes_1 = tree_map(lambda a, b: a == b, shapes_1, shapes, is_leaf=lambda x: type(x) == tuple)
    compare_shapes_2 = tree_map(lambda a, b: a == b, shapes_2, shapes, is_leaf=lambda x: type(x) == tuple)
    assert sum(compare_shapes_1) == len(compare_shapes_1) and sum(compare_shapes_2) == len(compare_shapes_2)

