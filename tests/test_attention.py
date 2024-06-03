import jax.numpy as jnp

from jax.tree_util import tree_map
from jax import  vmap, random
from ttt.attention import tt_ffno
from ttt.attention import c_attention, c_flatten_attention, x_attention
from ttt.tokenizers import tt_tokenizer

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
    shapes = tree_map(jnp.shape, cores)
    for tokenizer in ["TT", "Kronecker"]:
        model = tt_ffno.TT_FFNO(rank, N_modes, N_features, D, key, tokenizer="TT")
        cores_ = model(cores)
        shapes_ =  tree_map(jnp.shape, cores_)
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)

def test_c_attention():
    rank = 20
    N_modes = 32
    N_x = 100
    N_features = 21
    N_MLP = 2
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features, D, key)
    
    tokens = model(cores, 51)

    for layer_norm in ["i", "c", "cf", "c2"]:
        model = c_attention.c_attention(tokens.shape[1], N_modes, N_MLP, key, layer_norm="i")
        tokens_ = model(tokens)
        assert tokens.shape == tokens_.shape

def test_c_flatten_attention():
    rank = 20
    N_modes = 32
    N_x = 100
    N_features = 21
    N_MLP = 2
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features, D, key)
    
    tokens = model(cores, 51)

    for layer_norm in ["i", "c", "cf", "c2"]:
        model = c_flatten_attention.c_flatten_attention(tokens.shape[1], N_modes, N_MLP, key, layer_norm="i")
        tokens_ = model(tokens)
        assert tokens.shape == tokens_.shape

def test_x_attention():
    rank = 20
    N_modes = 32
    N_x = 100
    N_features = 21
    N_MLP = 2
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features, D, key)
    
    tokens = model(cores, 51)

    for layer_norm_1 in ["i", "c", "cf", "c2"]:
        for layer_norm_2 in ["x", "i"]:
            model = x_attention.x_attention(tokens.shape[1], N_modes, N_MLP, key, layer_norm_1="i")
            tokens_ = model(tokens)
            assert tokens.shape == tokens_.shape
