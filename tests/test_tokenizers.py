import jax.numpy as jnp

from jax.tree_util import tree_map
from jax import  vmap, random
from ttt.tokenizers import tt_tokenizer, Kronecker_tokenizer

def test_Kronecker_tokenizer():
    N_f = 15
    ranks = [1, 5, 7, 4, 9, 3, 1]
    F = [3, 2, 6, 7, 8]
    
    key = random.PRNGKey(11)
    
    cores = [random.normal(key, (N_f, r1, f, r2)) for r1, f, r2 in zip(ranks[:-1], F, ranks[1:])]
    cores[0] = cores[0][:, 0]
    cores[-1] = cores[-1][..., 0]
    
    P = []
    for i in range(1, 6):
        F_ = F[:i-1] + F[i:]
        params = [random.normal(key, (N_f, f)) for f in F_]
        P.append(params)
    
    l = [vmap(Kronecker_tokenizer.Kronecker_left_token, in_axes=(0, 0, 0))(cores[1:], cores[0], P[0])]
    mid = [vmap(Kronecker_tokenizer.Kronecker_mid_token, in_axes=(0, 0, 0, None))(cores[:i] + cores[i+1:], cores[i], P[i], i) for i in range(1, 4)]
    r = [vmap(Kronecker_tokenizer.Kronecker_right_token, in_axes=(0, 0, 0))(cores[:-1], cores[-1], P[-1])]
    tokens = l + mid + r
    
    shapes = [(15, 3), (15, 2), (15, 6), (15, 7), (15, 8)]
    shapes_ = tree_map(jnp.shape, tokens)
    shapes_ = tree_map(jnp.shape, tokens)
    compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
    assert sum(compare_shapes) == len(compare_shapes)

def test_Kronecker_tokenizer_model():
    rank = 20
    N_modes = 31
    N_x = 100
    N_features = 32
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = Kronecker_tokenizer.Kronecker_tokenizer(N_modes, N_features, D, key)
    
    tokens1 = model(cores, N_modes)
    shape1 = (D, N_features, N_modes)
    
    tokens2 = model(cores, N_x)
    shape2 = (D, N_features, N_x // 2 + 1)
    assert shape1 == tokens1.shape and shape2 == tokens2.shape

def test_tt_tokenizer():
    N_f = 15
    ranks = [1, 5, 7, 4, 9, 3, 1]
    F = [3, 2, 6, 7, 8]
    
    key = random.PRNGKey(11)
    
    cores = [random.normal(key, (N_f, r1, f, r2)) for r1, f, r2 in zip(ranks[:-1], F, ranks[1:])]
    cores[0] = cores[0][:, 0]
    cores[-1] = cores[-1][..., 0]
    
    P = []
    for i in range(1, 6):
        F_ = F[:i-1] + F[i:]
        params = [random.normal(key, (N_f, r1, f, r2)) for r1, f, r2 in zip(ranks[1:][:-1], F_, ranks[1:][1:])]
        params[0] = params[0][:, 0]
        params[-1] = params[-1][..., 0]
        P.append(params)
    
    l = [vmap(tt_tokenizer.get_left_token, in_axes=(0, 0, 0))(cores[1:], cores[0], P[0])]
    mid = [vmap(tt_tokenizer.get_mid_token, in_axes=(0, 0, 0, None))(cores[:i] + cores[i+1:], cores[i], P[i], i) for i in range(1, 4)]
    r = [vmap(tt_tokenizer.get_right_token, in_axes=(0, 0, 0))(cores[:-1], cores[-1], P[-1])]
    tokens = l + mid + r
    shapes = [(15, 3), (15, 2), (15, 6), (15, 7), (15, 8)]
    shapes_ = tree_map(jnp.shape, tokens)
    compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
    assert sum(compare_shapes) == len(compare_shapes)

def test_tt_tokenizer_model():
    rank = 20
    N_modes = 32
    N_x = 100
    N_features = 21
    D = 4
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features, N_x, rank))]
    cores += [random.normal(key, (N_features, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features, rank, N_x))]
    model = tt_tokenizer.TT_tokenizer(rank, N_modes, N_features, D, key)
    
    tokens1 = model(cores, N_modes)
    shape1 = (D, N_features, N_modes)
    
    tokens2 = model(cores, N_x)
    shape2 = (D, N_features, N_x // 2 + 1)
    assert shape1 == tokens1.shape and shape2 == tokens2.shape