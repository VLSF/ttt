import jax.numpy as jnp
import equinox as eqx

from jax import random
from jax.tree_util import tree_map

from ttt.architectures import TTT, FFNO, TT_FNO, TTNO, p1TTNO

def test_TT_FNO():
    rank = [20, 30]
    N_modes = [45, 16]
    N_layers = 3
    N_x = 100
    N_features_0 = 2
    D = 5
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features_0, N_x, rank[0]))]
    cores += [random.normal(key, (N_features_0, rank[0], N_x, rank[0]))]*(D-2)
    cores += [random.normal(key, (N_features_0, rank[0], N_x))]
    coords = random.normal(key, (D, 1, N_x//2+1), dtype=jnp.complex64)
    
    coords = [random.normal(key, (1, N_x, rank[0]))]
    coords += [random.normal(key, (1, rank[0], N_x, rank[0]))]*(D-2)
    coords += [random.normal(key, (1, rank[0], N_x))]
    
    N_features = [cores[0].shape[0] + coords[0].shape[0], 12, 32, 4]
    
    model = TT_FNO.TT_FNO(N_modes, N_features, D, N_layers, rank, key)
    shapes = [(N_features[-1], N_x, rank[-1]),] + [(N_features[-1], rank[-1], N_x, rank[-1]) for _ in range((D-2))] + [(N_features[-1], rank[-1], N_x),]
    shapes_ = tree_map(jnp.shape, model(cores, coords))
    compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
    assert sum(compare_shapes) == len(compare_shapes)

def test_TT_FNO_variable_Nx():
    rank = [20, 30]
    N_modes = [45, 16]
    N_layers = 3
    N_x = [101, 112, 97, 99, 102]
    N_features_0 = 2
    D = len(N_x)
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features_0, N_x[0], rank[0]))]
    cores += [random.normal(key, (N_features_0, rank[0], n_x, rank[0])) for n_x in N_x[1:-1]]
    cores += [random.normal(key, (N_features_0, rank[0], N_x[-1]))]
    
    coords = [random.normal(key, (1, N_x[0], rank[0]))]
    coords += [random.normal(key, (1, rank[0], n_x, rank[0])) for n_x in N_x[1:-1]]
    coords += [random.normal(key, (1, rank[0], N_x[-1]))]
    
    N_features = [cores[0].shape[0] + coords[0].shape[0], 12, 32, 4]

    for tokenizer in ["Kronecker", "tt"]:
        model = TT_FNO.TT_FNO(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer)
        shapes = [(N_features[-1], N_x[0], rank[-1]),] + [(N_features[-1], rank[-1], n_x, rank[-1]) for n_x in N_x[1:-1]] + [(N_features[-1], rank[-1], N_x[-1]),]
        shapes_ = tree_map(jnp.shape, model(cores, coords))
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)

def test_TT_FNO_variable_Nx_small_modes():
    rank = [20, 30]
    N_modes = [45, 16]
    N_layers = 3
    N_x = [37, 41, 22, 30, 11]
    N_features_0 = 2
    D = len(N_x)
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features_0, N_x[0], rank[0]))]
    cores += [random.normal(key, (N_features_0, rank[0], n_x, rank[0])) for n_x in N_x[1:-1]]
    cores += [random.normal(key, (N_features_0, rank[0], N_x[-1]))]
    
    coords = [random.normal(key, (1, N_x[0], rank[0]))]
    coords += [random.normal(key, (1, rank[0], n_x, rank[0])) for n_x in N_x[1:-1]]
    coords += [random.normal(key, (1, rank[0], N_x[-1]))]
    
    N_features = [cores[0].shape[0] + coords[0].shape[0], 12, 32, 4]

    for tokenizer in ["Kronecker", "tt"]:
        model = TT_FNO.TT_FNO(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer)
        shapes = [(N_features[-1], N_x[0], rank[-1]),] + [(N_features[-1], rank[-1], n_x, rank[-1]) for n_x in N_x[1:-1]] + [(N_features[-1], rank[-1], N_x[-1]),]
        shapes_ = tree_map(jnp.shape, model(cores, coords))
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)

def test_TTT():
    rank = 20
    N_modes = 31
    N_layers = 3
    N_x = 100
    N_features_0 = 2
    D = 5
    
    key = random.PRNGKey(11)
    cores = [random.normal(key, (N_features_0, N_x, rank))]
    cores += [random.normal(key, (N_features_0, rank, N_x, rank))]*(D-2)
    cores += [random.normal(key, (N_features_0, rank, N_x))]
    coords = random.normal(key, (D, 1, N_x//2+1), dtype=jnp.complex64)

    coords = [random.normal(key, (1, N_x, rank))]
    coords += [random.normal(key, (1, rank, N_x, rank))]*(D-2)
    coords += [random.normal(key, (1, rank, N_x))]

    N_features = [cores[0].shape[0] + coords[0].shape[0], 12, 32, 4]
    shapes = [(4, 100, 20), (4, 20, 100, 20), (4, 20, 100, 20), (4, 20, 100, 20), (4, 20, 100)]
    
    for tokenizer in ["tt", "Kronecker"]:
        for attention in ["c", "x"]:
            if attention != "x":
                for layer_norm_1 in ["c", "cf", "c2", "i"]:
                    model = TTT.TTT(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer, attention=attention, layer_norm_1=layer_norm_1)
                    shapes_ = tree_map(jnp.shape, model(cores, coords))
                    compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
                    assert sum(compare_shapes) == len(compare_shapes)
            if attention == "x":
                for layer_norm_1 in ["c", "cf", "c2", "i"]:
                    for layer_norm_2 in ["x", "i"]:
                        model = TTT.TTT(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer, attention=attention, layer_norm_1=layer_norm_1, layer_norm_2=layer_norm_2)
                        shapes_ = tree_map(jnp.shape, model(cores, coords))
                        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
                        assert sum(compare_shapes) == len(compare_shapes)

def test_FFNO():
    N_layers = 4
    N_features_0 = 3
    N_modes = 12
    D = 3
    N_x = 100
    
    key = random.PRNGKey(11)
    features = random.normal(key, [N_features_0,] + [N_x,]*D)
    coordinates = random.normal(key, [1,] + [N_x,]*D)
    
    N_features = [features.shape[0]+coordinates.shape[0], 32, 2]
    
    shape = tuple([N_features[-1],] + [N_x,]*D)
    model = FFNO.FFNO(N_layers, N_features, N_modes, D, key)
    output = model(features, coordinates)
    assert output.shape == shape

def test_TTNO_2d():
    r_in = 7
    N = [119, 31]
    N_in = 3
    key = random.PRNGKey(11)
    u_in = [random.normal(key, (N_in, N[0], r_in)), random.normal(key, (N_in, r_in, N[1]))]
    x = [random.normal(key, (2, N[0], r_in)), random.normal(key, (2, r_in, N[1]))]
    
    N_modes = [24, 32]
    N_features = [u_in[0].shape[0] + x[0].shape[0], 14, 28, 3]
    D = 2
    N_layers = 4
    rank = [30, 15]
    shapes = [(3, 119, 15), (3, 15, 31)]
    for tokenizer in ["1", "2"]:
        model = TTNO.TTNO(N_modes, N_features, D, N_layers, rank, tokenizer, key)
        res = model(u_in, x)
        shapes_ = tree_map(jnp.shape, res)
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)

def test_TTNO():
    r_in = 4
    N = [119, 17, 45, 19, 23]
    d = len(N)
    N_in = 2
    key = random.PRNGKey(27)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    shapes = [(d, N[0], r_in)] + [(d, r_in, n, r_in) for n in N[1:-1]] + [(d, r_in, N[-1])]
    x = [jnp.ones(s) for s in shapes]
    
    N_modes = [24, 32]
    N_features = [u_in[0].shape[0] + x[0].shape[0], 14, 28, 3]
    N_layers = 4
    rank = [30, 15]
    shapes = [(N_features[-1], N[0], rank[-1])] + [(N_features[-1], rank[-1], n, rank[-1]) for n in N[1:-1]] + [(N_features[-1], rank[-1], N[-1])]
    for tokenizer in ["1", "2"]:
        model = TTNO.TTNO(N_modes, N_features, d, N_layers, rank, tokenizer, key)
        res = model(u_in, x)
        shapes_ = tree_map(jnp.shape, res)
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)

def test_p1TTNO():
    r_in = 4
    N = [119, 17, 45, 19, 23]
    d = len(N)
    N_in = 2
    key = random.PRNGKey(27)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    shapes = [(d, N[0], r_in)] + [(d, r_in, n, r_in) for n in N[1:-1]] + [(d, r_in, N[-1])]
    x = [jnp.ones(s) for s in shapes]
    
    N_modes = [51, 51, 16]
    N_features = [u_in[0].shape[0] + x[0].shape[0], 14, 28, 3]
    N_layers = 4
    rank = [30, 15]
    shapes = [(N_features[-1], N[0], rank[-1])] + [(N_features[-1], rank[-1], n, rank[-1]) for n in N[1:-1]] + [(N_features[-1], rank[-1], N[-1])]
    for tokenizer in ["1", "2"]:
        model = p1TTNO.p1TTNO(N_modes, N_features, d, N_layers, rank, tokenizer, key)
        res = model(u_in, x)
        shapes_ = tree_map(jnp.shape, res)
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)