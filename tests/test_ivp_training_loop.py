import jax.numpy as jnp
import equinox as eqx
import optax

from jax import random
from jax.tree_util import tree_map

from ttt.architectures import TT_FNO, FFNO


def test_ivp_call_FFNO():
    key = random.PRNGKey(11)
    N_x, N_y, N_t = 111, 97, 22
    N_features = 3
    N_targets = 2
    features = random.normal(key, (N_features, N_x, N_y))
    coordinates = random.normal(key, (3, N_x, N_y, N_t))
    targets = random.normal(key, (N_targets, N_x, N_y, N_t))
    
    N_layers = 3
    N_modes = 25
    N_features = [features.shape[0] + coordinates.shape[0], 11, targets.shape[0]]
    D = coordinates.ndim - 1
    model = FFNO.FFNO(N_layers, N_features, N_modes, D, key)
    res = model.ivp_call(features, coordinates)
    assert targets.shape == res.shape
    
def test_ivp_call_TT_FNO():
    key = random.PRNGKey(11)
    N_x, N_y, N_t = 111, 97, 22
    N_features = 3
    N_targets = 2
    r = 10
    features = [random.normal(key, (N_features, N_x, r)), random.normal(key, (N_features, r, N_y, r)), random.normal(key, (N_features, r, N_t))[:, :, 0]]
    coordinates = [random.normal(key, (3, N_x, r)), random.normal(key, (3, r, N_y, r)), random.normal(key, (3, r, N_t))]
    targets = [random.normal(key, (N_targets, N_x, r)), random.normal(key, (N_targets, r, N_y, r)), random.normal(key, (N_targets, r, N_t))]
    N_layers = 3
    N_features_0 = 2
    rank = [20, 30]
    N_modes = [5, 16]
    N_features = [features[0].shape[0] + coordinates[0].shape[0], 11, 11, targets[0].shape[0]]
    D = coordinates[0].shape[0]
    shapes = [(2, 111, 30), (2, 30, 97, 30), (2, 30, 22)]
    for tokenizer in ["tt", "Kronecker"]:
        model = TT_FNO.TT_FNO(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer)
        res = model.ivp_call(features, coordinates)
        shapes_ = tree_map(jnp.shape, res)
        compare_shapes = tree_map(lambda a, b: a == b, shapes_, shapes, is_leaf=lambda x: type(x) == tuple)
        assert sum(compare_shapes) == len(compare_shapes)