import jax.numpy as jnp
import equinox as eqx
import optax

from jax import random
from jax.tree_util import tree_map
from jax.lax import scan

from ttt.architectures import TT_FNO, FFNO
from ttt.training_loops import dense_dense_ivp_loop, TT_TT_ivp_loop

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

def test_FFNO():
    N_x = 100
    N_samples = 100
    N_f = 2
    D = 2
    
    key = random.PRNGKey(11)
    targets = random.normal(key, [N_samples, N_f] + [N_x,]*D)
    coordinates = random.normal(key, [1,] + [N_x,]*D)
    
    N_layers = 4
    N_modes = 16
    N_features = [coordinates.shape[0] + targets.shape[1], 12, N_f]
    model = FFNO.FFNO(N_layers, N_features, N_modes, D, key)
    
    learning_rate = 1e-4
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 10
    N_run = 10
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: dense_dense_ivp_loop.make_step(a, b, optim)
    carry = [model, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(targets.shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, dense_dense_ivp_loop.compute_relative_error(model, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])

    assert errors.shape == (N_samples, N_f)

def test_TT_FNO():
    rank = [20, 30]
    N_modes = [45, 16]
    N_samples = 30
    N_layers = 3
    N_x = 100
    N_features_0 = 2
    N_features_t = 3
    D = 3
    
    key = random.PRNGKey(11)
    
    coords = random.normal(key, (D, 1, N_x//2+1), dtype=jnp.complex64)
    coords = [random.normal(key, (1, N_x, rank[0]))]
    coords += [random.normal(key, (1, rank[0], N_x, rank[0]))]*(D-2)
    coords += [random.normal(key, (1, rank[0], N_x))]

    targets = [random.normal(key, (N_samples, N_features_t, N_x, rank[0]))]
    targets += [random.normal(key, (N_samples, N_features_t, rank[0], N_x, rank[0]))]*(D-2)
    targets += [random.normal(key, (N_samples, N_features_t, rank[0], N_x))]
    
    N_features = [targets[0].shape[1] + coords[0].shape[0], 12, 32, N_features_t]

    for tokenizer in ["Kronecker", "tt"]:
        model = TT_FNO.TT_FNO(N_modes, N_features, D, N_layers, rank, key)
        
        learning_rate = 1e-4
        optim = optax.lion(learning_rate=learning_rate)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))
        
        N_batch = 10
        N_run = 10
        N_train = 20
        key = random.PRNGKey(11)
        ind = random.choice(key, N_train, (N_run, N_batch))
        make_step_scan = lambda a, b: TT_TT_ivp_loop.make_step(a, b, optim)
        carry = [model, coords, targets, opt_state]
        
        # training
        carry, history = scan(make_step_scan, carry, ind)
        model = carry[0]
        
        # evaluation
        ind = jnp.arange(targets[0].shape[0]).reshape(-1, N_batch)
        compute_error = lambda a, x: (None, TT_TT_ivp_loop.compute_relative_error(model, targets, coords, x))
        _, errors = scan(compute_error, None, ind)
        errors = errors.reshape(-1, errors.shape[-1])
    
        assert errors.shape == (N_samples, N_features_t)
