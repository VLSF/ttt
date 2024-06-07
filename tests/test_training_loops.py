import jax.numpy as jnp
import equinox as eqx
import optax

from jax import random,vmap
from jax.tree_util import tree_map
from jax.lax import scan
from ttt.architectures import TTT, TT_FFNO, FFNO
from ttt.training_loops import FFNO_loop, TTT_loop

def test_FFNO():
    N_x = 100
    N_samples = 100
    N_0 = 3
    N_f = 2
    D = 2
    
    key = random.PRNGKey(11)
    features = random.normal(key, [N_samples, N_0] + [N_x,]*D)
    targets = random.normal(key, [N_samples, N_f] + [N_x,]*D)
    coordinates = random.normal(key, [1,] + [N_x,]*D)
    
    N_layers = 4
    N_modes = 16
    N_features = [coordinates.shape[0] + features.shape[1], 12, 1]
    model = FFNO.FFNO(N_layers, N_features, N_modes, D, key)
    
    learning_rate = 1e-4
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 10
    N_run = 10
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: FFNO_loop.make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(features.shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, FFNO_loop.compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])

    assert errors.shape == (N_samples, N_f)

def test_TT_FFNO():
    N_samples = 100
    rank = 20
    N_modes = 31
    N_layers = 3
    N_x = 100
    N_0 = 3
    N_f = 2
    D = 3
    tokenizer = "tt"
    
    key = random.PRNGKey(11)
    features = [random.normal(key, (N_samples, N_0, N_x, rank)) / N_x]
    features += [random.normal(key, (N_samples, N_0, rank, N_x, rank)) / N_x]*(D-2)
    features += [random.normal(key, (N_samples, N_0, rank, N_x)) / N_x]
    
    targets = [random.normal(key, (N_samples, N_f, N_x, rank)) / N_x]
    targets += [random.normal(key, (N_samples, N_f, rank, N_x, rank)) / N_x]*(D-2)
    targets += [random.normal(key, (N_samples, N_f, rank, N_x)) / N_x]
    
    coordinates = [random.normal(key, (1, N_x, rank)) / N_x]
    coordinates += [random.normal(key, (1, rank, N_x, rank)) / N_x]*(D-2)
    coordinates += [random.normal(key, (1, rank, N_x)) / N_x]
    
    N_features = [features[0].shape[1] + coordinates[0].shape[0], 32, targets[0].shape[1]]
    model = TT_FFNO.TT_FFNO(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer)
    
    learning_rate = 1e-4
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 5
    N_run = 2
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: TTT_loop.make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(features[0].shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, TTT_loop.compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])

    assert errors.shape == (N_samples, N_f)

def test_TTT_FFNO():
    N_samples = 100
    rank = 10
    N_modes = 16
    N_layers = 3
    N_x = 100
    N_0 = 3
    N_f = 2
    D = 3
    tokenizer = "tt"
    attention = "c"
    layer_norm_1 = "c"
    layer_norm_2 = "c"
    
    key = random.PRNGKey(11)
    features = [random.normal(key, (N_samples, N_0, N_x, rank)) / N_x]
    features += [random.normal(key, (N_samples, N_0, rank, N_x, rank)) / N_x]*(D-2)
    features += [random.normal(key, (N_samples, N_0, rank, N_x)) / N_x]
    
    targets = [random.normal(key, (N_samples, N_f, N_x, rank)) / N_x]
    targets += [random.normal(key, (N_samples, N_f, rank, N_x, rank)) / N_x]*(D-2)
    targets += [random.normal(key, (N_samples, N_f, rank, N_x)) / N_x]
    
    coordinates = [random.normal(key, (1, N_x, rank)) / N_x]
    coordinates += [random.normal(key, (1, rank, N_x, rank)) / N_x]*(D-2)
    coordinates += [random.normal(key, (1, rank, N_x)) / N_x]
    
    N_features = [features[0].shape[1] + coordinates[0].shape[0], 32, targets[0].shape[1]]
    model = TTT.TTT(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer, attention=attention, layer_norm_1=layer_norm_1, layer_norm_2=layer_norm_2)
    
    learning_rate = 1e-5
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 5
    N_run = 10
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: TTT_loop.make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(features[0].shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, TTT_loop.compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])
    train_error = errors[:N_train]
    test_error = errors[N_train:]

    assert errors.shape == (N_samples, N_f)