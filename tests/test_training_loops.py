import jax.numpy as jnp
import equinox as eqx
import optax

from jax import random,vmap
from jax.tree_util import tree_map
from jax.lax import scan
from ttt.architectures import TTT, FFNO, TT_FNO
from ttt.training_loops import dense_dense_loop, TT_TT_loop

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
    features = [random.normal(key, (N_samples, N_features_0, N_x, rank[0]))]
    features += [random.normal(key, (N_samples, N_features_0, rank[0], N_x, rank[0]))]*(D-2)
    features += [random.normal(key, (N_samples, N_features_0, rank[0], N_x))]
    
    coords = random.normal(key, (D, 1, N_x//2+1), dtype=jnp.complex64)
    coords = [random.normal(key, (1, N_x, rank[0]))]
    coords += [random.normal(key, (1, rank[0], N_x, rank[0]))]*(D-2)
    coords += [random.normal(key, (1, rank[0], N_x))]

    targets = [random.normal(key, (N_samples, N_features_t, N_x, rank[0]))]
    targets += [random.normal(key, (N_samples, N_features_t, rank[0], N_x, rank[0]))]*(D-2)
    targets += [random.normal(key, (N_samples, N_features_t, rank[0], N_x))]
    
    N_features = [features[0].shape[1] + coords[0].shape[0], 12, 32, N_features_t]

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
        make_step_scan = lambda a, b: TT_TT_loop.make_step(a, b, optim)
        carry = [model, features, coords, targets, opt_state]
        
        # training
        carry, history = scan(make_step_scan, carry, ind)
        model = carry[0]
        
        # evaluation
        ind = jnp.arange(features[0].shape[0]).reshape(-1, N_batch)
        compute_error = lambda a, x: (None, TT_TT_loop.compute_relative_error(model, features, targets, coords, x))
        _, errors = scan(compute_error, None, ind)
        errors = errors.reshape(-1, errors.shape[-1])
    
        assert errors.shape == (N_samples, N_features_t)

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
    N_features = [coordinates.shape[0] + features.shape[1], 12, N_f]
    model = FFNO.FFNO(N_layers, N_features, N_modes, D, key)
    
    learning_rate = 1e-4
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 10
    N_run = 10
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: dense_dense_loop.make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(features.shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, dense_dense_loop.compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])

    assert errors.shape == (N_samples, N_f)
    
def test_TTT():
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
    
    N_features = [features[0].shape[1] + coordinates[0].shape[0], 12, 32, targets[0].shape[1]]
    model = TTT.TTT(N_modes, N_features, D, N_layers, rank, key, tokenizer=tokenizer, attention=attention, layer_norm_1=layer_norm_1, layer_norm_2=layer_norm_2)
    
    learning_rate = 1e-5
    optim = optax.lion(learning_rate=learning_rate)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    N_batch = 5
    N_run = 10
    N_train = 80
    key = random.PRNGKey(11)
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: TT_TT_loop.make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    
    # training
    carry, history = scan(make_step_scan, carry, ind)
    model = carry[0]
    
    # evaluation
    ind = jnp.arange(features[0].shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, TT_TT_loop.compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1, errors.shape[-1])
    train_error = errors[:N_train]
    test_error = errors[N_train:]

    assert errors.shape == (N_samples, N_f)