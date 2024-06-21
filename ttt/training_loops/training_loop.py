import jax.numpy as jnp
import time

from jax.lax import scan
from jax import random

def training_loop(model, optim, opt_state, features, coordinates, targets, N_batch, N_run, N_train, key, make_step, compute_relative_error):
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: make_step(a, b, optim)
    carry = [model, features, coordinates, targets, opt_state]
    start = time.time()
    carry, history = scan(make_step_scan, carry, ind)
    stop = time.time()
    training_time = stop - start
    model = carry[0]

    ind = jnp.arange(features[0].shape[0] if type(features) == list else features.shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, compute_relative_error(model, features, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1,)
    train_error = errors[:N_train]
    test_error = errors[N_train:]

    return model, history, train_error, test_error, training_time

def ivp_training_loop(model, optim, opt_state, coordinates, targets, N_batch, N_run, N_train, key, make_step, compute_relative_error):
    ind = random.choice(key, N_train, (N_run, N_batch))
    make_step_scan = lambda a, b: make_step(a, b, optim)
    carry = [model, coordinates, targets, opt_state]
    start = time.time()
    carry, history = scan(make_step_scan, carry, ind)
    stop = time.time()
    training_time = stop - start
    model = carry[0]

    ind = jnp.arange(targets[0].shape[0] if type(targets) == list else targets.shape[0]).reshape(-1, N_batch)
    compute_error = lambda a, x: (None, compute_relative_error(model, targets, coordinates, x))
    _, errors = scan(compute_error, None, ind)
    errors = errors.reshape(-1,)
    train_error = errors[:N_train]
    test_error = errors[N_train:]

    return model, history, train_error, test_error, training_time