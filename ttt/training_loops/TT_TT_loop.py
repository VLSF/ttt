import jax.numpy as jnp
import equinox as eqx

from ttt.tt import TT_contraction
from jax import vmap
from jax.tree_util import tree_map

def get_l2(cores1, cores2):
    return vmap(lambda a, b: vmap(TT_contraction, in_axes=(0, 0))(a, b), in_axes=(0, 0))(cores1, cores2)

def compute_loss(model, features, coordinates, targets):
    prediction = vmap(model, in_axes=(0, None))(features, coordinates)
    error = get_l2(prediction, prediction) + get_l2(targets, targets) - 2 * get_l2(prediction, targets)
    mean_error = jnp.mean(error)
    return mean_error

compute_loss_and_grads = eqx.filter_value_and_grad(compute_loss)

def subsample(cores, n):
    return tree_map(lambda x: x[n], cores)

def make_step(carry, n, optim):
    model, features, coordinates, targets, opt_state = carry
    loss, grads = compute_loss_and_grads(model, subsample(features, n), coordinates, subsample(targets, n))
    grads = tree_map(lambda x: x.conj(), grads)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return [model, features, coordinates, targets, opt_state], loss

def compute_relative_error(model, features, targets, coordinates, n):
    features_ = subsample(features, n)
    targets_ = subsample(targets, n)
    prediction = vmap(model, in_axes=(0, None))(features_, coordinates)
    error_n = get_l2(prediction, prediction) + get_l2(targets_, targets_) - 2 * get_l2(prediction, targets_)
    error_d = get_l2(targets_, targets_)
    relative_error = jnp.sqrt(error_n / error_d)
    return relative_error