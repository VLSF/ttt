import jax.numpy as jnp
import equinox as eqx

from ttt.tt import TT_evaluate
from jax import vmap
from jax.tree_util import tree_map

def compute_loss(model, coordinates, targets):
    prediction = vmap(model.ivp_call, in_axes=(0, None))(targets[:-1] + [targets[-1][..., 0],], coordinates)
    prediction = vmap(TT_evaluate)(prediction)
    mean_error = jnp.mean(jnp.linalg.norm((prediction - targets).reshape(prediction.shape[0], -1), axis=1))
    return mean_error

compute_loss_and_grads = eqx.filter_value_and_grad(compute_loss)

def subsample(cores, n):
    return tree_map(lambda x: x[n], cores)

def make_step(carry, n, optim):
    model, coordinates, targets, opt_state = carry
    loss, grads = compute_loss_and_grads(model, coordinates, subsample(targets, n))
    grads = tree_map(lambda x: x.conj(), grads)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return [model, coordinates, targets, opt_state], loss

def compute_relative_error(model, targets, coordinates, n):
    targets_ = subsample(targets, n)
    prediction = vmap(model.ivp_call, in_axes=(0, None))(targets_[:-1] + [targets_[-1][..., 0],], coordinates)
    prediction = vmap(TT_evaluate)(prediction)
    relative_error = jnp.linalg.norm((prediction - targets[n]).reshape(n.size, targets.shape[1], -1), axis=2) / jnp.linalg.norm(targets[n].reshape(n.size, targets.shape[1], -1), axis=2)
    return relative_error