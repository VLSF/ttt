import jax.numpy as jnp

from jax import random, vmap
from jax.tree_util import tree_map
from datasets.tt_datasets import convection, diffusion
from ttt import tt

def test_convection():
    key = random.PRNGKey(11)

    compare = lambda x, y: tree_map(lambda a, b: a == b, x, tree_map(jnp.shape, y), is_leaf=lambda x: type(x) == tuple)
    N_samples = 10
    N_x = 100

    for d in [2, 3, 4]:
        for N_terms in [1, 5]:
            for random_function in [convection.random_Laplace, convection.random_Haar, convection.random_Gauss]:
                l2_norm = True
                features, targets, coords = convection.tt_convection_dataset(key, d, N_samples, N_terms, random_function, l2_norm, N_x)
                rank = max(N_terms, d)
                features_shape = [(N_samples, 2, N_x, rank),] + [(N_samples, 2, rank, N_x, rank),]*(d-2) + [(N_samples, 2, rank, N_x),]
                targets_shape = [(N_samples, 1, N_x, rank),] + [(N_samples, 1, rank, N_x, rank),]*(d-2) + [(N_samples, 1, rank, N_x),]
                coordinates_shape = [(d, N_x, rank),] + [(d, rank, N_x, rank),]*(d-2) + [(d, rank, N_x),]
                compare_features = compare(features_shape, features)
                compare_targets = compare(targets_shape, targets)
                compare_coords = compare(coordinates_shape, coords)
                
                assert len(compare_features) == sum(compare_features) and len(compare_targets) == sum(compare_targets) and len(compare_coords) == sum(compare_coords)

def test_diffusion_d2():
    key = random.PRNGKey(11)
    d = 2
    N_samples = 30
    N_terms = 20
    l2_norm = False
    max_rank = 30
    features, targets, coords = diffusion.tt_diffusion(random.PRNGKey(11), d, N_samples, N_terms, l2_norm, max_rank)
    
    sample = 5
    N_x = 100
    x = jnp.linspace(0, 1, N_x)
    coords_ = tt.TT_evaluate(coords)
    feature_ = tt.TT_evaluate(tree_map(lambda x: x[sample], features))
    target_ = tt.TT_evaluate(tree_map(lambda x: x[sample], targets))
    
    delta = (2*jnp.eye(N_x-2) - jnp.eye(N_x-2, k=-1) - jnp.eye(N_x-2, k=+1))
    I = jnp.eye(N_x-2)
    A = jnp.kron(delta, I) + jnp.kron(I, delta)
    sol_ = jnp.zeros_like(feature_[0])
    sol_ = sol_.at[1:-1, 1:-1].set(jnp.linalg.solve(A, (x[1] - x[0])**2 * feature_[0, 1:-1, 1:-1].reshape(-1,)).reshape(N_x-2, N_x-2))
    error = jnp.linalg.norm((sol_ - target_[0]).reshape(-1,)) / jnp.linalg.norm(((sol_ + target_[0])/2).reshape(-1,))
    assert (error <= 1e-3).item()

def test_diffusion_d10():
    key = random.PRNGKey(11)
    d = 10
    N_samples = 2
    N_terms = 20
    l2_norm = True
    max_rank = 30
    N_x = 100
    features, targets, coords = diffusion.tt_diffusion(random.PRNGKey(11), d, N_samples, N_terms, l2_norm, max_rank, N_x=N_x)
    targets_shape = [(N_samples, 1, N_x, max_rank),] + [(N_samples, 1, max_rank, N_x, max_rank),]*(d-2) + [(N_samples, 1, max_rank, N_x),]
    features_shape = [(N_samples, 1, N_x, N_terms),] + [(N_samples, 1, N_terms, N_x, N_terms),]*(d-2) + [(N_samples, 1, N_terms, N_x),]
    coords_shape = [(d, N_x, N_terms),] + [(d, N_terms, N_x, N_terms),]*(d-2) + [(d, N_terms, N_x),]
    compare = lambda x, y: tree_map(lambda a, b: a == b, x, tree_map(jnp.shape, y), is_leaf=lambda x: type(x) == tuple)
    compare_features = compare(features_shape, features)
    compare_targets = compare(targets_shape, targets)
    compare_coords = compare(coords_shape, coords)
    assert len(compare_features) == sum(compare_features) and len(compare_targets) == sum(compare_targets) and len(compare_coords) == sum(compare_coords)