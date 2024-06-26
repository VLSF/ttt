import jax.numpy as jnp

from jax import random, vmap
from jax.tree_util import tree_map
from datasets.tt_datasets import convection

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