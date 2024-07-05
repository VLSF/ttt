import jax.numpy as jnp

from jax import random
from jax.lax import dot_general
from jax.tree_util import tree_map

from ttt.encoders import d_tt_encoder_1, d_tt_encoder_2, dp1_tt_encoder_1, dp1_tt_encoder_2

def transform_features(u_in, key):
    r = u_in[0].shape[-1]
    q = random.normal(key, (len(u_in)-1, r, r))
    q, _ = jnp.linalg.qr(q)
    for i in range(len(u_in)-1):
        u_in[i] = dot_general(u_in[i], q[i], (((u_in[i].ndim-1,), (0,)), ((), ())))
        u_in[i+1] = dot_general(u_in[i+1], q[i], (((1,), (0,)), ((), ())))
        if u_in[i+1].ndim == 4:
            u_in[i+1] = jnp.transpose(u_in[i+1], (0, 3, 1, 2))
    u_in[-1] = jnp.transpose(u_in[-1], (0, 2, 1))
    return u_in

def transform_params_1(params, key):
    r = params[0].shape[-1]
    q = random.normal(key, (len(params)-1, r, r))
    q, _ = jnp.linalg.qr(q)
    for i in range(len(params)-1):
        params[i] = dot_general(params[i], q[i], (((params[i].ndim-1,), (0,)), ((), ())))
        params[i+1] = dot_general(params[i+1], q[i], (((2,), (0,)), ((), ())))
        if params[i+1].ndim == 5:
            params[i+1] = jnp.transpose(params[i+1], (0, 1, 4, 2, 3))
    params[-1] = jnp.transpose(params[-1], (0, 1, 3, 2))
    return params

def transform_params_2(params, key):
    r = params[0].shape[-1]
    q = random.normal(key, (len(params)-1, r, r))
    q, _ = jnp.linalg.qr(q)
    for i in range(len(params)-1):
        params[i] = dot_general(params[i], q[i], (((params[i].ndim-1,), (0,)), ((), ())))
        params[i+1] = dot_general(q[i], params[i+1], (((0,), (0,)), ((), ())))
    return params

def test_encoder_1():
    r_in = 4
    N = [119, 111, 45, 33, 21, 19]
    N_in = 2
    key = random.PRNGKey(11)
    keys = random.split(key, 2)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    u_in = [jnp.fft.rfft(u_in[0], norm='ortho', axis=1)] + tree_map(lambda x: jnp.fft.rfft(x, norm='ortho', axis=2), u_in[1:])
    
    d = len(N)
    N_out = 17
    r = 30
    N_modes = 16
    shapes = [(N_in, N_out, N_modes, r)] + [(N_in, N_out, r, N_modes, r)]*(d-2) + [(N_in, N_out, r, d)]
    keys = random.split(keys[-1], len(shapes))
    params = [random.normal(key, s, dtype=jnp.complex64) * jnp.sqrt(1/(r*N_modes)) for key, s in zip(keys, shapes)]
    features = d_tt_encoder_1.get_features(u_in, params)
    
    u_in_transformed = transform_features(u_in, keys[0])
    params_transformed = transform_params_1(params, keys[1])
    
    features_transformed = d_tt_encoder_1.get_features(u_in_transformed, params_transformed)
    
    features_error = jnp.linalg.norm((features - features_transformed).reshape(-1),) / jnp.linalg.norm((features).reshape(-1),)
    assert features_error.item() <= 1e-5

def test_encoder_2():
    r_in = 4
    N = [119, 111, 45, 33, 21, 19]
    N_in = 2
    key = random.PRNGKey(27)
    keys = random.split(key, 4)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    print(tree_map(jnp.shape, u_in))
    
    d = len(N)
    N_out = 17
    r = 30
    N_modes = 16
    shapes = [(N_in, N_out, r)] + [(r, N_modes, r)]*(d-1) + [(r, d)]
    keys = random.split(keys[-1], len(shapes))
    params = [random.normal(key, s, dtype=jnp.complex64) * jnp.sqrt(1/(r*N_modes)) for key, s in zip(keys, shapes)]
    print(tree_map(jnp.shape, params))
    features = d_tt_encoder_2.get_features(u_in, params)
    
    u_in_transformed = transform_features(u_in, keys[0])
    params_transformed = transform_params_2(params, keys[1])
    
    features_transformed = d_tt_encoder_2.get_features(u_in_transformed, params_transformed)
    
    features_error = jnp.linalg.norm((features - features_transformed).reshape(-1),) / jnp.linalg.norm((features).reshape(-1),)
    assert features_error.item() <= 1e-5

def test_encoder_dp1():
    r_in = 4
    N = [119, 111, 45, 33, 21, 19]
    N_in = 2
    key = random.PRNGKey(11)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    print(tree_map(jnp.shape, u_in))
    
    d = len(N)
    N_out = 17
    r = 30
    N_modes = [45, 71]
    model = dp1_tt_encoder_1.dp1_tt_encoder_1(N_in, N_out, r, N_modes, d, key)
    out_1 = model(u_in)
    out_2 = model(transform_features(u_in, key))
    features_error = jnp.linalg.norm((out_1 - out_2).reshape(-1,)) / jnp.linalg.norm(((out_1 + out_2)/2).reshape(-1,))
    assert features_error.item() <= 1e-5

def test_encoder_dp2():
    r_in = 4
    N = [119, 111, 45, 33, 21, 19]
    N_in = 2
    key = random.PRNGKey(11)
    shapes = [(N_in, N[0], r_in)] + [(N_in, r_in, n, r_in) for n in N[1:-1]] + [(N_in, r_in, N[-1])]
    keys = random.split(key, len(shapes)+1)
    u_in = [random.normal(key, s) for key, s in zip(keys, shapes)]
    print(tree_map(jnp.shape, u_in))
    
    d = len(N)
    N_out = 17
    r = 30
    N_modes = [45, 71]
    model = dp1_tt_encoder_2.dp1_tt_encoder_2(N_in, N_out, r, N_modes, d, key)
    out_1 = model(u_in)
    out_2 = model(transform_features(u_in, key))
    features_error = jnp.linalg.norm((out_1 - out_2).reshape(-1,)) / jnp.linalg.norm(((out_1 + out_2)/2).reshape(-1,))
    assert features_error.item() <= 1e-5