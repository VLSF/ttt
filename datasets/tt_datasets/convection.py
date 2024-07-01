import jax.numpy as jnp
import ttt.tt as tt

from jax import random, vmap
from jax.tree_util import tree_map

def shift_1D(x, s, freq):
    return jnp.real(jnp.fft.ifft(jnp.exp(-1j*freq*s)*jnp.fft.fft(x)))

def get_freq(x):
    freq = 2*jnp.pi*jnp.fft.fftfreq(x.shape[0], d=x[1]-x[0])
    return freq

def random_Haar(x, key, freq, shift, l_bounds=[0.05, 0.5]):
    keys = random.split(key)
    l = random.uniform(keys[0])*(l_bounds[1] - l_bounds[0]) + l_bounds[0]
    s0 = random.uniform(keys[1])
    f = ((x - s0)%1 <= (l/2 + 0.5)) * ((x - s0)%1 >= (0.5 - l/2))
    f_shifted = ((x - s0 - shift)%1 <= (l/2 + 0.5)) * ((x - s0 - shift)%1 >= (0.5 - l/2))
    return f, f_shifted

def random_Gauss(x, key, freq, shift, sigma_bounds=[0.05, 0.1]):
    keys = random.split(key)
    sigma = random.uniform(keys[0])*(sigma_bounds[1] - sigma_bounds[0]) + sigma_bounds[0]
    s0 = random.uniform(keys[1])
    f = jnp.exp(-(x-0.5)**2 / (2*sigma**2))
    f = shift_1D(f, s0, freq)
    f_shifted = shift_1D(f, shift, freq)
    return f, f_shifted
    
def random_Laplace(x, key, freq, shift, k=1, a=10):
    keys = random.split(key)
    weights = a / (1 + jnp.expand_dims(freq, 1)**2)**k
    c = random.normal(key, (freq.shape[0], 1), dtype=jnp.complex64)
    f = jnp.real(jnp.sum(jnp.exp(1j*jnp.expand_dims(freq, 1)*jnp.expand_dims(x, 0))*c*weights, axis=0))
    f = (f - jnp.min(f)) / (jnp.max(f) - jnp.min(f))
    f_shifted = shift_1D(f, shift, freq)
    return f, f_shifted

def pad_tt(cores, new_rank):
    n = new_rank - cores[0].shape[1]
    cores_ = [jnp.pad(cores[0], ((0, 0), (0, n)))]
    cores_ += [jnp.pad(cores[i], ((0, n), (0, 0), (0, n))) for i in range(1, len(cores)-1)]
    cores_ += [jnp.pad(cores[-1], ((0, n), (0, 0)))]
    return cores_

def get_shift_field(x, shifts):
    D = shifts.shape[0]
    N_x = x.shape[0]
    cores = [jnp.ones((N_x, D))]
    cores += [jnp.zeros((D, N_x, D)) + jnp.expand_dims(jnp.eye(D), 1) for i in range(D-2)]
    cores += [jnp.ones((D, N_x))]

    cores[0] = cores[0].at[:, 0].set(x*shifts[0])
    for i in range(1, D-1):
        cores[i] = cores[i].at[i, :, i].set(x*shifts[i])
    cores[D-1] = cores[D-1].at[D-1, :].set(x*shifts[D-1])
    return cores

def get_shift_field_d(x, shifts):
    D = shifts.shape[0]
    N_x = x.shape[0]
    l = jnp.zeros((N_x, D))
    l = l.at[:, 0].set(1.0)
    m = jnp.zeros((D, N_x, D))
    m = m.at[0, :, 0].set(1.0)
    r = jnp.zeros((D, N_x))
    r = r.at[0, :].set(1.0)
    cores = [l,]
    cores += [m + 0.0 for i in range(D-2)]
    cores += [r,]

    S = tree_map(lambda x: jnp.expand_dims(x, 0), [cores[0]*shifts[0],] + cores[1:])
    for s in shifts[1:]:
        S_ = tree_map(lambda x: jnp.expand_dims(x, 0), [cores[0]*s,] + cores[1:])
        S = tree_map(lambda a, b: jnp.concatenate([a, b], 0), S, S_)
    return S

def tt_from_rank_1(f):
    cores = [f[0].reshape(-1, 1)]
    cores += [f[i].reshape(1, -1, 1) for i in range(1, f.shape[0]-1)]
    cores += [f[-1].reshape(1, -1)]
    return cores

def get_tt_sample_(x, key, freq, shifts, random_function):
    keys = random.split(key, shifts.shape[0])
    f, f_shifted = vmap(random_function, in_axes=(None, 0, None, 0))(x, keys, freq, shifts)
    f, f_shifted = tt_from_rank_1(f), tt_from_rank_1(f_shifted)
    return f, f_shifted

def get_tt_sample(x, key, freq, shifts, N_terms, random_function, l2_norm):
    keys = random.split(key, N_terms)
    f, f_shifted = get_tt_sample_(x, keys[0], freq, shifts, random_function)
    for key in keys[1:]:
        f_, f_shifted_ = get_tt_sample_(x, key, freq, shifts, random_function)
        f = tt.TT_add(f, f_)
        f_shifted = tt.TT_add(f_shifted, f_shifted_)
    f = tree_map(lambda x: x/N_terms**(1/len(f)), f)
    f_shifted = tree_map(lambda x: x/N_terms**(1/len(f_shifted)), f_shifted)
    if l2_norm:
        scale = jnp.sqrt(tt.TT_contraction(f, f))**(1/len(f))
        f = tree_map(lambda x: x/scale, f)
        scale = jnp.sqrt(tt.TT_contraction(f_shifted, f_shifted))**(1/len(f_shifted))
        f_shifted = tree_map(lambda x: x/scale, f_shifted)
    return f, f_shifted

def get_tt_coordinates(x, d):
    I = jnp.eye(d)
    coordinates = [get_shift_field(x, i) for i in I]
    cores = [jnp.stack([coordinates[j][i] for j in range(len(coordinates[i]))], 0) for i in range(len(coordinates))]
    return cores

def tt_convection_dataset(key, d, N_samples, N_terms, random_function, l2_norm, N_x=100, compact_shifts=True, scale=1.0, fixed_shift=False):
    x = jnp.linspace(0, 1, N_x)
    freq = get_freq(x)

    keys = random.split(key, N_samples+1)
    if fixed_shift:
        fixed_shift_ = jnp.ones((d,))*scale
    shifts = random.uniform(keys[0], (N_samples, d))*scale
    get_sample = lambda key, shifts: get_tt_sample(x, key, freq, shifts, N_terms, random_function, l2_norm)
    if fixed_shift:
        features, targets = vmap(get_sample, in_axes=(0, None))(keys[1:], fixed_shift_)
    else:
        features, targets = vmap(get_sample, in_axes=(0, 0))(keys[1:], shifts)

    coords = get_tt_coordinates(x, d)

    if compact_shifts:
        shifts = vmap(get_shift_field, in_axes=(None, 0))(x, shifts)
        n = max(coords[0].shape[2], shifts[0].shape[2], features[0].shape[2])
    else:
        shifts = vmap(get_shift_field_d, in_axes=(None, 0))(x, shifts)
        n = max(coords[0].shape[2], shifts[0].shape[3], features[0].shape[2])
    
    features = vmap(pad_tt, in_axes=(0, None))(features, n)
    targets = vmap(pad_tt, in_axes=(0, None))(targets, n)
    coords = vmap(pad_tt, in_axes=(0, None))(coords, n)
    
    if fixed_shift:
        features = tree_map(lambda x: jnp.expand_dims(x, 1), features)
    else:
        if compact_shifts:
            shifts = vmap(pad_tt, in_axes=(0, None))(shifts, n)
            features = tree_map(lambda x, y: jnp.stack([x, y], axis=1), features, shifts)
        else:
            shifts = vmap(vmap(pad_tt, in_axes=(0, None)), in_axes=(0, None))(shifts, n)
            features = tree_map(lambda x, y: jnp.concatenate([x, y], axis=1), tree_map(lambda x: jnp.expand_dims(x, 1), features), shifts)

    targets = tree_map(lambda x: jnp.expand_dims(x, 1), targets)
    return features, targets, coords

def tt_convection_dataset_fixed_shift(key, d, N_samples, N_terms, random_function, l2_norm, N_x=100, compact_shifts=True,scale=1.0):
    return tt_convection_dataset(key, d, N_samples, N_terms, random_function, l2_norm, N_x=N_x, compact_shifts=compact_shifts, scale=scale, fixed_shift=True)
    
def tt_convection_dataset_small_scale(key, d, N_samples, N_terms, random_function, l2_norm, N_x=100, compact_shifts=True):
    return tt_convection_dataset(key, d, N_samples, N_terms, random_function, l2_norm, N_x=N_x, compact_shifts=compact_shifts, scale=0.1, fixed_shift=False)