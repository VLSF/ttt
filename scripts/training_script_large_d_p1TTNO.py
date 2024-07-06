import jax.numpy as jnp
import equinox as eqx
import optax
import argparse
import os.path

from jax.tree_util import tree_map, tree_flatten
from jax import random

from ttt.training_loops import dense_dense_loop, TT_TT_loop, prepare_data, training_loop
from ttt.architectures import p1TTNO, FFNO
from datasets.tt_datasets import convection, diffusion

def get_argparser():
    parser = argparse.ArgumentParser()
    args = {
        "-path_to_results": {
            "help": "path to folder where to save results"
        },
        "-learning_rate": {
            "default": 1e-4,
            "type": float,
            "help": "learning rate"
        },
        "-gamma": {
            "default": 0.5,
            "type": float,
            "help": "decay parameter for the exponential decay of learning rate"
        },
        "-N_batch": {
            "default": 10,
            "type": int,
            "help": "number of samples used to average gradient"
        },
        "-N_train": {
            "default": 800,
            "type": int,
            "help": "number of samples in the training set"
        },
        "-N_test": {
            "default": 200,
            "type": int,
            "help": "number of samples in the test set"
        },
        "-N_updates": {
            "default": 5000,
            "type": int,
            "help": "number of updates of the model weights"
        },
        "-N_drop": {
            "default": 2000,
            "type": int,
            "help": "number of updates after which learning rate is multiplied by chosen learning rate decay"
        },
        "-N_features": {
            "default": 32,
            "type": int,
            "help": "number of features in a hidden layer"
        },
        "-N_features_TT_encoder": {
            "default": 32,
            "type": int,
            "help": "number of features TT encoder extracts from each input function"
        },
        "-N_layers": {
            "default": 4,
            "type": int,
            "help": "number of layers in FFNO"
        },
        "-N_modes": {
            "default": 16,
            "type": int,
            "help": "number of modes in FFNO"
        },
        "-rank_TT_encoder": {
            "default": 30,
            "type": int,
            "help": "TT rank in TT encoder"
        },
        "-rank": {
            "default": 30,
            "type": int,
            "help": "TT rank"
        },
        "-key": {
            "default": 14,
            "type": int,
            "help": "PRNGKey for network init and training set reshuffle"
        },
        "-encoder": {
            "default": "1",
            "type": str,
            "choices": ["1", "2"],
            "help": "encoder used in p1TTNO"
        },
        "-equation": {
            "default": "convection",
            "type": str,
            "choices": ["convection", "diffusion", "convection small scale", "convection fixed shift"],
            "help": "which partial differential equation to use"
        },
        "-d": {
            "default": 3,
            "type": int,
            "help": "dimension"
        },
        "-random_function": {
            "default": "Laplace",
            "type": str,
            "choices": ["Laplace", "Haar", "Gauss"],
            "help": "random function used for convection equation"
        },
        "-N_terms": {
            "default": 20,
            "type": int,
            "help": "number of 1-rank terms in the PDE data"
        },
        "-max_rank": {
            "default": 30,
            "type": int,
            "help": "maximal rank of recompressed solution for diffusion equation"
        },
        "-l2_norm": {
            "default": "-",
            "type": str,
            "choices": ["+", "-"],
            "help": "if '+' normalize features and targets"
        },
        "-compact_shift": {
            "default": "-",
            "type": str,
            "choices": ["+", "-"],
            "help": "if '+' use compact representation of shift in convection equation"
        },
        "-use_coordinates": {
            "default": "+",
            "type": str,
            "choices": ["+", "-"],
            "help": "if '-' use zero tensor in place of coordinates"
        },
        "-N_x": {
            "default": 100,
            "type": int,
            "help": "number of points used for each coodrinate"
        },
        "-l2_norm": {
            "default": "-",
            "type": str,
            "choices": ["+", "-"],
            "help": "if '+' normalize features and targets"
        },
        "-N_modes_inner": {
            "default": 51,
            "type": int,
            "help": "number of modes in hidden layers of p1TTNO"
        },
        "-N_modes_tt_encoder": {
            "default": 51,
            "type": int,
            "help": "number of modes in used for integration in p1TTNO encoder"
        },
    }

    for key in args:
        parser.add_argument(key, **args[key])

    return parser

if __name__ == "__main__":
    parser = get_argparser()
    args = vars(parser.parse_args())
    header = ",".join([key for key in args.keys()])
    header += ",final_loss,model_size,train_error,test_error,training_time"
    if not os.path.isfile(args["path_to_results"]):
        with open(args["path_to_results"], "w") as f:
            f.write(header)
            
    keys = random.split(random.PRNGKey(args["key"]), 4)
    l2_norm = False if args["l2_norm"] == "-" else True

    if args["equation"] == "convection" or args["equation"] == "convection small scale" or args["equation"] == "convection fixed shift":
        d = args["d"]
        N_samples = args["N_train"] + args["N_test"]
        N_terms = args["N_terms"]
        N_x = args["N_x"]
        random_functions = {
            "Haar": convection.random_Haar,
            "Laplace": convection.random_Laplace,
            "Gauss": convection.random_Gauss
        }
        compact_shifts = False if args["compact_shift"] == "-" else True
        if args["equation"] == "convection":
            features, targets, coordinates = convection.tt_convection_dataset(keys[0], d, N_samples, N_terms, random_functions[args["random_function"]], l2_norm, N_x, compact_shifts=compact_shifts)
        elif args["equation"] == "convection small scale":
            features, targets, coordinates = convection.tt_convection_dataset_small_scale(keys[0], d, N_samples, N_terms, random_functions[args["random_function"]], l2_norm, N_x, compact_shifts=compact_shifts)
        else:
            features, targets, coordinates = convection.tt_convection_dataset_fixed_shift(keys[0], d, N_samples, N_terms, random_functions[args["random_function"]], l2_norm, N_x, compact_shifts=compact_shifts)
        
    elif args["equation"] == "diffusion":
        d = args["d"]
        N_samples = args["N_train"] + args["N_test"]
        N_terms = args["N_terms"]
        N_x = args["N_x"]
        max_rank = args["max_rank"]
        features, targets, coordinates = diffusion.tt_diffusion(keys[0], d, N_samples, N_terms, l2_norm, max_rank)

    if args["use_coordinates"] == "-":
        coordinates = tree_map(lambda x: x[:1]*0, coordinates)
    
    make_step = TT_TT_loop.make_step
    compute_relative_error = TT_TT_loop.compute_relative_error
    N_features = [coordinates[0].shape[0] + features[0].shape[1], args["N_features_TT_encoder"], args["N_features"], targets[0].shape[1]]
    N_modes = [args["N_modes_tt_encoder"], args["N_modes_inner"], args["N_modes"]]
    model = p1TTNO.p1TTNO(N_modes, N_features, len(targets), args["N_layers"], [args["rank_TT_encoder"], args["rank"]], args["encoder"], keys[0])

    model_size = sum(tree_map(jnp.size, tree_flatten(model)[0], is_leaf=eqx.is_array))

    sc = optax.exponential_decay(args["learning_rate"], args["N_drop"], args["gamma"])
    optim = optax.lion(learning_rate=sc)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    model, loss, train_error, test_error, training_time = training_loop.training_loop(model, optim, opt_state, features, coordinates, targets, args["N_batch"], args["N_updates"], args["N_train"], keys[2], make_step, compute_relative_error)
    data = "\n" + ",".join([str(args[key]) for key in args.keys()])
    data += f",{loss[-1]},{model_size},{jnp.mean(train_error)},{jnp.mean(test_error)},{training_time}"
    
    with open(args["path_to_results"], "a") as f:
        f.write(data)