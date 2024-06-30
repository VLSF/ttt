import jax.numpy as jnp
import equinox as eqx
import optax
import argparse
import os.path

from jax.tree_util import tree_map, tree_flatten
from jax import random

from ttt.training_loops import dense_dense_loop, TT_TT_loop, prepare_data, training_loop
from ttt.architectures import TT_FNO, FFNO

def get_argparser():
    parser = argparse.ArgumentParser()
    args = {
       "-path_to_dataset": {
            "help": "path to dataset in the .npz format"
        },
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
        "-N_modes_TT_encoder": {
            "default": 16,
            "type": int,
            "help": "number of modes in TT encoder"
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
        "-architecture": {
            "default": "FFNO",
            "type": str,
            "choices": ["FFNO", "TT_FFNO"],
            "help": "solver used to obtain solution from basis"
        },
        "-key": {
            "default": 14,
            "type": int,
            "help": "PRNGKey for network init and training set reshuffle"
        },
        "-tokenizer": {
            "default": "Kronecker",
            "type": str,
            "choices": ["Kronecker", "tt"],
            "help": "tokenizer for TT-FFNO"
        },
        "-tt_norm": {
            "default": "+",
            "type": str,
            "choices": ["+", "-"],
            "help": "if '+' use normalization layer for TT-FNO"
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
            
    data = jnp.load(args["path_to_dataset"])
    features, targets, coordinates = jnp.array(data["features"]), jnp.array(data["targets"]), jnp.array(data["coordinates"])
    features = features[:(args["N_train"] + args["N_test"])] 
    targets = targets[:(args["N_train"] + args["N_test"])]
    keys = random.split(random.PRNGKey(args["key"]), 2)

    if args["architecture"] == "FFNO":
        features, targets, coordinates = prepare_data.dense_dense(features, targets, coordinates)
        make_step = dense_dense_loop.make_step
        compute_relative_error = dense_dense_loop.compute_relative_error
        N_features = [coordinates.shape[0] + features.shape[1], args["N_features"], targets.shape[1]]
        model = FFNO.FFNO(args["N_layers"], N_features, args["N_modes"], features.ndim - 2, keys[0])
    else:
        features, targets, coordinates = prepare_data.dense_TT(features, targets, coordinates, args["rank"])
        make_step = TT_TT_loop.make_step
        compute_relative_error = TT_TT_loop.compute_relative_error
        N_features = [coordinates[0].shape[0] + features[0].shape[1], args["N_features_TT_encoder"], args["N_features"], targets[0].shape[1]]
        tt_norm = "tt" if args["tt_norm"] == "+" else "id" 
        model = TT_FNO.TT_FNO([args["N_modes_TT_encoder"], args["N_modes"]], N_features, len(features), args["N_layers"], [args["rank_TT_encoder"], args["rank"]], keys[0], tokenizer=args["tokenizer"], tt_norm=tt_norm)

    model_size = sum(tree_map(jnp.size, tree_flatten(model)[0], is_leaf=eqx.is_array))

    sc = optax.exponential_decay(args["learning_rate"], args["N_drop"], args["gamma"])
    optim = optax.lion(learning_rate=sc)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    model, loss, train_error, test_error, training_time = training_loop.training_loop(model, optim, opt_state, features, coordinates, targets, args["N_batch"], args["N_updates"], args["N_train"], keys[1], make_step, compute_relative_error)
    data = "\n" + ",".join([str(args[key]) for key in args.keys()])
    data += f",{loss[-1]},{model_size},{jnp.mean(train_error)},{jnp.mean(test_error)},{training_time}"
    
    with open(args["path_to_results"], "a") as f:
        f.write(data)