import jax.numpy as jnp
import equinox as eqx
import optax
import argparse
import os.path

from jax.tree_util import tree_map, tree_flatten
from jax import random
from jax.lax import scan

from ttt.training_loops import dense_dense_loop, TT_TT_loop, prepare_data, training_loop
from ttt.architectures import TTNO_frozen_encoder, p1TTNO_frozen_encoder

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
            "default": "TTNO",
            "type": str,
            "choices": ["TTNO", "p1TTNO"],
            "help": "solver used to obtain solution from basis"
        },
        "-key": {
            "default": 14,
            "type": int,
            "help": "PRNGKey for network init and training set reshuffle"
        },
        "-encoder": {
            "default": "1",
            "type": str,
            "choices": ["1", "2", "3", "4"],
            "help": "encoders for TTNO"
        }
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

    features, targets, coordinates = prepare_data.dense_TT(features, targets, coordinates, args["rank"])
    make_step = TT_TT_loop.make_step
    compute_relative_error = TT_TT_loop.compute_relative_error
    
    N_features = [coordinates[0].shape[0] + features[0].shape[1], args["N_features_TT_encoder"], args["N_features"], targets[0].shape[1]]
    if args["architecture"] == "TTNO":
        N_modes = [args["N_modes_TT_encoder"], args["N_modes"]]
        model = TTNO_frozen_encoder.TTNO(N_modes, N_features, len(targets), args["N_layers"], [args["rank_TT_encoder"], args["rank"]], args["encoder"], keys[0])
    else:
        N_modes = [args["N_modes_TT_encoder"], args["N_modes_inner"], args["N_modes"]]
        model = p1TTNO_frozen_encoder.p1TTNO(N_modes, N_features, len(targets), args["N_layers"], [args["rank_TT_encoder"], args["rank"]], args["encoder"], keys[0])
    encoder = model.get_encoder(N_modes, N_features, len(targets), args["N_layers"], [args["rank_TT_encoder"], args["rank"]], args["encoder"], keys[0])
    
    model_size = sum(tree_map(jnp.size, tree_flatten(model)[0], is_leaf=eqx.is_array))
    
    sc = optax.exponential_decay(args["learning_rate"], args["N_drop"], args["gamma"])
    optim = optax.lion(learning_rate=sc)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    
    inds = jnp.arange(features[0].shape[0])
    _, tokens = scan(lambda c, ind: (c, model.encode(tree_map(lambda x: x[ind], c[0]), c[1], encoder)), [features, coordinates, encoder], inds)
    feature_example = tree_map(lambda x: x[0], features)

    model_size = sum(tree_map(jnp.size, tree_flatten(model)[0], is_leaf=eqx.is_array))

    sc = optax.exponential_decay(args["learning_rate"], args["N_drop"], args["gamma"])
    optim = optax.lion(learning_rate=sc)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))
    model, loss, train_error, test_error, training_time = training_loop.training_loop(model, optim, opt_state, tokens, feature_example, targets, args["N_batch"], args["N_updates"], args["N_train"], keys[1], make_step, compute_relative_error)
    data = "\n" + ",".join([str(args[key]) for key in args.keys()])
    data += f",{loss[-1]},{model_size},{jnp.mean(train_error)},{jnp.mean(test_error)},{training_time}"
    
    with open(args["path_to_results"], "a") as f:
        f.write(data)