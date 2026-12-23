"""
Build an MLP in JAX from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_prng_key
import jax
import jax.numpy as jnp


def make_prng_key(seed):
    key = jax.random.PRNGKey(seed)
    return key

# Step 2 - split_prng_key
import jax

def split_prng_key(key, num):
    subkeys = jax.random.split(key, num)
    return subkeys

# Step 3 - sample_normal_matrix
import jax
import jax.numpy as jnp

def sample_normal_matrix(key, shape):
    normalized = jax.random.normal(key, shape)
    return normalized

# Step 4 - sample_input_features
import jax
import jax.numpy as jnp

def sample_input_features(key, batch_size, num_features):
    sample = sample_normal_matrix(key, (batch_size, num_features))
    return sample

# Step 5 - assign_class_labels
def assign_class_labels(inputs, num_classes):
    sliced = inputs[:, :num_classes]
    assign = jnp.argmax(sliced, axis = 1)
    return assign

# Step 6 - one_hot_encode_labels
def one_hot_encode_labels(labels, num_classes):
    gen = jnp.arange(num_classes)
    booleand = labels[:, None] == gen
    new = booleand.astype(jnp.float32) 
    return new

# Step 7 - init_linear_layer
import jax
import jax.numpy as jnp

def init_linear_layer(key, in_dim, out_dim, scale=0.1):
    """Return {'W': (in_dim, out_dim), 'b': (out_dim,)} for one dense layer."""
    # TODO: sample W from a scaled normal and set b to zeros, return as a dict.
    weights = sample_normal_matrix(key, (in_dim, out_dim))
    init = weights * scale
    bias = jnp.zeros(out_dim,)
    return {"W": init, "b": bias}

# Step 8 - init_mlp_params
def init_mlp_params(key, layer_sizes, scale=0.1):
    list1 = []
    key_list = split_prng_key(key, len(layer_sizes)-1)
    for i in range(len(layer_sizes)-1):
        key_layer = key_list[i]
        in_dim = layer_sizes[i]
        out_dim = layer_sizes[i+1]
        list1.append(init_linear_layer(key_layer, in_dim, out_dim, scale))
    return list1

# Step 9 - linear_forward (not yet solved)
# TODO: implement

# Step 10 - relu_activation (not yet solved)
# TODO: implement

# Step 11 - softmax_probabilities (not yet solved)
# TODO: implement

# Step 12 - mlp_forward (not yet solved)
# TODO: implement

# Step 13 - log_softmax_logits (not yet solved)
# TODO: implement

# Step 14 - cross_entropy_loss (not yet solved)
# TODO: implement

# Step 15 - classification_accuracy (not yet solved)
# TODO: implement

# Step 16 - loss_fn_of_params (not yet solved)
# TODO: implement

# Step 17 - compute_param_grads (not yet solved)
# TODO: implement

# Step 18 - sgd_update_params (not yet solved)
# TODO: implement

# Step 19 - training_step (not yet solved)
# TODO: implement

# Step 20 - train_mlp (not yet solved)
# TODO: implement

# Step 21 - predict_classes (not yet solved)
# TODO: implement

