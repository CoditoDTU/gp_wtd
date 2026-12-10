import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike
from numpy.typing import NDArray
import numpy as np
import jax


def constraint_parameters(params: dict) -> dict:

    return {
        "varepsilon": jax.nn.softplus(params["varepsilon"]),
        "noise": jax.nn.softplus(params["noise"]),
    }


def get_median_embeddings(embeddings: Array) -> Array:
    """
    Returns median euclidean distance from the batch of embeddings.
    used for varepsilon.
    Args:
        embeddings (Array): Batch embeddings of sequences
    Returns:
        Array: median of the euclidean distance of the batch of embeddings.
    """
    euclidean_distance: Array = jnp.sum(
        (embeddings[:, None, :] - embeddings[None, :, :]) ** 2, axis=-1
    )
    pairwise_distances: Array = jnp.sqrt(
        euclidean_distance[jnp.triu_indices(euclidean_distance.shape[0], k=1)]
    )

    return jnp.median(pairwise_distances)


def normalize_1D_array(vector: Array) -> Array:
    return (vector - vector.mean()) / vector.std()


def normalize_embeddings(unnormalized_embeddings: Array, batch_dimension: int) -> Array:
    """
    Normalize function. It will take a batch of embeddings of any dimension, and return the normalized embeddings.
    The normalization will be : Xi - mu(X)/ std(X) where X is the batch and X_i is each element
    Args:
        unnormalized_embeddings: jax/numpy array tensor with all the embeddings corresponding to sequences.
        batch_dimension: Dimension where the batch is, the mean and std will take based on this index. e.g. shape(2,1280) --> batch_dimension = 2

    Returns:
        Array: Array with Normalized embeddings.
    """
    mean_embeddings = unnormalized_embeddings.mean(axis=batch_dimension)
    std_embeddings = unnormalized_embeddings.std(axis=batch_dimension)
    return (unnormalized_embeddings - mean_embeddings) / std_embeddings


def rescale_embedding(
    embedding: Array,
    alphabet_size: int,
    sequence_length: int | Array,
    embedding_dimension: int,
    epsilon: float = 0.1,
) -> Array:
    """
    Re-scale of embedding function according to Amin et.al to ensure discrete masses in kernels.
    Args:
        embedding: Embedding tensor
        alphabet_size: is the magnitude of the vocabulary e.g |B| = 4 for DNA and |B| = 20 for proteins
        epsilon: hyperparameter, defaults to 0.1 based on the values used for Amin et.al
        embedding_dimension: axis where the embedding is, this is to make sure the re-scale occurs properly.
    Returns:
        Array: re-scaled embedding function tensor ready for going into a euclidean kernel.
    """
    scale_factor = alphabet_size ** (
        (1 + epsilon) * sequence_length / jnp.size(embedding, axis=embedding_dimension)
    )

    return embedding * scale_factor


def compute_test_indices(train_indices: Array, full_dataset: Array) -> tuple:
    """
    Computes the complement test indices based on the training points selected for the round. Indices
    can be shared across x and ys as they reference the same candidate across datasets.

    Args:
        train_indices (Array): Array with the current round train indices.
        full_dataset (Array): Array with the full dataset to apply the mask to

    Returns:
        tuple: returns a tuple with the requested indices which can be used to select test embeddings.
    """
    mask: Array = jnp.ones_like(full_dataset, dtype=bool).at[train_indices].set(False)
    test_mask: Array = jnp.any(mask, axis=-1)

    return jnp.where(test_mask)


def compute_test_indices_seqs(train_indices: Array, full_dataset: NDArray) -> NDArray:
    """
    Computes the complement test indices based on the training points selected for the round. Indices
    can be shared across x and ys as they reference the same candidate across datasets.

    Args:
        train_indices (Array): Array with the current round train indices.
        full_dataset (NDArray): Array with the full dataset to apply the mask to

    Returns:
        NDArray: returns a tuple with the requested indices which can be used to select test embeddings.
    """
    mask: NDArray = np.ones_like(full_dataset, dtype=bool)
    mask[train_indices] = False

    return np.nonzero(mask)[0]
