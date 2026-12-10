from jax import Array
from jax.typing import ArrayLike
import jax.numpy as jnp
import logging


def imq_kernel(
    batch_embeddings: Array,
    batch_embeddings_2: Array,
    embedding_axis: int = -1,
    varepsilon: float = 0.1,
) -> Array:
    """
    Inverse multiquadratic kernel. This is the euclidean kernel selected for the project.
    k(x,x') = [1 + || x - x'||^2_2]^-1, x in R^N and x' in R^M
    Args:
        batch_embeddings (Array): x array with sequence embeddings.
        batch_embeddings_2 (Array): x' array with sequence embeddings.
        embedding axis (int): Axis where the embeddings are to sum over.
        varepsilon (float): Hyperparameter from RBFs.
        v (str): whether to use the paper version or internet's (ASK)
    Returns:
        Array: NxM Kernel of the sequences. (Square when covariance matrix))
    """
    diff: Array = (
        batch_embeddings[:, None, :] - batch_embeddings_2[None, :, :]
    )  # Expand dims to get square matrix nxn x embedding dim

    return 1 / jnp.sqrt(1 + varepsilon**2 * jnp.sum(diff**2, axis=embedding_axis))
