import jax.numpy as jnp
from jax import Array
import logging
import moocore

"""
All code for qPOTs has been based on the implementation of the code found in
https://github.com/csdlpsu/qpots/blob/main/qpots/utils/utils.py

Code was not strictly reused but logic is adapted to the current codebase
"""


def compute_maxmin_distance(set_a: Array, set_b: Array) -> Array:
    """
    Computes maxmin distance matrix between 2 sets of vectors. This function uses the euclideand distance.

    Args:
        set_a (Array): First set of points (X_star in the project) R^N
        set_b (Array): Second set of points (x_train in the project) R^n

    Returns:
        Array: Returns Nxn matrix with the pairwise euclidean distance.  # (Its like an outer product but each entry is the euclidean distance)
    """

    squared_diff: Array = (set_a[:, None, :] - set_b) ** 2

    pairwise_distance: Array = jnp.sqrt(jnp.einsum("mnd->mn", squared_diff))  # Euclidean distance matrix

    return pairwise_distance


def select_candidates(X_star: Array, x_train: Array, q_batch: int = 1, default_mode: bool = True) -> Array:
    """
    Selects candidates according to maxmin distance between Pareto set and training points.

    Args:
        X_star (Array): Pareto set embeddings.
        x_train (Array): Training set embeddings
        q_batch (int): Number of candidates to select.

    Returns:
        Array: Indices array corresponding to selected q candidates.

    """
    if q_batch > X_star.shape[0]:
        raise ValueError("Batch size larger than pareto set, select lower value please.")
    pairwise_distances: Array = compute_maxmin_distance(X_star, x_train)

    if default_mode:
        sorted_candidates_indices: Array = jnp.argsort(jnp.min(pairwise_distances, axis=-1))

        return sorted_candidates_indices[-q_batch:]
    else:
        raise NotImplementedError("Not implemented yet")


def qPOTS(
    k_posteriors: Array,
    sequences_space: Array,  # This will become an str array.
    x_train_indices: Array,
    x_test_indices: Array,
    q_batch: int = 1,
) -> Array:
    """
    qPOTS sampling. Acquisition function based on the probability of the candidates to be
    pareto optimal. 1) Computes pareto front from posteriors 2) selects candidates according
    to maxmin distance. 3) Repeats the process until the getting q samples.

    Args:
        k_posteriors (Array): Array NxK, where N is the number of candidates being tested, and K is the numberof objective functions (biochemical properties).
        sequence_space (Array): Pre-selected wild-type library 
        x_train_indices (Array): Array with the indices of observed points(embeddings R^nxd) from previous selection rounds.\
        x_test_indices (Array): Array with the indices of test set 
        q (int): Batch size of acquisition to make per round.
    Returns:
        Array: Returns an array with the indices of chosen candidates to acquire for next round.
    """

    if q_batch > k_posteriors.shape[0]:
        raise ValueError("Batch size q larger than actual test candidates. Please select a lower value.")

    pareto_indices: Array = jnp.where(moocore.is_nondominated(k_posteriors, maximise=True))[0]
    # logging.debug("pareto indices:", pareto_indices)
    X_star: Array = sequences_space[x_test_indices][pareto_indices]

    X_star_selected_indices: Array = select_candidates(X_star, sequences_space[x_train_indices], q_batch=q_batch)
    # logging.debug("X_star selected candidates", X_star_selected_indices)

    chosen_candidates_indices: Array = x_test_indices[pareto_indices[X_star_selected_indices]]

    return chosen_candidates_indices
