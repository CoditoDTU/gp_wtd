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


def k_custom(pareto_indices: Array, train_indices: Array, distance_matrix: Array) -> Array:
    """
    Returns custom kernel matrix where the diagonal values are inversely proportional
    to the the sum of similarities between the candidate and the train dataset. these
    similarities come from a pre-computed kernel or similarity matrix.

    Args:
        pareto_indices: (Array): Pareto candidates indices from the general dataset
        train_indices(Array): Train indices
        distance_matrix (Array): Similarity matrix of the whole dataset.

    Returns:
        Array: Similarity matrix with diagonal inversely proportional to pareto candidate's similarity to training set
    """

    pareto_matrix: Array = distance_matrix[jnp.ix_(pareto_indices, pareto_indices)]

    pareto_train_sim_matrix: Array = distance_matrix[jnp.ix_(pareto_indices, train_indices)]

    diag_values = train_indices.size * jnp.ones_like(pareto_indices) / jnp.einsum("pn -> p", pareto_train_sim_matrix)

    return jnp.fill_diagonal(pareto_matrix, diag_values, inplace=False)


def select_candidates_distance(k_custom: Array, q_batch: int) -> Array:
    """
    Selects recursively the top q candidates dissimilar to the training set
    and the pareto front candidates.
    1) gets the candidate with the highest diagonal (more dissimilar to the training set)
    2) For picking next candidate, we identify the candidate that will give the highest
    determinant with the current candidate selection. high determinant values represent
    dissimilarity of the candidate with the previous selections.
    3) repeat until obtaining q candidates.
    Args:
        k_custom: Custom similarity matrix
        q_batch: amount of candidates to choose from
    Returns:
        Array: Array with selected indices of the pareto front
    """
    if q_batch > k_custom.shape[0]:
        raise ValueError("Batch size larger than pareto set, select lower value please.")

    candidates: Array = jnp.array([], dtype=int)
    matrix_indices: Array = jnp.arange(k_custom.shape[0])

    for i in range(q_batch):
        if i == 0:
            q_candidate: Array = jnp.argmax(jnp.diag(k_custom))
        else:
            indices_to_go: Array = matrix_indices[~jnp.isin(matrix_indices, candidates)]
            expanded_candidate_indices: Array = jnp.tile(candidates, reps=(indices_to_go.size, 1))

            candidates_matrix_indices: Array = jnp.concat((expanded_candidate_indices, indices_to_go[:, None]), axis=-1)

            candidates_matrices: Array = jnp.array([k_custom[jnp.ix_(ix, ix)] for ix in candidates_matrix_indices])

            candidates_determinants: Array = jnp.linalg.det(candidates_matrices)

            q_candidate: Array = indices_to_go[jnp.argmax(candidates_determinants)]

        candidates = jnp.append(candidates, q_candidate)

    return candidates


def qPOTS(
    k_posteriors: Array,
    distance_matrix: Array,
    x_train_indices: Array,
    x_test_indices: Array,
    q_batch: int = 1,
) -> Array:
    """
    qPOTS sampling. Acquisition function based on the probability of the candidates to be
    pareto optimal. 1) Computes pareto front from posteriors 2) selects q candidates according
    to their dissimilarity both to the training set and pareto candidates.
    Args:
        k_posteriors (Array): Array NxK, where N is the number of candidates being tested, and K is the numberof objective functions (biochemical properties).
        distance_matrix (Array): Pre-computed DxD similarity matrix of whole Dataset to explore
        x_train_indices (Array): Array with the indices of observed points(embeddings R^nxd) from previous selection rounds.\
        x_test_indices (Array): Array with the indices of test set 
        q (int): Batch size of acquisition to make per round.
    Returns:
        Array: Returns an array with the indices of chosen candidates to acquire for next round.
    """

    if q_batch > k_posteriors.shape[0]:
        raise ValueError("Batch size q larger than actual test candidates. Please select a lower value.")

    pareto_indices: Array = jnp.where(moocore.is_nondominated(k_posteriors, maximise=True))[0]

    pareto_candidates_indices: Array = x_test_indices[pareto_indices]  # pareto indices from the 175 dataset

    sim_matrix: Array = k_custom(pareto_candidates_indices, x_train_indices, distance_matrix)

    selected_pareto_indices: Array = pareto_candidates_indices[select_candidates_distance(k_custom=sim_matrix, q_batch=q_batch)]

    return selected_pareto_indices
