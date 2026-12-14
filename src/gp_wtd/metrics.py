import jax.numpy as jnp
import numpy as np
import moocore
from jax import Array
import pandas as pd
from jax import random
from jax import vmap
import jax


def compute_epsilon_regret(pareto_arms: Array, candidate_arms: Array) -> Array:
    """
    Computes the epsilon matrix of all pareto arms vs all candidates for regret calculations.
    Args:
        pareto_arms (Array):
        candidate_arms (Array):

    Returns:
        Array: Epsilon values matrix which is size |pareto_arms| x |candidate arms|
    """
    distances: Array = pareto_arms[:, None, :] - candidate_arms[None, :, :]
    return jnp.max(distances, axis=-1)


def adjustment_regret(epsilons: Array) -> Array:
    """
    Finds adjustment regret. This is defined as the minimun value epsilon needed to add
    to a candidate of the selected pool to weakly dominate ANY of the true pareto set
    members.

    Args:
        epsilons (Array): Array containing the maximun distance of each candidate to each true pareto set member (|paerto_set| x |candidates|)
    Returns:
        Array: the sum of the minimum epsilon needed per candidate to at least be as good as one of the true pareto set members.
                also seen as the cumulative regret per batch chosen.
    """

    min_epsilon_per_candidate: Array = jnp.min(epsilons, axis=0)

    return jnp.einsum("i->", min_epsilon_per_candidate)


def get_regret_arm(pareto_arm: Array, candidate_hitory_arm: Array) -> Array:
    """
    Computes the cumulative regret of a pareto arm, calculated using the history
    of the chosen candidates selected with the minimum maximum gap to the
    specific arm. The logic is picking the candidate closest to the PO arm and get
    the maximun distance across objectives.

    Args:
        pareto_arm (Array): True pareto candidate, an Array composed of the values of the objectives being optimized.(fitness)
        candidate_history_arm: The list of all the candidates selected in the previous rounds which had the minimun max gap across
        objective dimension.

    Returns:
        Array: Returns the regret corresponding to the least covered dimension. (dimension with the biggest regret)

    """

    regret: Array = jnp.einsum("nk -> k", pareto_arm - candidate_hitory_arm)
    return jnp.max(regret)


batch_regret_arms = vmap(fun=get_regret_arm, in_axes=(0, 0))


def get_coverage_regret(
    epsilons: Array, pareto_set: Array, candidates_selected: Array, arms_history: Array
) -> tuple[Array, Array]:  # arm history must exist outside as the empty in the first round.
    """
    Computes the coverage regret. This metric evaluates how well the algorithm approximates the PO arms in
    the true pareto front. Measures the discrepancy in terms of fitness across all K objectives between the PO
    arms and the nearest candidate selected by the algorithm. it returns the largest regret across objective
    dimensions across all pareto arms.

    Args:
        epsilons (Array): Array containing the maximun distance of each candidate to each true pareto set member (|paerto_set| x |candidates|)
        pareto_set (Array): True non-dominated candidates from the dataset.
        candidates_selected (Array): Candidates selected by the decision taking algorithm at round t
        arms_history (Array): Array with the history of all the arms with the smallest largest gap across all objective dimensions for each arm.

    Returns:
        tuple: Returns updated arm history for next rounds, and the actual coverage value for that round.
    """

    representatives_per_pareto_arm: Array = jnp.argmin(epsilons, axis=-1)
    choices_per_arm = candidates_selected[representatives_per_pareto_arm]
    candidates_over_rounds: Array = jnp.concatenate((arms_history, choices_per_arm[:, None, :]), axis=1)
    regret_per_arm: Array = batch_regret_arms(pareto_set, candidates_over_rounds)

    return candidates_over_rounds, jnp.max(regret_per_arm)
