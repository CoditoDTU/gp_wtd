import jax.numpy as jnp
import numpyro.distributions as dist
from jax import Array
import pandas as pd
import jax
import logging
import optax
import moocore
import logging
from jax import vmap, random

from gp_wtd.kernels import imq_kernel
from gp_wtd.data_utils import (
    normalize_embeddings,
    rescale_embedding,
    compute_test_indices_seqs,
    get_median_embeddings,
    normalize_1D_array,
    constraint_parameters,
)
from gp_wtd.gp_utils import get_choleski_factors, compute_posterior, training_step
from gp_wtd.qpots_utils import qPOTS
from numpy.typing import NDArray
import numpy as np

# def main():

#     logging.basicConfig(
#         filename="/Users/codito/Code/personal_projects/gp_wtd/logs/logs.log",
#         encoding="utf-8",
#         level=logging.DEBUG,
#         filemode="w",
#     )

#     # 1. We load data: Re-scaled normalized embeddings
#     dataset_embeddings: Array = jnp.load(
#         file="/Users/codito/Code/personal_projects/gp_wtd/data/raw/rescaled_embeddings_test.npy"
#     )

#     # Load dataset with labels.
#     df = pd.read_csv(
#         "/Users/codito/Code/personal_projects/gp_wtd/data/processed/adk_ml_sol_dataset.csv",
#     )

#     sequence_pool: list = list(df["sequence"])

#     fitness: dict = {
#         "solubility": jnp.array(df["solubility"]),
#         "thermostability": jnp.array(df["temperature"]),
#         "kcat/km": jnp.array(df["log10_kcatkm"]),
#     }

#     raise NotImplementedError

#     for i, seed in seeds:  # Results across seeds.

#         key = jax.random.key(i)

#         dataset: Array = []
#         for round in rounds:  # Experimental rounds, should be low in number
#             # 1) Acquire data selected from previous round: random, logp, potts model or qpots.

#             F_star: Array = jnp.array([])  # R^nxk
#             K_star: Array = jnp.array([])  # vector of kernels
#             regret: list = list([])

#             for i, fitness in fitnesses:
#                 var_epsilon_list, sigma_list = get_hyperparameters(
#                     fitness, dataset_round
#                 )  # calculation of hyperparameters at each experimental round.

#                 k_train: Array = imq_kernel(dataset_round(x), var_epsilon_list)
#                 k_train, k_tt, k_test = get_kernels(x_train, x_test, var_epsilon_list)
#                 L_factor, alpha_factor = get_choleski_factors(
#                     y_train_norm=dataset_round(y), k_train=k_train
#                 )
#                 mu_D, sigma_D = compute_posterior(
#                     L_choleski=L_factor,  # Actual posterior per fitness type.
#                     alpha_choleski=alpha_factor,
#                     k_tt=ktt,
#                     k_test=ktest,
#                 )
#                 F_star.append(mu_D.T)
#                 K_star.append(sigma_D)

#         selected_x: Array = qpots(
#             F_star, q_size
#         )  # Decides which observations out of all we should pick
#         dataset.append(selected_x)
#         moor_regret_t = [f_true(selected_x) - F_star(selectedx)].mean()
#         regret.append(moor_regret_t)
#         # save_metrics() to plot afterwards.


logging.basicConfig(
    filename="/Users/codito/Code/personal_projects/gp_wtd/logs/logs.log",
    encoding="utf-8",
    level=logging.DEBUG,
    filemode="w",
)
logging.getLogger("jax").setLevel(logging.WARNING)

# logger = logging.getLogger

batch_rescale = vmap(fun=rescale_embedding, in_axes=(0, None, 0, None, None))


def main():

    # Hyper parameters

    NROUNDS: int = 2
    BATCH: int = 1
    N_SEEDS: int = 1
    SEEDS: Array = jnp.arange(N_SEEDS)
    initial: int = 5

    # MLE Hyperparameters:
    LR: float = 0.1
    noise: float = 0.1
    STEPS: int = 50

    # 1. Loading all Data

    df = pd.read_csv("/Users/codito/Code/personal_projects/gp_wtd/data/processed/adk_ml_sol_dataset.csv").drop("Unnamed: 0", axis=1)

    fitnesses: list = ["solubility", "thermostability", "activity"]

    fitness_labels: dict = {
        fitnesses[0]: jnp.array(df["solubility"]),
        fitnesses[1]: jnp.array(df["temperature"]),
        fitnesses[2]: jnp.array(df["log10_kcatkm"]),
    }

    sequence_pool: NDArray = np.asarray(df["sequence"], dtype=str)
    dataset_lengths: Array = jnp.array(np.loadtxt("/Users/codito/Code/personal_projects/gp_wtd/data/processed/adk_175_lengths.txt"))

    # Embeddings:

    embeddings: dict = {
        fitnesses[0]: jnp.load("/Users/codito/Code/personal_projects/gp_wtd/data/raw/adk_175_mpnnsol_reps_raw.npy"),
        fitnesses[1]: jnp.load("/Users/codito/Code/personal_projects/gp_wtd/data/raw/adk_175_thermompnn_embeddings_raw.npy"),
        fitnesses[2]: jnp.load("/Users/codito/Code/personal_projects/gp_wtd/data/raw/adk_175_esm2_embedddings_raw.npy"),
    }

    X_fake: Array = embeddings["thermostability"]  # This will change

    for seed in SEEDS:

        random_key = jax.random.key(seed=seed)
        key, subkey = jax.random.split(random_key)

        initial_indices: Array = jax.random.choice(a=jnp.arange(sequence_pool.size), key=key, shape=(initial,))

        train_indices: Array = initial_indices
        logging.info(f"Initial training indices:{train_indices}")

        for i in range(NROUNDS):

            test_indices: Array = jnp.array(compute_test_indices_seqs(train_indices, full_dataset=sequence_pool))

            k_posteriors_list: list = []
            losses_per_fitnes: list = []

            logging.info(f"Beggining round {i + 1}")

            for fitness in fitnesses:
                # 1. Data for each fitness

                x_train: Array = embeddings[fitness][train_indices]
                y_train: Array = normalize_1D_array(fitness_labels[fitness][train_indices])
                x_test: Array = embeddings[fitness][test_indices]

                logging.info(f"Biochemical property: {fitness}")
                logging.debug(f"std of train labels: {y_train.mean(), y_train.std()}")
                logging.debug(f"shape of train: {x_train.shape}")
                logging.debug(f"shape of test:{x_test.shape}")

                x_train_normscaled: Array = batch_rescale(
                    normalize_embeddings(x_train, batch_dimension=0),
                    20,
                    dataset_lengths[train_indices],
                    0,
                    0.1,
                )

                x_test_normscaled: Array = batch_rescale(
                    normalize_embeddings(x_test, batch_dimension=0),
                    20,
                    dataset_lengths[test_indices],
                    0,
                    0.1,
                )

                median_distance: Array = get_median_embeddings(x_train_normscaled)

                logging.debug(f"median distance:{median_distance}")

                # Fit each GP:ß
                params_fitness: dict = {
                    "varepsilon": 1 / median_distance,  # for the IMQ kernel
                    "noise": 0.01,  # for the assay noise
                }
                optimizer = optax.adam(learning_rate=LR)
                opt_state = optimizer.init(params=params_fitness)

                losses: list = []
                logging.debug(f"params before training: {params_fitness}")

                for j in range(STEPS):
                    params_fitness, opt_state, loss = training_step(params_fitness, optimizer, opt_state, x_train_normscaled, y_train)
                    losses.append(loss)
                    params_fitness = constraint_parameters(params_fitness)

                logging.debug(f"params after training: {params_fitness}")

                # Compute posterior

                k_train: Array = imq_kernel(
                    batch_embeddings=x_train_normscaled,
                    batch_embeddings_2=x_train_normscaled,
                    varepsilon=params_fitness["varepsilon"],
                )
                k_tt: Array = imq_kernel(
                    batch_embeddings=x_train_normscaled, batch_embeddings_2=x_test_normscaled, varepsilon=params_fitness["varepsilon"]
                )
                k_test: Array = imq_kernel(
                    batch_embeddings=x_test_normscaled, batch_embeddings_2=x_test_normscaled, varepsilon=params_fitness["varepsilon"]
                )

                logging.debug(f"K train: {k_train.shape}")
                logging.debug(f"K tt: {k_tt.shape}")
                logging.debug(f"K test{k_test.shape}")

                L, alpha = get_choleski_factors(y_train, k_train, noise=params_fitness["noise"])

                if jnp.all(jnp.diag(L) < 0):
                    raise ValueError("L factor from choleski is ill")

                logging.debug(f"alpha shape:{alpha.shape}")
                mu_D, k_D = compute_posterior(L, alpha, k_tt, k_test)

                logging.debug(f"posterior mean:{mu_D.shape}")

                logging.debug(f"posterior variance: {k_D.shape}")
                logging.debug(f"kernel: {jnp.diag(k_D).min()}")

                f_star: Array = dist.MultivariateNormal(loc=mu_D, covariance_matrix=k_D).sample(subkey)
                logging.debug(f"posterior sample shape :{f_star.shape}")
                k_posteriors_list.append(f_star)

            # Decision taking algorithm:

            k_posteriors: Array = jnp.vstack(k_posteriors_list).T
            logging.debug(f"k_posteriors | F_star shape:{k_posteriors.shape}\n")

            chosen_candidates: Array = qPOTS(
                k_posteriors=k_posteriors,
                sequences_space=X_fake,  # this has to change
                x_train_indices=train_indices,
                x_test_indices=test_indices,
                q_batch=BATCH,
            )

            logging.info(f"chosen candidates: {chosen_candidates}")
            logging.info(sequence_pool[chosen_candidates])

            train_indices: Array = jnp.hstack((train_indices, chosen_candidates))
            logging.info(f"updated train indices {train_indices}")


if __name__ == "__main__":
    main()
