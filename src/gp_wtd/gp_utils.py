import jax.numpy as jnp
import numpyro.distributions as dist
import numpy as np
from jax import Array
import pandas as pd
import jax
import logging
from gp_wtd.kernels import imq_kernel
import optax
from gp_wtd.data_utils import constraint_parameters


# 1. Get Choleski factors for posterior and MLL
def get_choleski_factors(y_train_norm: Array, k_train: Array, noise: float | Array, jitter: float = 1e-6) -> tuple[Array, Array]:
    """
    Function to compute choleski factors L and alpha. alpha is the normalization term alpha = (K(x,x) + sigma^2 I)^-1 * y.
    L is the choleski lower triangular used to compute the posterior kernel.

    Params:
        y_train_norm (Array): Vector with experimental values of the property normalized from the acquired datapoints.
        k_train (Array): Kernel matrix from the kernel function. This is the trainining kernel meaning only acquired datapoints are here.
        noise (float): Experimental noise hyperparameter. NOT hyperparameter
        jitter (float)): jitter to prevent numerical instability.
    Returns:
        tuple[Array, Array]: L and alpha Arrays to use for future functions.
    """
    L: Array = jnp.linalg.cholesky(k_train + (noise + jitter) * jnp.eye(k_train.shape[0]))
    alpha: Array = jnp.linalg.solve(jnp.einsum("ij->ji", L), jnp.linalg.solve(L, y_train_norm))

    return L, alpha


# 2. Get posterior predictions mu_D and sigma_D
def compute_posterior(L_choleski: Array, alpha_choleski: Array, k_tt: Array, k_test) -> tuple[Array, Array]:
    """
    Compute closed form posterior parameters using the choleski factors. mean and covariance matrix.
        f_D = k_tt ^T alpha --> mu_D
        k_D = k_test -

    Params:
        L_choleski (Array): L choleski factor obtained by choleski decomposition, used to compute posterior covariance.
        alpha_choleski (Array): alpha computed by choleski decomposition, used to compute posterior parameters.
        k_tt (Array): Covariance matrix between test and train (in that order) points with kernel function.
        k_test (Array): Covariance matrix of the test points with the kernel function.

    Returns:
        tuple[Array, Array]: posterior mean and covariance matrix mu_D and k_D
    """
    mu_D: Array = jnp.einsum("nm, n -> m", k_tt, alpha_choleski)

    v: Array = jnp.linalg.solve(L_choleski, k_tt)
    k_D: Array = k_test - jnp.einsum("mk,mj -> kj", v, v)

    return mu_D, k_D


def compute_neg_mll(params: dict, x_train: Array, y_train_norm: Array) -> Array:
    """
    Computes negative marginal log-likelihood -logp(y|X, varepsilon). This is used to optimize and calculate optimum parameters for the kernel's
    varepsilon parameter.

    Params:
        params (dict): Dictionary of parameters to optimize to get negative mll. varepsilon and noise from assay
        x_train (array): Batch embeddings of training dataset. should already be scaled and normalized.
        y_train_norm (array): Normalized fitness values for the labels of acquired data.

    Returns:
        float: Negative marginal log likelihood of the parameters.

    """
    params_exp: dict = constraint_parameters(params)

    K: Array = imq_kernel(
        batch_embeddings=x_train,
        batch_embeddings_2=x_train,
        embedding_axis=-1,
        varepsilon=params_exp["varepsilon"],
    )

    L_choleski, alpha_choleski = get_choleski_factors(y_train_norm, K, params_exp["noise"])

    mll: Array = (
        -0.5 * jnp.einsum("j,j ->", y_train_norm, alpha_choleski)
        - jnp.sum(jnp.log(jnp.diag(L_choleski)))
        - 0.5 * L_choleski.shape[0] * (jnp.log(2 * jnp.pi))
    )
    return -mll


def training_step(params, optimizer, opt_state, x_train: Array, y_train_norm: Array):

    loss, grads = jax.value_and_grad(compute_neg_mll)(params, x_train, y_train_norm)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)

    return params, opt_state, loss
