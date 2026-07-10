import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorflow_probability.substrates import jax as tfp

import algae

tfd = tfp.distributions
sts = tfp.sts


def ar2_lgssm(num_timesteps):
    """A small AR(2)-like LGSSM with a nontrivial (non-diagonal) state."""
    return tfd.LinearGaussianStateSpaceModel(
        num_timesteps=num_timesteps,
        transition_matrix=jnp.array([[0.6, -0.2], [1.0, 0.0]]),
        transition_noise=tfd.MultivariateNormalDiag(
            scale_diag=jnp.array([0.1, 0.02])),
        observation_matrix=jnp.array([[1.0, 0.5]]),
        observation_noise=tfd.MultivariateNormalDiag(
            scale_diag=jnp.array([0.05])),
        initial_state_prior=tfd.MultivariateNormalDiag(
            loc=jnp.array([0.3, -0.1]), scale_diag=jnp.array([0.2, 0.2])))


def window_means(samples, factor):
    """Non-overlapping window averages along the time axis of [N, T, 1]."""
    n, t, d = samples.shape
    return samples.reshape(n, t // factor, factor, d).mean(axis=2)


@pytest.mark.parametrize("factor", [2, 4])
def test_aggregate_matches_windowed_fine_samples(factor):
    """The aggregated model is the exact pushforward under window averaging."""
    num_coarse = 5
    fine = ar2_lgssm(factor * num_coarse)
    agg = algae.aggregate(fine, num_coarse, factor=factor)

    num_samples = 200_000
    fine_samples = fine.sample(num_samples, seed=jax.random.PRNGKey(1))
    empirical = np.asarray(window_means(fine_samples, factor)[..., 0])
    model_samples = np.asarray(
        agg.sample(num_samples, seed=jax.random.PRNGKey(2))[..., 0])

    np.testing.assert_allclose(
        empirical.mean(axis=0), model_samples.mean(axis=0), atol=3e-3)
    np.testing.assert_allclose(
        np.cov(empirical, rowvar=False),
        np.cov(model_samples, rowvar=False),
        atol=3e-4)


def test_aggregate_log_prob_matches_analytic_ar1():
    """For AR(1) pair averages, compare log_prob against the exact MVN."""
    num_coarse, factor = 3, 2
    num_fine = num_coarse * factor
    phi, q, r, s0 = 0.7, 0.1, 0.05, 0.2

    fine = tfd.LinearGaussianStateSpaceModel(
        num_timesteps=num_fine,
        transition_matrix=jnp.array([[phi]]),
        transition_noise=tfd.MultivariateNormalDiag(scale_diag=jnp.array([q])),
        observation_matrix=jnp.array([[1.0]]),
        observation_noise=tfd.MultivariateNormalDiag(scale_diag=jnp.array([r])),
        initial_state_prior=tfd.MultivariateNormalDiag(
            scale_diag=jnp.array([s0])))

    # Joint covariance of the latent AR(1) states z_0..z_{T-1}.
    var = np.zeros(num_fine)
    var[0] = s0**2
    for t in range(1, num_fine):
        var[t] = phi**2 * var[t - 1] + q**2
    cov_z = np.array([[phi**abs(i - j) * var[min(i, j)]
                       for j in range(num_fine)] for i in range(num_fine)])
    cov_x = cov_z + r**2 * np.eye(num_fine)
    avg = np.kron(np.eye(num_coarse), np.full((1, factor), 1.0 / factor))
    exact = tfd.MultivariateNormalFullCovariance(
        covariance_matrix=jnp.asarray(avg @ cov_x @ avg.T, jnp.float32))

    agg = algae.aggregate(fine, num_coarse, factor=factor)
    y = agg.sample(7, seed=jax.random.PRNGKey(3))
    np.testing.assert_allclose(
        np.asarray(agg.log_prob(y)),
        np.asarray(exact.log_prob(y[..., 0])),
        rtol=1e-4, atol=1e-4)


def test_aggregate_rejects_bad_factor():
    fine = ar2_lgssm(8)
    with pytest.raises(ValueError):
        algae.aggregate(fine, 2, factor=3)


def synthetic_series(seed=2323, n_fine=6, n_coarse=5, alpha=0.75):
    rng = np.random.RandomState(seed)
    ts = [rng.normal(scale=0.1)]
    for _ in range(n_fine + 4 * n_coarse):
        ts.append(alpha * ts[-1] + rng.normal(scale=0.1))
    coarse = np.mean(np.reshape(ts[:-(n_fine + 1)], (n_coarse, 4)), axis=1)
    fine = np.array(ts[-(n_fine + 1):])
    return fine.astype(np.float32), coarse.astype(np.float32)


def test_predictor_fit_smoke():
    fine, _ = synthetic_series()
    predictor = algae.TimeSeriesPredictor(ts=fine)
    losses = predictor.fit(num_variational_steps=3, seed=jax.random.PRNGKey(0))
    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses))
    samples = predictor.posterior.sample(5, seed=jax.random.PRNGKey(1))
    assert len(predictor.parameter_samples(5, jax.random.PRNGKey(1))) == len(
        predictor.model().parameters)


def test_aggregated_predictor_fit_smoke():
    fine, coarse = synthetic_series()
    predictor = algae.AggregatedPredictor(ts=fine, ts2=coarse)
    losses = predictor.fit(num_variational_steps=3, seed=jax.random.PRNGKey(0))
    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses))
