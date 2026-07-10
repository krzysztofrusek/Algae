"""Aggregated Linear Gaussian State Space Models on the TFP JAX substrate.

Given a fine-grained ``LinearGaussianStateSpaceModel`` describing observations
``x_t``, :func:`aggregate` builds the (exact) state space model describing
non-overlapping window averages ``y_k = mean(x_{2k}, x_{2k+1})`` — and, by
composition, averages over any power-of-two window.

The construction doubles the latent state: the augmented state at step ``k`` is
``u_k = [z_{2k}, w_{2k}]`` where ``z`` is the fine latent state and ``w`` the
fine transition noise.  Then

  ``z_{2k+2} = F² z_{2k} + F w_{2k} + w_{2k+1}``

so the augmented transition is ``[[F², F], [0, 0]]`` with independent
block-diagonal noise ``[w_{2k+1}, w_{2k+2}]``, and the pair average is read out
by the observation matrix ``½ [H + HF, H]`` (since ``x_{2k+1} = H(F z_{2k} +
w_{2k}) + v``), with observation noise scaled by ``√½``.

Note the second block of the *initial* augmented state is distributed as the
fine transition noise, not the fine initial state prior.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tensorflow_probability.substrates import jax as tfp

tfd = tfp.distributions
sts = tfp.sts
tfl = tfp.tf2jax.linalg

__all__ = [
    "aggregate",
    "aggregate_pairs",
    "TimeSeriesPredictor",
    "AggregatedPredictor",
]


def _as_time_fn(value: Any) -> Callable[[Any], Any]:
    """Wrap a static matrix/distribution as a function of the timestep."""
    return value if callable(value) else lambda t: value


def _as_operator(matrix: Any) -> tfl.LinearOperator:
    if isinstance(matrix, tfl.LinearOperator):
        return matrix
    return tfl.LinearOperatorFullMatrix(matrix)


def _bcast_concat(arrays, axis: int) -> jax.Array:
    """Concatenate along `axis`, broadcasting all other dimensions.

    Needed because pieces of the block matrices may carry different batch
    shapes (e.g. a transition matrix batched over sampled STS parameters next
    to an unbatched observation matrix).
    """
    ndim = max(a.ndim for a in arrays)
    arrays = [jnp.reshape(a, (1,) * (ndim - a.ndim) + a.shape) for a in arrays]
    axis = axis % ndim
    target = [max(a.shape[i] for a in arrays) for i in range(ndim)]
    arrays = [
        jnp.broadcast_to(
            a,
            tuple(a.shape[i] if i == axis else target[i] for i in range(ndim)))
        for a in arrays
    ]
    return jnp.concatenate(arrays, axis=axis)


def aggregate_pairs(fine_model: tfd.LinearGaussianStateSpaceModel,
                    num_timesteps: int) -> tfd.LinearGaussianStateSpaceModel:
    """State space model of averages of consecutive observation pairs.

    Args:
      fine_model: model of the fine-grained series ``x_t``.
      num_timesteps: number of aggregated observations.

    Returns:
      Model of ``y_k = (x_{2k} + x_{2k+1}) / 2``, exact in the sense that the
      distribution of ``y`` equals the pushforward of ``fine_model`` (over
      ``2 * num_timesteps`` steps) through pairwise averaging.
    """
    transition_matrix = _as_time_fn(fine_model.transition_matrix)
    observation_matrix = _as_time_fn(fine_model.observation_matrix)
    transition_noise = _as_time_fn(fine_model.transition_noise)
    observation_noise = _as_time_fn(fine_model.observation_noise)
    dtype = fine_model.dtype

    def transition_matrix_fn(t):
        # z_{2t+2} = F(2t+1) (F(2t) z_{2t} + w_{2t}) + w_{2t+1}, so the
        # augmented state [z_{2t}, w_{2t}] advances by [[F1 F0, F1], [0, 0]].
        f0 = _as_operator(transition_matrix(2 * t)).to_dense()
        f1 = _as_operator(transition_matrix(2 * t + 1)).to_dense()
        top = _bcast_concat([f1 @ f0, f1], axis=-1)
        return tfl.LinearOperatorFullMatrix(
            jnp.concatenate([top, jnp.zeros_like(top)], axis=-2))

    def transition_noise_fn(t):
        noise_a = transition_noise(2 * t + 1)
        noise_b = transition_noise(2 * t + 2)
        return tfd.MultivariateNormalLinearOperator(
            loc=_bcast_concat([noise_a.mean(), noise_b.mean()], axis=-1),
            scale=tfl.LinearOperatorBlockDiag([noise_a.scale, noise_b.scale]))

    def observation_matrix_fn(t):
        # y_t = (x_{2t} + x_{2t+1}) / 2 with x_{2t+1} = H1 (F0 z_{2t} + w_{2t}).
        f0 = _as_operator(transition_matrix(2 * t)).to_dense()
        h0 = _as_operator(observation_matrix(2 * t)).to_dense()
        h1 = _as_operator(observation_matrix(2 * t + 1)).to_dense()
        return tfl.LinearOperatorFullMatrix(
            jnp.asarray(0.5, dtype) * _bcast_concat([h0 + h1 @ f0, h1],
                                                    axis=-1))

    def observation_noise_fn(t):
        noise = observation_noise(2 * t)
        num_rows = noise.event_shape[-1]
        return tfd.MultivariateNormalLinearOperator(
            loc=noise.mean(),
            scale=noise.scale.matmul(
                tfl.LinearOperatorScaledIdentity(
                    num_rows, jnp.sqrt(jnp.asarray(0.5, dtype)))))

    # The second block of the initial augmented state is the transition noise
    # w_0 driving z_1 = F z_0 + w_0.
    prior = fine_model.initial_state_prior
    noise0 = transition_noise(0)
    initial_state_prior = tfd.MultivariateNormalLinearOperator(
        loc=_bcast_concat([prior.mean(), noise0.mean()], axis=-1),
        scale=tfl.LinearOperatorBlockDiag([prior.scale, noise0.scale]))

    return tfd.LinearGaussianStateSpaceModel(
        num_timesteps=num_timesteps,
        transition_matrix=transition_matrix_fn,
        transition_noise=transition_noise_fn,
        observation_matrix=observation_matrix_fn,
        observation_noise=observation_noise_fn,
        initial_state_prior=initial_state_prior)


def aggregate(fine_model: tfd.LinearGaussianStateSpaceModel,
              num_timesteps: int,
              factor: int = 4) -> tfd.LinearGaussianStateSpaceModel:
    """Model of `factor`-window averages of `fine_model` observations.

    `factor` must be a power of two; pairwise aggregation is composed
    ``log2(factor)`` times.
    """
    if factor < 2 or factor & (factor - 1):
        raise ValueError(f"factor must be a power of two >= 2, got {factor}")
    model = fine_model
    while factor > 1:
        model = aggregate_pairs(model, num_timesteps)
        factor //= 2
    return model


def _default_seed():
    return jax.random.PRNGKey(0)


@dataclasses.dataclass
class TimeSeriesPredictor:
    """Fits a structural time series model to a fine-grained series.

    Override :meth:`model` (e.g. via a mixin) to customize the STS model.
    """
    ts: Any
    num_forecast_steps: int = 0
    posterior: Any = None

    @property
    def train_ts(self) -> np.ndarray:
        ts = np.asarray(self.ts)
        return ts[:-self.num_forecast_steps] if self.num_forecast_steps else ts

    def model(self) -> sts.StructuralTimeSeries:
        coefficients_prior = tfd.MultivariateNormalDiag(
            loc=jnp.zeros([1]), scale_diag=0.5 * jnp.ones([1]))
        autoregressive = sts.Autoregressive(
            order=1,
            coefficients_prior=coefficients_prior,
            observed_time_series=self.train_ts,
            name="autoregressive")
        return sts.Sum([autoregressive], observed_time_series=self.train_ts)

    def _fit(self, pinned, num_variational_steps, learning_rate, seed):
        init_seed, fit_seed = jax.random.split(seed)
        init_fn, build_fn = (
            tfp.experimental.vi.build_factored_surrogate_posterior_stateless(
                event_shape=pinned.event_shape,
                bijector=pinned.experimental_default_event_space_bijector()))
        optimized_params, losses = tfp.vi.fit_surrogate_posterior_stateless(
            pinned.unnormalized_log_prob,
            build_surrogate_posterior_fn=build_fn,
            initial_parameters=init_fn(init_seed),
            optimizer=optax.adam(learning_rate),
            num_steps=num_variational_steps,
            jit_compile=True,
            seed=fit_seed)
        self.posterior = build_fn(*optimized_params)
        return losses

    def pinned_distribution(self):
        """Joint distribution over parameters, pinned at the observed series.

        The unpinned event parts follow ``self.model().parameters`` order;
        ``unnormalized_log_prob`` accepts them positionally.  This is the
        inference target used by :meth:`fit` and is equally suited for MCMC.
        """
        model = self.model()
        return model.joint_distribution(
            observed_time_series=self.train_ts[..., np.newaxis])

    def fit(self,
            num_variational_steps: int = 200,
            learning_rate: float = 0.1,
            seed: jax.Array | None = None):
        """Runs stochastic variational inference; returns the ELBO loss curve."""
        seed = _default_seed() if seed is None else seed
        return self._fit(self.pinned_distribution(), num_variational_steps, learning_rate,
                         seed)

    def parameter_samples(self, num_samples: int, seed: jax.Array):
        samples = self.posterior.sample(num_samples, seed=seed)
        return list(samples.values() if hasattr(samples, "values") else samples)

    def forecast(self, num_posterior: int = 50,
                 seed: jax.Array | None = None) -> tfd.Distribution:
        seed = _default_seed() if seed is None else seed
        return sts.forecast(
            self.model(),
            observed_time_series=self.train_ts,
            parameter_samples=self.parameter_samples(num_posterior, seed),
            num_steps_forecast=self.num_forecast_steps)


@dataclasses.dataclass
class AggregatedPredictor(TimeSeriesPredictor):
    """Jointly fits a fine series `ts` and a `factor`-aggregated series `ts2`.

    Both series share the STS parameters; `ts2` is modeled through
    :func:`aggregate` of the fine state space model.
    """
    ts2: Any = None
    factor: int = 4

    @property
    def train_ts2(self) -> np.ndarray:
        return np.asarray(self.ts2)

    def pinned_distribution(self):
        model = self.model()
        num_fine = self.train_ts.shape[0]
        num_coarse = self.train_ts2.shape[0]
        factor = self.factor
        root = tfd.JointDistributionCoroutine.Root

        def joint():
            param_vals = []
            for param in model.parameters:
                param_val = yield root(param.prior)
                param_vals.append(param_val)
            fine_dist = model.make_state_space_model(num_fine, param_vals)
            yield fine_dist
            yield aggregate(fine_dist, num_coarse, factor=factor)

        joint_dist = tfd.JointDistributionCoroutine(joint)
        num_params = len(model.parameters)
        return joint_dist.experimental_pin(
            *([None] * num_params),
            self.train_ts[..., np.newaxis],
            self.train_ts2[..., np.newaxis])
