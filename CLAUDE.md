# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Algae (Aggregated Linear Gaussian State Space Models) is experimental research code for estimating Linear Gaussian
State Space Models (LGSSMs) from time series observed at different aggregation levels (e.g. a short fine-grained
segment plus a longer segment available only as averages over windows of 4). It runs on **TensorFlow Probability's
JAX substrate** (`tfp-nightly[jax]`) — there is no TensorFlow dependency; everything is JAX + optax, with explicit
PRNG keys and the stateless VI APIs.

The core question the code answers: given a fine-grained LGSSM, construct the *exact* SSM describing window
averages of its observations, and jointly fit fine + aggregated data to sharpen posterior estimates of the model
parameters (e.g. an AR(1) coefficient).

## Commands

Environment is managed with uv:

- `uv sync` — create/update the environment (dev group includes pytest and jupyter).
- `uv run pytest` — run tests; single test: `uv run pytest tests/test_ssm.py::test_aggregate_log_prob_matches_analytic_ar1`.
- `uv run jupyter nbconvert --to notebook --execute --inplace examples/Demo.ipynb` — re-execute the demo
  (this also regenerates `rc/posterior_c.svg`, the README figure).

## Architecture

- `src/algae/ssm.py` — everything:
  - `aggregate_pairs(fine_model, num_timesteps)` — the core construction. Augments the latent state to
    `u_k = [z_2k, w_2k]` (fine state + fine transition noise) so that pair averages
    `y_k = (x_2k + x_2k+1)/2` are an exact linear-Gaussian observation of `u_k`. Block matrices are built
    densely (`_bcast_concat` handles mismatched batch shapes from sampled STS parameters); the module docstring
    has the full derivation. The second block of the initial augmented state is distributed as the *transition
    noise*, not the initial state prior — this is deliberate and what makes the model exact (the pre-JAX version
    of this code got it wrong).
  - `aggregate(fine_model, num_timesteps, factor)` — composes `aggregate_pairs` log2(factor) times.
  - `TimeSeriesPredictor` — fits an STS model (default: AR(1) with a Normal(0, 0.5) coefficient prior) to a fine
    series via `model.joint_distribution(observed).unnormalized_log_prob` + stateless factored surrogate + optax
    Adam. Subclass or mixin to override `model()`.
  - `AggregatedPredictor` — builds a `JointDistributionCoroutine` that samples the STS parameters once and yields
    both the fine SSM and its aggregated transform, pins both observed series (`experimental_pin`), and fits the
    same way. Note: its posterior samples are a *tuple* in `model.parameters` order, while
    `TimeSeriesPredictor`'s are an OrderedDict keyed by parameter name.
- `tests/test_ssm.py` — the two math tests matter most: a Monte Carlo check that `aggregate` equals the
  pushforward of the fine model under window averaging (mean + full covariance), and an analytic AR(1) log-prob
  comparison against a hand-derived MVN. If you touch the aggregation math, these are the guardrails.
- `examples/Demo.ipynb` — self-contained reproduction of the research result (fine-only vs. fine+coarse AR(1)
  coefficient posterior); saves the README figure to `../rc/posterior_c.svg` when executed.
- `examples/mcmc_demo.py` — same AR(1) setup inferred with NUTS (`tfp.mcmc`, transformed kernel + dual-averaging
  step size adaptation, 4 chains) instead of VI. Prints R-hat/ESS/divergence diagnostics and saves
  `examples/mcmc_trace.svg` and `examples/mcmc_posterior.svg`. It consumes `pinned_distribution()` — the same
  inference target `fit()` uses — so it doubles as an end-to-end check of the model construction.

## Conventions

- Import TFP only as `from tensorflow_probability.substrates import jax as tfp`; linear operators come from
  `tfp.tf2jax.linalg`.
- All sampling/fitting takes explicit `jax.random.PRNGKey` seeds — keep new APIs seed-explicit rather than
  relying on the `_default_seed()` fallback.
- LGSSM time-varying convention: `transition_matrix(t)` maps state `t → t+1`; the aggregated model's callables
  index the fine model at `2t`/`2t+1` accordingly.
