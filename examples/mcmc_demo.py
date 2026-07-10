"""MCMC inference for the AR(1) aggregation demo.

Runs NUTS on the same fine / fine+coarse AR(1) setup as ``Demo.ipynb``
(instead of variational inference), prints convergence diagnostics
(R-hat, effective sample size, divergences) and saves trace and posterior
comparison plots next to this script.

Usage::

    uv run python examples/mcmc_demo.py
"""

import pathlib
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tensorflow_probability.substrates import jax as tfp

import algae

FIGURES_DIR = pathlib.Path(__file__).parent
NUM_CHAINS = 4
NUM_RESULTS = 2000
NUM_BURNIN = 1000
TRUE_ALPHA = 0.75


def synthetic_series(seed=2323, n_fine=6, n_coarse=5, alpha=TRUE_ALPHA):
    """The same fine + 4-aggregated AR(1) series as in Demo.ipynb."""
    rng = np.random.RandomState(seed)
    ts = [rng.normal(scale=0.1)]
    for _ in range(n_fine + 4 * n_coarse):
        ts.append(alpha * ts[-1] + rng.normal(scale=0.1))
    coarse = np.mean(np.reshape(ts[:-(n_fine + 1)], (n_coarse, 4)), axis=1)
    fine = np.array(ts[-(n_fine + 1):])
    return fine.astype(np.float32), coarse.astype(np.float32)


@partial(jax.jit, static_argnums=0)
def run_nuts(pinned, initial_state, bijectors, seed):
    """Sample the pinned joint with NUTS in unconstrained space."""

    def target_log_prob_fn(*args):
        return pinned.unnormalized_log_prob(*args)

    kernel = tfp.mcmc.TransformedTransitionKernel(
        tfp.mcmc.NoUTurnSampler(target_log_prob_fn, step_size=0.1),
        bijector=bijectors)
    kernel = tfp.mcmc.DualAveragingStepSizeAdaptation(
        kernel,
        num_adaptation_steps=int(0.8 * NUM_BURNIN),
        target_accept_prob=0.8)

    def trace_fn(_, pkr):
        nuts = pkr.inner_results.inner_results
        return {
            "target_log_prob": nuts.target_log_prob,
            "has_divergence": nuts.has_divergence,
        }

    return tfp.mcmc.sample_chain(
        num_results=NUM_RESULTS,
        num_burnin_steps=NUM_BURNIN,
        current_state=initial_state,
        kernel=kernel,
        trace_fn=trace_fn,
        seed=seed)


def sample_posterior(predictor, seed):
    """Returns (samples per parameter [draws, chains, ...], trace dict)."""
    pinned = predictor.pinned_distribution()
    params = predictor.model().parameters
    init_seed, mcmc_seed = jax.random.split(seed)
    initial_state = [
        p.prior.sample(NUM_CHAINS, seed=s)
        for p, s in zip(params, jax.random.split(init_seed, len(params)))
    ]
    bijectors = [p.bijector for p in params]
    states, trace = run_nuts(pinned, initial_state, bijectors, mcmc_seed)
    return list(states), trace


def diagnostics_report(label, param_names, states, trace):
    print(f"\n=== {label} ===")
    divergences = int(np.sum(np.asarray(trace["has_divergence"])))
    print(f"divergent transitions: {divergences} "
          f"/ {NUM_RESULTS * NUM_CHAINS}")
    print(f"{'parameter':<32} {'R-hat':>8} {'ESS':>10} {'mean':>8} {'sd':>8}")
    for name, s in zip(param_names, states):
        rhat = np.max(np.asarray(
            tfp.mcmc.potential_scale_reduction(s, independent_chain_ndims=1)))
        ess = np.sum(np.asarray(
            tfp.mcmc.effective_sample_size(s, cross_chain_dims=1)))
        flat = np.asarray(s).reshape(-1)
        print(f"{name:<32} {rhat:8.3f} {ess:10.0f} "
              f"{flat.mean():8.3f} {flat.std():8.3f}")


def trace_plot(axes_row, label, alpha_samples):
    ax_trace, ax_hist = axes_row
    for chain in range(NUM_CHAINS):
        ax_trace.plot(alpha_samples[:, chain], lw=0.5, alpha=0.7)
        sns.kdeplot(alpha_samples[:, chain], ax=ax_hist, lw=1)
    ax_trace.set_title(f"{label}: trace of $\\alpha$")
    ax_trace.set_xlabel("draw")
    ax_hist.set_title(f"{label}: per-chain posterior of $\\alpha$")
    ax_hist.set_xlabel(r"$\alpha$")


def main():
    sns.set_theme(style="whitegrid")
    fine_ts, coarse_ts = synthetic_series()

    fine_predictor = algae.TimeSeriesPredictor(ts=fine_ts)
    agg_predictor = algae.AggregatedPredictor(ts=fine_ts, ts2=coarse_ts,
                                              factor=4)

    params = fine_predictor.model().parameters
    param_names = [p.name for p in params]
    alpha_idx = param_names.index("autoregressive_coefficients")

    key_fine, key_agg = jax.random.split(jax.random.PRNGKey(42))
    print("Sampling fine-only model...")
    fine_states, fine_trace = sample_posterior(fine_predictor, key_fine)
    print("Sampling fine + coarse model...")
    agg_states, agg_trace = sample_posterior(agg_predictor, key_agg)

    diagnostics_report("fine", param_names, fine_states, fine_trace)
    diagnostics_report("fine + coarse", param_names, agg_states, agg_trace)

    alpha_fine = np.asarray(fine_states[alpha_idx])[..., 0]
    alpha_agg = np.asarray(agg_states[alpha_idx])[..., 0]

    # Trace plots.
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    trace_plot(axes[0], "fine", alpha_fine)
    trace_plot(axes[1], "fine + coarse", alpha_agg)
    fig.savefig(FIGURES_DIR / "mcmc_trace.svg")

    # Posterior comparison, mirroring the Demo.ipynb figure.
    plt.figure()
    x = np.linspace(-0.5, 1, 200)[..., np.newaxis]
    sns.kdeplot(alpha_fine.flatten(), label="fine", cut=0)
    sns.kdeplot(alpha_agg.flatten(), label="fine + coarse", cut=0)
    plt.plot(x, params[alpha_idx].prior.prob(x), ":", label="prior")
    plt.vlines(TRUE_ALPHA, *plt.ylim(), color="red", label="true coefficient")
    plt.xlabel(r"$\alpha$")
    plt.legend(loc=(0.05, 0.6))
    plt.title(r"NUTS posterior for AR(1):  "
              r"$d_t=\alpha d_{t-1}+\mathcal{N}(0,\sigma)$")
    plt.savefig(FIGURES_DIR / "mcmc_posterior.svg")
    print(f"\nSaved figures to {FIGURES_DIR}/mcmc_trace.svg and "
          f"{FIGURES_DIR}/mcmc_posterior.svg")


if __name__ == "__main__":
    main()
