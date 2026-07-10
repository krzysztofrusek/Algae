# Algae
Aggregated Linear Gaussian State Space Models

This repository contains experimental research code for Linear Gaussian State Space Model estimation from time series at different aggregation levels.
It is built on [TensorFlow Probability](https://www.tensorflow.org/probability) running on the [JAX](https://jax.dev) substrate.
Below one can see what happens to the AR coefficient posterior estimated from 5 samples when additional 5 4-aggregated samples were used in the model.

![Posterior](/rc/posterior_c.svg)

For more information check our [demo](examples/Demo.ipynb) notebook.
For fully Bayesian inference with NUTS (instead of variational inference) and
convergence diagnostics, see [examples/mcmc_demo.py](examples/mcmc_demo.py):

```shell
uv run python examples/mcmc_demo.py
```

## Getting started

The project is managed with [uv](https://docs.astral.sh/uv/):

```shell
uv sync                      # create the environment
uv run pytest                # run the tests
uv run jupyter notebook examples/Demo.ipynb
```

The core API lives in the `algae` package:

- `algae.aggregate(fine_model, num_timesteps, factor)` — the state space model of
  `factor`-window averages of the observations of a fine-grained
  `LinearGaussianStateSpaceModel` (`factor` must be a power of two).
- `algae.TimeSeriesPredictor` — variational inference for a structural time series
  model on a fine-grained series (override `model()` to customize).
- `algae.AggregatedPredictor` — joint variational inference from a fine-grained
  series and an aggregated series sharing the same parameters.

# Acknowledgment

This work was supported by the National Science Centre, Poland under grant nr 2019/03/X/ST7/00386 and by the the PL-Grid Infrastructure.
