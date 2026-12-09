# The Resolution–Discrimination Frontier: Sharp Bounds on the AUC of a Probability Forecast in Terms of Its Resolution

Code for the paper by Bruno Hebling Vieira, University of Zurich.

Resolution, the variance $\mathrm{Var}(\mathbb E[Y\mid P])$ of the event frequency given a forecast $P$ of a binary event $Y$, and discrimination, summarised by the AUC, are two of the most widely reported attributes of probability forecasts. The paper gives sharp bounds on the AUC in terms of the base rate $\mu=\mathbb E[Y]$ and the resolution $v$, for every $\mu$ and $v$, and identifies the forecast distributions that attain them. In the balanced case $\mu=\tfrac12$, every forecast with a nondecreasing calibration function satisfies

```math
\frac12+\frac{4v}{1+4v}\;\le\;\mathrm{AUC}\;\le\;\min\left\{\frac12+\frac{2}{\sqrt3}\sqrt v,\;\frac58+3v-6v^2\right\},
```

and the upper bound holds for every forecast.

## Contents

| Path | Contents |
|---|---|
| `files/general_mu.py` | Closed-form bounds for any base rate; draws `general_mu_envelope.pdf` |
| `files/envelope.py` | Monte Carlo over random calibrated forecast distributions; draws `auc_variance_envelope.pdf` |
| `files/random_laws.py` | How one of those random distributions is generated, step by step; draws `random_laws.pdf` |
| `files/extremal_densities.py` | The distributions that attain the bounds at $\mu=\tfrac12$; draws `extremal_densities.pdf` |
| `files/knot_optimisation.py` | Numerical recovery of those distributions; draws `knot_optimisation.pdf` |
| `files/seattle_validation.py` | NOAA Seattle rain forecasts; reads `seattle-weather.csv`, writes `seattle_results.csv` and `seattle_validation.pdf` |
| `bounding_resolution.py` | Early exploratory script |

`files/seattle-weather.csv` holds NOAA daily observations for Seattle, 2012–2015, as distributed in the `vega-datasets` repository.

## Reproducing the figures

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.14. The scripts use paths relative to `files/`, so run them from there. They write the figures into `files/manuscript/`, so create that folder first. The Seattle script also needs pandas and scikit-learn, which `pyproject.toml` does not declare.

```sh
cd files
mkdir -p manuscript
uv run python general_mu.py
uv run python envelope.py
uv run python random_laws.py
uv run python extremal_densities.py
uv run python knot_optimisation.py   # the first run optimises (about 3 minutes) and saves knot_optimisation_runs.npz
uv run --with pandas --with scikit-learn python seattle_validation.py
```

## License

Released under the MIT License (see `LICENSE`).
