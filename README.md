# nachfrage

[![CI](https://github.com/3pm-baking/nachfrage/actions/workflows/ci.yml/badge.svg)](https://github.com/3pm-baking/nachfrage/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%20|%203.13-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Bayesian demand modeling and newsvendor inventory optimization for small-batch producers.

`nachfrage` (German for "demand") pairs with [`wright`](https://github.com/3pm-baking/wright) (supply/costing) to cover both sides of the production planning equation.

## Install

```bash
pip install nachfrage
# or with plotting:
pip install nachfrage[plot]
```

## Quick example

```python
import numpy as np
import pandas as pd
from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms

# --- Fake demand data: 3 products, 10 market days each ---
rng = np.random.default_rng(42)
n_products = 3
n_per = 10
true_mu = np.array([12.0, 8.0, 5.0])
alpha = 5.0
product_names = ["Cheese Cake (slice)", "Apple Strudel (piece)", "Bienenstich (slice)"]

demand = rng.negative_binomial(alpha, alpha / (alpha + true_mu),
                               size=(n_per, n_products))
prepared = np.ceil(demand * 1.2).astype(int)
sold = demand.T.ravel()
prepared = prepared.T.ravel()
censored = (sold >= prepared).astype(bool)
sold[censored] = prepared[censored]

df = pd.DataFrame({
    "sold": sold,
    "prepared": prepared,
    "product": np.repeat(product_names, n_per),
})
print(df.head())
#    sold  prepared                product
# 0  12.0      15.0  Cheese Cake (slice)
# 1   9.0      12.0  Cheese Cake (slice)
# 2  13.0      16.0  Cheese Cake (slice)
# 3   9.0      16.0  Cheese Cake (slice)
# 4   7.0      12.0  Cheese Cake (slice)

# --- Build and fit the model ---
model = DemandModel(terms=default_terms(with_price=False))
model.build(df)
model.fit(draws=1000, tune=1000, chains=4, random_seed=42)

# --- Posterior predictive, one column per product ---
ppd = model.sample_product_predictive()
# ppd is an xr.DataArray with dims (sample, product)
print(f"Shape: {ppd.sizes}")
print(ppd.coords["product"].values)

# --- Newsvendor optimization ---
pid = 0  # Cheese Cake
r = optimal_quantity(
    ppd.values[:, pid], price=5.0, unit_cost=2.0, batch_size=1,
)
print(f"Optimal prep: {r.best_q}, expected profit: ${r.profit:.2f}")

# --- Save and reload (terms travel with the file) ---
model.to_netcdf("posterior.nc")
loaded = DemandModel.from_netcdf("posterior.nc")
ppd_reloaded = loaded.sample_product_predictive()

# --- Plotting (delegate to arviz_plots) ---
import arviz_plots as azp
import matplotlib.pyplot as plt
import xarray as xr

dt = xr.DataTree()
dt["demand"] = xr.DataTree(ppd.to_dataset(name="demand"))
azp.plot_forest(dt, group="demand", var_names=["demand"], sample_dims=["sample"])
plt.savefig("forest.png", dpi=150, bbox_inches="tight")
```

## Model

The default model is a **hierarchical NegativeBinomial** with right-censoring.
The linear predictor is a sum of `pymc_marketing.terms` pieces, wrapped in a
single `exp` link:

```
demand ~ Censored(NegativeBinomial(mu=mu, alpha), upper=prepared)
mu     = exp(intercept + product_offset + beta_log_price @ log_price)
```

- **Censoring**: when a product sells out (`sold >= prepared`), we only know demand ≥ prepared
- **Hierarchy**: product-level random effects via non-centered parameterization
- **Overdispersion**: NegativeBinomial handles variance > mean

### Custom priors

Terms are ordinary `pymc_marketing.terms` objects, so any of them can be
swapped or extended. `nachfrage.terms.GroupContribution` adds the one piece
upstream does not ship: a non-centered gather of per-group offsets.

```python
import numpy as np
from pymc_extras.prior import Prior
from pymc_marketing.terms import Dot, Intercept
from nachfrage.terms import GroupContribution

terms = [
    Intercept(prior=Prior("Normal", mu=np.log(15), sigma=0.3)),
    GroupContribution(
        data_source="product",
        prior=Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=0.3),
                    dims="product"),
    ),
    Dot(
        var_name="log_price",
        name="beta_log_price",
        prior=Prior("Normal", mu=-0.7, sigma=0.5, dims="feature"),
    ),
]
model = DemandModel(terms=terms)
```

## API

| Module | Key exports | Purpose |
|--------|------------|---------|
| `nachfrage.models` | `DemandModel` | Build, fit, predict, save/load |
| `nachfrage.terms` | `GroupContribution`, `default_terms` | Term composition on top of `pymc_marketing.terms` |
| `nachfrage.decision` | `optimal_quantity`, `profit_profile`, `waste_sensitivity` | Newsvendor optimization |
| `nachfrage.posterior` | `compute_ppd` | Standalone PPD computation |
| `nachfrage.analysis` | `format_scenarios`, `format_results_table` | Text tables |
| `nachfrage.plot` | `plot_sellout_curves`, `plot_calibration`, `plot_profit_curves`, ... | Application-specific matplotlib figures |

### DemandModel lifecycle

```python
model = DemandModel(terms=default_terms())
model.build(df)  # df has columns: sold, prepared, product
model.fit(draws=1000, tune=1000, chains=4)
ppd = model.sample_product_predictive()   # dims (sample, product)
obs = model.sample_posterior_predictive() # dims (sample, obs), censoring kept
model.to_netcdf("posterior.nc")           # saves posterior + design + terms

# terms are serialized into the file, so a reload needs no arguments
loaded = DemandModel.from_netcdf("posterior.nc")
loaded = DemandModel.from_idata(idata)     # if saved through to_netcdf
```

`terms=` is optional on load. When omitted, the term list is rebuilt from the
JSON serialized into the trace by `to_netcdf`, so a round-tripped model always
constructs the same graph. Pass it explicitly only when loading a trace that
wasn't written by `to_netcdf` (e.g. a raw `pm.sample` result) — the term
classes must be registered, which importing `nachfrage.terms` does.

## Case studies

- [Stock-out timing and censored demand](docs/case-studies/stockout-timing.md):
  why sellout days bias production planning, and why recording *when* you sold
  out recovers most of the lost information (Jain, Rudi & Wang, 2015).
- [How much to bake, shop by shop](docs/case-studies/bake-by-shop.md):
  sellout-time extrapolation with per-venue pooling for food producers with
  multiple locations.
- [The forecast that ratchets down](docs/case-studies/spiral-down.md):
  the spiral-down effect: why re-forecasting from sold-out periods walks your
  best sellers' forecasts to zero, and the cheapest fixes.
- [Partial pooling in a spreadsheet](docs/case-studies/diy-shrinkage.md):
  empirical Bayes shrinkage with copyable formulas, no code required, for
  owners of a few thin-data locations.
- [Designing your own censored observations](docs/case-studies/demand-experiments.md):
  limited drops, waitlists, and probe days as deliberate demand experiments
  for makers and preorder sellers.
- [Where does the demand go?](docs/case-studies/substitution.md):
  recapture vs spill when a product runs out, and what that does to your
  other products' numbers.
- [Capacity-censored demand for events](docs/case-studies/event-tickets.md):
  arrival-curve modeling for venues and market-day vendors whose best days
  sell out early.
- [Divide by availability, not calendar days](docs/case-studies/shelf-availability.md):
  the in-stock-days correction, record inaccuracy, and the availability flag
  habit for small retailers.
- [From a sales export to bake quantities](docs/case-studies/farm-stand-export.md):
  the export bridge: point the library at the CSV your point of sale already
  produces, and turn a what-sold export into censored observations and
  quantities, with runnable code.
- [Pooling demand across locations](docs/case-studies/multi-site-pooling.md):
  partial pooling with `GroupContribution`: a 6-week site borrows product
  structure and a level from a 36-week site, and you see the price of the
  shrinkage.
- [What sellout times add](docs/case-studies/sellout-time-gain.md):
  the information gain from recording when you sold out, quantified on the
  same data against the censored-only baseline.
- [Why per-product rows beat daily totals](docs/case-studies/why-itemize.md):
  the same demand read at two grains: day totals support batch size, itemized
  rows unlock per-product quantities, pooling, and censoring detection.
- [Price elasticity from your own sales history](docs/case-studies/price-elasticity.md):
  one `log_price` column turns the model into a log-log elasticity fit that
  feeds counterfactual quantities and profit profiles.

## License

MIT
