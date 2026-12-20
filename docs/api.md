---
title: API Reference
description: Complete API reference for nachfrage, the demand modeling, posterior, decision, summary, analysis, terms, and plot modules.
---

# API Reference

The top-level imports cover the main loop: build a model, fit it, read the
posterior, choose quantities.

```python
from nachfrage import DemandModel, compute_ppd, optimal_quantity
```

## `nachfrage.models`

::: nachfrage.models
    options:
      members:
        - DemandModel

## `nachfrage.terms`

Model terms added to the linear predictor. `default_terms` returns the
standard set; custom terms subclass `ModelTerm`.

::: nachfrage.terms
    options:
      members:
        - unique_labels
        - default_terms
        - GroupContribution
        - ExposureOffset

## `nachfrage.decision`

The newsvendor layer: quantities, profit profiles, and waste sensitivity,
read straight from a fitted posterior.

::: nachfrage.decision
    options:
      members:
        - NewsvendorResult
        - ProfitProfile
        - optimal_quantity
        - profit_profile
        - waste_sensitivity

## `nachfrage.posterior`

::: nachfrage.posterior
    options:
      members:
        - compute_ppd

## `nachfrage.summary`

::: nachfrage.summary
    options:
      members:
        - summarize_demand

## `nachfrage.analysis`

::: nachfrage.analysis
    options:
      members:
        - format_scenarios
        - format_results_table

## `nachfrage.plot`

Optional (`pip install nachfrage[plot]`).

::: nachfrage.plot
    options:
      members:
        - plot_sellout_curves
        - plot_calibration
        - plot_profit_curves
        - plot_optimal_grid
        - plot_waste_sensitivity
