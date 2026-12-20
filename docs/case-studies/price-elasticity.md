# Case study: price elasticity from itemized rows

A stand charges $6.00 most weeks, $4.20 on promo weeks, $7.80 on festival
weeks. The question "did the promos pay?" is a demand-model question, and
the itemized sales export already carries the data to answer it: one more
quantity, line revenue, and line revenue divided by quantity is the
per-unit price the customer actually paid. This page walks the one-column
change that turns the censored demand model from
[the farm stand export bridge](farm-stand-export.md) into a pricing model.

## The data cut

Two things have to be true of the record:

1. **Itemized rows with quantity and line revenue.** Day-grain dollar
   totals cannot work: without quantity per row there is no per-unit
   price, and the model frame needs unit counts per product anyway. Note
   that line revenue divided by quantity mixes sizes: a case sold next
   to singles is a different product at this column's resolution.
2. **Price variation over time.** The coefficient is estimated from
   weeks where the price differed. For a small producer the natural
   variation sources are promotions and seasonal or festival pricing
   (practitioner framing, no primary source on file): a few discounted
   and a few marked-up weeks identify an elasticity.

   If the price never moves, the design column is flat, carries no
   information, and the coefficient is not estimable: the posterior
   stays where the prior put it. A stand that wants a price read has to
   vary the price on purpose; deliberate probe pricing is the same idea
   as the production probes in [designing your own censored
   observations](demand-experiments.md).

![Line chart of the price charged each of 104 market weeks for three
products: each holds its base price except staggered promo weeks at 30%
off and festival weeks at 30% up.](images/price-elasticity/price-schedule.png)

The schedule above is the design: 104 market weeks, a promo every 4th
week, a festival every 12th, staggered so the products vary on different
weeks. Every counterfactual later on stays inside this observed price
range; reading demand at a price the stand never charged is
extrapolation.

## One column: log_price

Add `log_price = log(price)` to the frame. The default term list already
contains a `Dot` term on it, so no model change is needed:

```python
frame["log_price"] = np.log(frame["price"])
model = DemandModel(terms=default_terms())  # Dot term on log_price is already there
model.build(frame)
```

Because the terms are summed under a single `exp` link, `mu` becomes
`exp(intercept + product_offset + beta * log_price)` and `beta` is an
**elasticity**: the percent change in mean demand per percent change in
price, because both variables enter on the log scale (the log-log
reading of a regression coefficient: University of Virginia StatLab,
https://data.library.virginia.edu/interpreting-log-transformations-in-a-linear-model/).
A coefficient of -1.2 means a 10% price change moves mean demand by
about 11%, in either direction; the default prior on `beta` is
Normal(-0.7, 0.5), deliberately wide.

## What the numbers say

The worked example simulates 104 market weeks for three products with a
known elasticity of -1.2 under the schedule above (seed 11), then fits
on the censored sold counts:

```python
model.fit(draws=500, tune=500, chains=2, random_seed=1)
beta = model.idata.posterior["beta_log_price"].values.reshape(-1)
```

- Fitted `beta_log_price`: mean -1.12, 94% interval [-1.52, -0.83],
  covering the true -1.2. Read as a percent change: the fit says a 10%
  price increase cuts mean demand by about 10%; the truth says 11%.
- Censored share: rye loaf 1%, berry jam 9%, hand pie 17%. The price
  signal lives mostly on the uncensored weeks, which is the next
  section's subject.

![Scatter plot of weekly sold units versus price for three products with
a fitted elasticity curve and 94% band per product: sold counts fall as
price rises, with open markers on sellout-capped weeks.](images/price-elasticity/demand-vs-price.png)

The curve is the fitted model read at each product's usual price,
rescaled by the fitted elasticity across the observed price range.
Counterfactual demand at a candidate price is one call, the same fit
read at two prices:

```python
at_base = model.predict_demand_at_price(6.0, random_seed=5)
at_promo = model.predict_demand_at_price(6.0 * 0.70, random_seed=5)
```

At the $4.20 promo price the fit raises mean demand 42% to 53% per
product; the true elasticity says 53%. The direction and rough size come
through; the exact number needs more price history than two years of
promos.

The same predictive draws feed the order decision: `optimal_quantity`
(and `profit_profile`) read the newsvendor quantity and expected profit
at a price. For the rye loaf, unit cost $2.00, 104 weeks of history:

```python
r = optimal_quantity(
    at_promo.values[:, 0], price=4.20, unit_cost=2.00, n_observations=104
)
# r.best_q == 22, r.profit == 35, r.sellout_prob == 0.51
```

At the usual $6.00 the model says bake 18 for about $48 expected weekly
profit (34% sellout probability); at the $4.20 promo price it says bake
22 for about $35 (51%). Both rows are one demand model read at two
prices: a statement with posterior spread, not a story about one good
weekend.

## The censoring caveat, stated plainly

On a sellout day, a high price can look like it sold fine: `sold` reads
the same as `prepared` whether demand was exactly the batch or double it,
and the cap hides the falloff a price increase would have caused.

The censored likelihood handles the bound honestly: a sellout row
contributes
P(demand >= prepared) instead of a false exact count (PyMC censored
regression example:
https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html),
so capped rows cannot drag the elasticity toward zero by pretending the
cap was demand.

But the price effect is still identified mostly from **uncensored
days**, where sold is a real count that responded to the price. A
product that sells out every week contributes level information but
little price information; censoring is not always fatal for an
estimator when stockouts are frequent relative to demand variability
(Besbes and Muharremoglu,
https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html).

Recording *when* the product sold out sharpens the price coefficient
too ([stock-out timing and censored demand](stockout-timing.md)).

## What to do

With an elasticity near -1, a price cut raises demand about
proportionally, so revenue moves little and the promo verdict sits
inside the noise of the estimate: the honest read is the interval, not
the point. Two cautions before acting on any fitted number:

- The price variation here is thin and observational, not randomized:
  two price levels seen a handful of times identify an elasticity
  roughly, and prices that move in response to demand (discounting slow
  weeks, marking up busy ones) confound price with demand and can bias
  the coefficient either way. That is a standard concern in demand
  estimation; no primary source is on file here. Deliberate price
  experiments that decouple the price from the week's expectation are
  the clean version.
- The constant-elasticity reading is local to the observed price range.
  Reading demand at a price outside the range the stand actually charged
  is extrapolation; the counterfactuals above stay inside it.

## Provenance

Every number and both figures on this page come from one runnable
example, a side note to the story above:
[`examples/price_elasticity.py`](https://github.com/3pm-baking/nachfrage/blob/main/examples/price_elasticity.py)
(text report by default; `--figures` writes the PNGs).

## References

- Ford, C. (2018), "Interpreting Log Transformations in a Linear Model,"
  UVA Library StatLab: https://data.library.virginia.edu/interpreting-log-transformations-in-a-linear-model/
- PyMC, "Bayesian regression with truncated or censored data":
  https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html
- Besbes, O., Muharremoglu, A. (2013), "On Implications of Demand
  Censoring," Management Science 59(6): https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html
- Jain, S., Rudi, N., Wang, T. (2015), "Demand Estimation and Ordering
  Under Censoring: Stock-Out Timing Is (Almost) All You Need," Operations Research 63(1): https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html
