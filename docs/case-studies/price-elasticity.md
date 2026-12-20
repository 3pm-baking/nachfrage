# Case study: price elasticity from itemized rows

The export bridge joins an itemized point-of-sale export to a hand-kept
production record and fits censored demand per product
([the farm stand export bridge](farm-stand-export.md)). Itemized rows
usually carry one more quantity: line revenue, and line revenue divided
by quantity is the per-unit price the customer actually paid. When that
price moves over time the demand model can read how demand responds to
it: the one-column change that turns the demand model into a pricing
model (runnable: `examples/price_elasticity.py`).

## The data requirement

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
   and a few marked-up weeks identify an elasticity. If the price never
   moves, the design column is flat, carries no information, and the
   coefficient is not estimable: the posterior stays where the prior put
   it. A stand that wants a price read has to vary the price on purpose;
   deliberate probe pricing is the same idea as the production probes in
   [designing your own censored observations](demand-experiments.md).

## One column: log_price

Add `log_price = log(price)` to the frame. The default term list already
contains a `Dot` term on it, so no model change is needed: `mu` becomes
`exp(intercept + product_offset + beta * log_price)`, and `beta` is an
**elasticity**: the percent change in mean demand per percent change in
price, because both variables enter on the log scale (the log-log
reading of a regression coefficient: University of Virginia StatLab,
https://data.library.virginia.edu/interpreting-log-transformations-in-a-linear-model/).
A coefficient of -1.2 means a 10% price change moves mean demand by
about 11%, in either direction; the default prior on `beta` is
Normal(-0.7, 0.5), deliberately wide.

## The censoring caveat, stated plainly

On a sellout day, a high price can look like it sold fine: `sold` reads
the same as `prepared` whether demand was exactly the batch or double it,
and the cap hides the falloff a price increase would have caused. The
censored likelihood handles the bound honestly: a sellout row contributes
P(demand >= prepared) instead of a false exact count (PyMC censored
regression example:
https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html),
so capped rows cannot drag the elasticity toward zero by pretending the
cap was demand. But the price effect is still identified mostly from
**uncensored days**, where sold is a real count that responded to the
price. A product that sells out every week contributes level information
but little price information; censoring is not always fatal for an
estimator when stockouts are frequent relative to demand variability
(Besbes and Muharremoglu,
https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html), and
recording *when* the product sold out sharpens the price coefficient too
([stock-out timing and censored demand](stockout-timing.md)).

## What the elasticity is for

For a small producer the elasticity turns pricing from anecdote into a
model read. `predict_demand_at_price(price)` draws uncensored demand per
product at any candidate price, and `optimal_quantity` / `profit_profile`
read the newsvendor decision at that price. Comparing two price plans is
then one demand model read at two prices: a statement with posterior
spread, not a story about one good weekend.

## Worked result

`examples/price_elasticity.py` simulates 104 market weeks for three
products with a known elasticity of -1.2 and a price schedule of promo
weeks (30% off) and festival weeks (30% up), staggered across products
(seed 11). Censored share: rye loaf 1%, berry jam 9%, hand pie 17%.

- Fitted `beta_log_price`: mean -1.08, 94% interval [-1.32, -0.84],
  covering the true -1.2. Read as a percent change: the fit says a 10%
  price increase cuts mean demand by about 10%; the truth says 11%.
- Counterfactual demand, the same fit read at $6.00 versus $4.20: fitted
  demand rises 42% to 47% per product at the promo price; the true
  elasticity says 53%. The direction and rough size come through; the
  exact number needs more price history than two years of promos.
- The pricing read for the rye loaf (unit cost $2.00): at the usual
  $6.00 the model says bake 18 for about $49 expected weekly profit; at
  the $4.20 promo price it says bake 22 for about $35. With an
  elasticity near -1 the promo verdict sits inside the noise of the
  estimate: the honest read is the interval, not the point.

## Caveats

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
  is extrapolation; the counterfactuals in the example stay inside it.

## References

- Ford, C. (2018), "Interpreting Log Transformations in a Linear Model,"
  UVA Library StatLab: https://data.library.virginia.edu/interpreting-log-transformations-in-a-linear-model/
- PyMC, "Bayesian regression with truncated or censored data":
  https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html
- Besbes, O., Muharremoglu, A. (2013), "On Implications of Demand
  Censoring," Management Science 59(6): https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html
- Jain, S., Rudi, N., Wang, T. (2015), "Demand Estimation and Ordering
  Under Censoring: Stock-Out Timing Is (Almost) All You Need," Operations Research 63(1): https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html
