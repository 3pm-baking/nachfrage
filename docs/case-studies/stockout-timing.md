# Case study: stock-out timing and censored demand

A small-batch producer sells at a market until the product runs out. On the
days it runs out, the sales record says exactly how many units sold, and that
number is wrong in one specific direction: it is the number that was made, not
the number that was wanted. This is **censored demand**, and it quietly biases
production planning against making more.

This case study explains the problem, why recording *when* a product sold out
recovers most of the lost information, and how that maps onto `nachfrage`.

## The problem: observed sales are a lower bound

Suppose demand for a product on a market day is drawn from a distribution with
mean 20, and you prepare 12. If you sell out by 9am, the record says "sold: 12".
A model trained on `sold` learns that demand is around 12, prepares 12 next
week, sells out again, and learns 12 again. The feedback loop tightens around
your own production decisions. In the revenue management literature this is the
**spiral-down effect** (Guo et al. 2012): feeding censored sales back into
forecasting systematically underestimates demand.

The fix in a Bayesian model is to treat demand as latent and the observation as
censored at the prepared quantity:

```
demand ~ NegativeBinomial(mu, alpha)
sold   ~ Censored(demand, upper=prepared)
```

A sellout row then contributes P(demand >= prepared) instead of a false exact
count. `nachfrage` does this by default: every row is censored at `prepared`,
so sellout days are automatically handled.

Censoring is a big improvement over regression on raw sales, but it is lossy in
a specific way. A censored row only says "demand was at least this". Two very
different days, one where the product sold out in the first hour and one where
it barely sold out at closing, collapse to the same likelihood contribution.

## Stock-out timing is (almost) all you need

Jain, Rudi and Wang (2015, *Operations Research*) study exactly this setting and
their headline result is blunt: recording the **time of the stock-out** recovers
almost all of the demand information that the censoring bound destroys. Their
title says it directly: "Demand Estimation and Ordering Under Censoring:
Stock-Out Timing Is (Almost) All You Need".

The intuition: if a product sold out at hour 2 of a 6-hour market, that is
evidence about a *rate*, not just a bound. Demand reached `prepared` units
within 2 hours, which is a much stronger statement than demand >= `prepared` at
some unknown point in the day. The sellout time converts the censored mass into
an effective-window problem:

- product sold out at hour `s`: demand accumulated at rate lambda over the
  window `W = s`, with the tail information carried by the censoring bound
- product still in stock at close: `W` = full market duration, row is
  uncensored, exact count

So one extra recorded field, the sellout time, upgrades the model from
"weak censored bounds" to "rate estimates anchored by timing". For count-type
demand (Poisson, NegativeBinomial) the resulting likelihood is tractable, and
the paper shows ordering rules built on it converge quickly.

## Mapping to `nachfrage`

| Paper concept | nachfrage concept |
|---|---|
| Latent demand rate | `mu` under the `exp` link |
| Censored observation | `sold` censored at `prepared` (default) |
| Market day horizon | `ExposureOffset`: `mu_sold = mu_rate * exposure` |
| Stock-out time | effective window: `exposure = sellout_time / reference_hours` |
| Ordering under censoring | `nachfrage.decision.optimal_quantity` on the uncensored posterior predictive |

The pieces exist today. What is missing is the data collection habit and one
resolved interaction, and both are noted honestly:

1. **Record the sellout time.** Minute precision is unnecessary; the hour
   (or "first hour", "mid-day", "at close") is enough. Note it next to the
   product tally on sellout days.
2. **The exposure x censoring interaction is not yet settled.** Applying an
   effective window to a row that is *also* censored at `prepared` mixes two
   signals, and `examples/exposure_demo.py` flags this composition as unstable
   pending follow-up. Until it is resolved, treat sellout times as recorded
   data waiting for the model, not as a modeling instruction.

## Caveats

- The Jain-Rudi-Wang paper is paywalled; the "(almost) all you need" claim here
  is from the abstract and the description in citing work. The direction of the
  result is uncontroversial: timing is strictly more information than a bound.
- The censoring bound is a decision you made, not random noise. Even a perfect
  model inherits the preparation policy. Occasionally preparing above the
  model's quantity on purpose (probe days) gives the model high-bound days to
  learn from and breaks the spiral-down loop.
- An uncensored low-sales day is real information, not a missing value. Do not
  zero-inflate or discard it; the censored likelihood already treats it exactly.

## References

- Jain, S., Rudi, N., Wang, T. (2015). "Demand Estimation and Ordering Under
  Censoring: Stock-Out Timing Is (Almost) All You Need." *Operations Research*
  63(1), 134-150.
- Guo, P., et al. (2012). "Unconstraining Methods in Revenue Management
  Systems." *Journal of Revenue and Pricing Management*.
- PyMC, ["Bayesian regression with truncated or censored data"
  (censored regression example)](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html)
