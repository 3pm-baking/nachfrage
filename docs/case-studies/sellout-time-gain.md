# Case study: what recording the sellout time is worth

## The situation

You prepare a batch of 18 of one product every market day, and 67 of the
last 80 days the batch sold out. On those days the tally sheet says
"sold 18", which is not demand: it is a floor.

The censored-demand default treats it as a bound, and the fit it
produces is honest but starved.

The question here is not conceptual but financial: one more recorded
field, the time of day the product sold out. How much does it buy, priced
against the truth, on a fixed set of days where both estimation regimes
can be scored?

## The data cut

Eighty simulated market days, one product, one fixed seed: true demand
mean 30 per day over a full window with Gamma overdispersion, batch 18
prepared each day.

The sold-out days sold out on average 59% of the way through the
window, so the passage times carry real variation to learn from. Two
regimes fit the same sold counts:

- **Censored-only**: sold counts only. A sellout day contributes just
  P(demand >= 18); the 13 uncensored days carry exact counts. This is
  the information content of the censored-demand default.
- **Sellout-time**: the same counts, plus the fraction of the window at
  which the product sold out.

The second regime's likelihood is the whole trick. Under Poisson arrivals
at rate lambda, a batch of N that sells out at time t makes t an
observation of the N-th arrival: an Erlang likelihood on that day's rate,
right-censored at the full window when the batch never sells out.

The censored regime reduces a sellout day to one inequality:

```python
# Censored-only: a sellout day contributes only P(demand >= prepared)
nb = pm.NegativeBinomial.dist(mu=mu, alpha=alpha)
exact = pm.logp(nb, sold)
surv = pm.math.log(-pm.math.expm1(pm.logcdf(nb, PREPARED - 1)))
pm.Potential("obs", pt.where(sold_out, surv, exact).sum())
```

The sellout-time regime keeps the same counts and adds one passage time
per sellout day, on a latent per-day rate:

```python
# Sellout-time: same counts, plus the sellout time as an Erlang observation
lam = pm.Gamma("lam", alpha=alpha, beta=alpha / mu, shape=N_DAYS)
exact = pm.logp(pm.Poisson.dist(mu=lam), sold)
passage = pm.logp(pm.Gamma.dist(alpha=PREPARED, beta=lam), t)
pm.Potential("obs", pt.where(sold_out, passage, exact).sum())
```

Both regimes are stated as explicit lightweight likelihoods with no
library semantics. The Erlang first-passage framing (sellout time of a
batch of N under Poisson rate lambda is the N-th arrival time, censored
if never reached) is assembled from Jain, Rudi and Wang (2015) and
Bensoussan and Guo (2015) and attributed to no single source.

## What the numbers say

Each posterior becomes a batch size by averaging the negative-binomial
quantile at the 70% critical ratio ($5 price, $1.50 unit cost, no
salvage):

```python
# Each posterior becomes a newsvendor quantity
p = alpha_draws / (alpha_draws + mu_draws)
quantity = np.mean(stats.nbinom.ppf(CRITICAL_RATIO, alpha_draws, p))
```

![Posterior density of the demand mean: the naive Normal fit sits far from the truth at 16.9, the censored-only posterior is wide, centered near 38 with a long right tail, while the sellout-time posterior is tight at the true mean 30](images/sellout-time-gain/posterior-demand.png)

With 84% of days reduced to a single bound, censored-only is not just
biased, it is nearly uninformative here: the posterior settles on mean
38.4, standard deviation 8.7, far from the true 30 and wildly uncertain
about it.

The miss direction is scenario-dependent, but the imprecision is
structural. Level and dispersion trade off along a ridge, and bounds
cannot pin a level.

The sellout-time posterior lands on the truth, tight: mean 29.6,
standard deviation 1.7, quantity 35.2 against an oracle quantity of
36.0.

| Regime | mu, mean (sd) | quantity | profit per day | loss vs oracle |
|---|---|---|---|---|
| Censored-only | 38.4 (8.7) | 46.5 | 74.84 | 5.67 |
| Sellout-time | 29.6 (1.7) | 35.2 | 80.43 | 0.08 |
| Oracle (true parameters) | 30.0 | 36.0 | 80.51 | 0.00 |

![Expected profit per day under the true demand distribution: a four-bar ladder, naive at $59.94 (loss $20.58), censored-only at $74.84 (loss $5.67), sellout-time at $80.43 (loss $0.08), and oracle at $80.51](images/sellout-time-gain/expected-profit.png)

The reference floor is the naive route, a plain fit to the sold counts
where a sellout day reads as exact demand: it estimates a mean of 16.89
against the true 30, orders 18.48 per day, and loses $20.58. On these
days the timing observations eliminate 98.6% of the expected-profit
loss; the rung-by-rung numbers are in the table and figure above.

Calibration: Jain, Rudi and Wang (2015) report timing observations
eliminate 76.1% of the expected-profit loss versus stockout-event-only
learning ([Operations Research 2015](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)).
The example does not reproduce their study; 98.6% is one seed of a hard
scenario, and the robust claim is the direction and rough size of the
effect.

## Why timing carries that much

- Jain, Rudi and Wang (2015): for Poisson and normal demand with unknown
  mean, all the demand information in the timing of sales is captured by
  the single number, the stockout time; timing helps most under high
  demand uncertainty and low margins (URL above).
- Bensoussan and Guo (2015): with lost sales unobservable and stockout
  times observable, the arrival rate is learnable from stockout times
  alone; a batch of size N selling out is literally an observation of
  the rate ([Bensoussan and Guo 2015](https://pubsonline.informs.org/doi/abs/10.1287/opre.2015.1376)).
- Anupindi, Dada and Gupta (1998): with stockout times and cumulative
  sales observed, the maximum-likelihood estimators are especially
  simple; with times missing, expectation-maximization treats them as
  missing data; naive sales rates are biased even for rarely-stocked-out
  items ([Marketing Science 1998](https://doi.org/10.1287/mksc.17.4.406)).

## What to do

Record sellout times as data today: hour precision is enough, noted next
to the product tally on sellout days ([recording the sellout
time](stockout-timing.md#stock-out-timing-is-almost-all-you-need)).

Do not treat a sellout-time fit inside the library as settled. The
library censors every row at the likelihood's `prepared` upper bound
(`src/nachfrage/models.py`) and has no timestamp fields, so the
sellout-time regime exists only in the example script.

The intended in-library channel, applying an effective exposure window
to a row already censored at `prepared`, stacks growing mass at the
discrete boundary; that composition is documented as unstable pending
follow-up in `examples/exposure_demo.py` lines 148 to 154 (demonstrably
unstable on sellout-heavy synthetic data).

Until that is resolved, the example here is the safe form: an
independent likelihood showing what the field is worth, and data
collection that starts today.

## Caveats

- All quantities are synthetic, one fixed seed, one scenario; the 98.6%
  and the censored-only miss direction should not be quoted beyond this
  example, and the profit arithmetic is illustrative (ranking robust to
  price level, dollar magnitudes are not).
- The constant-rate assumption within a window is the same
  simplification the cited papers make; real intraday demand has peaks.
  The sellout-time regime also uses exact counts on non-sellout days; a
  times-only regime learns less.

## References

- Jain, S., Rudi, N., Wang, T. (2015). ["Demand Estimation and Ordering Under
  Censoring: Stock-Out Timing Is (Almost) All You Need," Operations Research
  63(1), 134-150](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)
- Bensoussan, A., Guo, P. (2015). ["Managing Nonperishable Inventories with
  Learning About Demand Arrival Rate Through Stockout Times," Operations
  Research 63(3), 602-609](https://doi.org/10.1287/opre.2015.1376)
- Anupindi, R., Dada, M., Gupta, S. (1998). ["Estimation of Consumer Demand
  with Stock-Out Based Substitution." Marketing Science 17(4), 406-423](https://doi.org/10.1287/mksc.17.4.406) ;
  corrects an earlier attribution
  to a nonexistent "Anupindi-Bassok-Zeevi" paper, verified against the
  publication list:
  [Anupindi's publication list](https://web-static.stern.nyu.edu/om/faculty/anupindi/research.html)

## Provenance

Everything on this page, both figures included, comes from
[`examples/sellout_time_gain.py`](https://github.com/3pm-baking/nachfrage/blob/main/examples/sellout_time_gain.py),
run in seconds on a fixed seed. The script is a side note for
reproducibility, not required reading; the page stands alone.

Commands: text report `uv run examples/sellout_time_gain.py`; figures
`uv run --group plot examples/sellout_time_gain.py --figures` (writes
the PNGs above).
