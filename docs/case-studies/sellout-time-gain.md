# Case study: what recording the sellout time is worth

The stock-out timing case study makes the conceptual argument: a sold-out day
collapses to the bound "demand was at least the batch size", and one recorded
field, the time of the sellout, restores the demand information that bound
destroyed. This is its quantitative companion: one fixed set of simulated
market days, two estimation regimes on the same sold counts (the second
enriched by sellout times), and the resulting policies priced against the true
demand distribution. All numbers come from `examples/sellout_time_gain.py`,
with nothing depending on library internals.

## The scenario

Eighty days of one product, demand mean 30 over a full window with
day-to-day overdispersion, and a batch of 18 prepared each day: 67 of the 80
days end in a sellout, the heavy-censoring steady state of a chronically
under-sized batch. Two regimes fit the same days:

- **Censored-only** (a): sold counts only. A sellout day's "sold 18" is read
  as an upper bound, P(demand >= 18); the 13 uncensored days carry exact
  counts. This is the information content of the censored-demand default.
- **Sellout-time informed** (b): the same counts, plus the fraction of the
  window at which the product sold out. A batch of N selling out at time t
  under Poisson arrivals makes t an observation of the Nth arrival: an
  Erlang likelihood on the day's rate, right-censored when never reached.

Run it from the repo root (measured around 5 seconds):
`uv run nachfrage/examples/sellout_time_gain.py`

## What one extra field buys

Output of the example (seeded and reproducible):

| Regime | mu, mean (sd) | quantity | profit per day | loss vs oracle |
|---|---|---|---|---|
| Censored-only | 38.4 (8.7) | 46.5 | 74.84 | 5.67 |
| Sellout-time | 29.6 (1.7) | 35.2 | 80.43 | 0.08 |
| Oracle (true parameters) | 30.0 | 36.0 | 80.51 | 0.00 |

All synthetic and illustrative, not a replication of any published study:

1. Censored-only is not just biased, it is nearly uninformative here. With
   84% of days reduced to a single bound, level and dispersion trade off
   along a ridge: the posterior settles on mean 38.4, standard deviation 8.7,
   badly off the true 30 and wildly uncertain about it. The miss direction is
   scenario-dependent, but the imprecision is structural: bounds cannot pin
   a level.
2. The sellout-time posterior lands on the truth, tight: mean 29.6, standard
   deviation 1.7, quantity 35.2 against an oracle quantity of 36.0.
3. Priced against the true distribution at a 70% critical ratio ($5 price,
   $1.50 unit cost, no salvage), censored-only loses $5.67 per day and
   sellout-time $0.08: on these days the timing observations eliminate
   98.6% of the expected-profit loss.

Calibration: Jain, Rudi and Wang (2015) report timing observations eliminate
76.1% of the expected-profit loss versus stockout-event-only learning
(https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326). The example
does not reproduce their study; 98.6% is one seed of a hard scenario, and
the robust claim is the direction and rough size of the effect.

## Why timing carries that much

- Jain, Rudi and Wang (2015): for Poisson and normal demand with unknown
  mean, all the demand information in the timing of sales is captured by the
  single number, the stockout time; timing helps most under high demand
  uncertainty and low margins (URL above).
- Bensoussan and Guo (2015): with lost sales unobservable and stockout times
  observable, the arrival rate is learnable from stockout times alone; a
  batch of size N selling out is literally an observation of the rate
  (https://pubsonline.informs.org/doi/abs/10.1287/opre.2015.1376).
- Anupindi, Dada and Gupta (1998): with stockout times and cumulative sales
  observed, the maximum-likelihood estimators are especially simple; with
  times missing, expectation-maximization treats them as missing data;
  naive sales rates are biased even for rarely-stocked-out items
  (https://doi.org/10.1287/mksc.17.4.406). Attribution correction: there is
  no Anupindi-Bassok-Zeevi paper; verified against Anupindi's publication
  list (https://web-static.stern.nyu.edu/om/faculty/anupindi/research.html).

The Erlang first-passage framing (sellout time of a batch of N under Poisson
rate lambda is the Nth arrival time, censored if never reached) is assembled
from these two Operations Research papers, attributed to no single source;
the example states it as an explicit likelihood with no library semantics.

## The honest state

Record sellout times as data today: hour precision is enough, noted next to
the product tally on sellout days (guidance in [stockout-timing.md],
caveat lines 79 to 83). Do not treat a sellout-time fit inside the library
as settled. The library censors every row at `prepared`
(`src/nachfrage/models.py:201-204`) and has no
timestamp fields, so regime (b) exists only in the example script. The
intended in-library channel for sellout times is the exposure composition,
where applying an effective window to a row also censored at `prepared`
stacks growing mass at the discrete boundary; that composition is documented
as unstable pending follow-up in `examples/exposure_demo.py` lines 148 to
154 (demonstrably unstable on sellout-heavy synthetic data). Until resolved,
the example here is the safe form: an independent likelihood showing what
the field is worth, and data collection that starts today.

## Caveats

- All quantities are synthetic, one fixed seed, one scenario; the 98.6% and
  the censored-only miss direction should not be quoted beyond this example,
  and the profit arithmetic is illustrative (ranking robust to price level,
  dollar magnitudes are not).
- The constant-rate assumption within a window is the same simplification
  the cited papers make; real intraday demand has peaks. Regime (b) also
  uses exact counts on non-sellout days; a times-only regime learns less.

## References

- Jain, S., Rudi, N., Wang, T. (2015). "Demand Estimation and Ordering Under
  Censoring: Stock-Out Timing Is (Almost) All You Need." Operations Research
  63(1), 134-150. https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326
- Bensoussan, A., Guo, P. (2015). "Managing Nonperishable Inventories with
  Learning About Demand Arrival Rate Through Stockout Times." Operations
  Research 63(3), 602-609. https://doi.org/10.1287/opre.2015.1376
- Anupindi, R., Dada, M., Gupta, S. (1998). "Estimation of Consumer Demand
  with Stock-Out Based Substitution." Marketing Science 17(4), 406-423.
  https://doi.org/10.1287/mksc.17.4.406 ; publication-list check:
  https://web-static.stern.nyu.edu/om/faculty/anupindi/research.html