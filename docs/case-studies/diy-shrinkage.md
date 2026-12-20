# Case study: partial pooling in a spreadsheet

You sell at a handful of locations: shops, stalls, market days. Each location's sales history is thin.
Four Saturdays into a new stall you are already making baking decisions from its average, and that
average is mostly noise. The remedy is a closed form you can put in three spreadsheet cells, from
disease mapping: many small areas, each with too few cases to trust on its own [1].

## The problem: thin histories swing wildly

One location has 40 days of history averaging 70 units per day; a new stall has 4 days averaging 80. The
raw averages say the new stall is better, but 4 noisy days can easily produce an 80 when the truth is 70.
Two bad options follow:

- Use each location's own average: the 4-day estimate is wild, and production plans inherit the noise.
- Use one combined average for everything: stable, but it erases real differences; if one location
  genuinely pulls 14% more units per day, the combined number is wrong for both.

The middle path: let each location keep its own number, but pull it partway toward the overall average,
pulling harder the less data it has. That is **partial pooling**, and the pulling falls out of arithmetic,
not vibes [2].

## The closed form

Clayton and Kaldor (1987) derived an empirical Bayes estimator for disease rates across small areas, a
weighted compromise between each area's own rate and the overall mean [1]. In spreadsheet terms:

```
shrunk rate = (own units + k x overall rate) / (own days + k)
```

`k` is the prior weight, measured in days. It answers one question: "how many days is the overall average
worth?" With `k = 10`, the network average carries the information of 10 days of data. In plain language:
blend the location's own rate with the overall rate, weighted by how much data the location has; its own
data gets a share of `own days / (own days + k)`, the prior gets the rest.

The same formula appears as `(O + v) / (E + u)` in the disease-mapping literature, where O is observed
cases, E is expected counts, and the prior's strength and weight are estimated from how spread out the
areas are [2]. You do not need that machinery at small scale; a judgment `k` does the same job.

## A worked spreadsheet example

Two locations, one long history and one thin one. The overall rate is the pooled average: 3,120 units
over 44 days = 70.9 per day. Set `k = 10` days, so the prior contributes 10 x 70.9 = 709 pseudo-units.

| Location      | Days | Units | Naive rate | Shrunk rate |
|---------------|------|-------|------------|-------------|
| Downtown shop | 40   | 2,800 | 70.0       | 70.2        |
| Riverside     | 4    | 320   | 80.0       | 73.5        |

The worked rows: Downtown is `(2800 + 709) / (40 + 10) = 70.2`, barely moved, since its own data holds
40/50 = 80% of the vote; Riverside is `(320 + 709) / (4 + 10) = 73.5`, its 80 pulled two thirds of the way
to 70.9, since its own data holds only 4/14 = 29% of the vote. What the formula does over time: suppose
Riverside really is better and holds 80 per day while accumulating history. At 40 days,
`(3200 + 709) / 50 = 78.2`; shrinkage is a temporary discount on thin evidence, not a permanent penalty.
A stall with a single 95-unit day lands at `(95 + 709) / 11 = 73.1`.

```
# columns: B = days, C = units; k_days is a named cell; E2 copies down
overall rate (F1):  =SUM(C2:C3) / SUM(B2:B3)
naive rate   (D2):  =C2 / B2
shrunk rate  (E2):  =(C2 + k_days * $F$1) / (B2 + k_days)
```

## The Instacart upgrade: pool outward until you hit a sample size

One fixed `k` simplifies what mature systems do. Instacart's item-availability model (G-T-R: General,
Trending, Real-Time) computes its long-term "General" score by searching outward from the most local and
recent data until a required minimum sample size K is reached. Their example: a frequent item like
organic banana can use one store over 7 days, while a tail item may need 180 days nationwide to reach K [3].

Translated to a small business: start with the most local window (this location, recent weeks) and pool
outward to broader levels (this location, all time; this product category; everything) until you have a
minimum sample you trust, say 30 to 50 observations. Popular items stay local; thin ones borrow more; in
spreadsheet terms it is the same formula with a bigger effective `k` per outer level.

One step further, only to mark the ceiling: the Clayton-Kaldor compromise can also lean on *neighbors*
rather than the global mean, the BYM/CAR family of spatial models, where each area's prior is the average
of its adjacent areas' rates [4]. That needs enough locations for "neighbor" to mean something.

## When to graduate from the spreadsheet to a model

The spreadsheet does one thing well: a stable rate per location from thin data. Move to a real hierarchical
model (in this repo, `nachfrage`) when any of these become true:

- **Sellouts happen.** If you regularly sell out, recorded units per day are a floor, not a demand
  estimate, and shrinking a biased floor gives a confident wrong number. Handling censoring and pooling
  at the same time needs a likelihood, not a formula [5][6].
- **You want covariates.** Price changes, weekday effects, weather. Shrinking toward a common mean
  answers "how busy is this place"; covariates answer "why", and only a model holds both.
- **You need uncertainty, not a point.** A production decision wants a distribution over demand, so
  over- and under-preparation get priced by their real costs.

The building blocks exist: censored likelihoods are documented [5][6], hierarchical partial pooling is a
standard PyMC case study [7], and a PyMC-Marketing issue tracks latent demand estimation as missing [8].

## Caveats

- **Exchangeability.** Shrinkage treats location differences as partly chance, partly real. If Riverside
  is genuinely much better from day one, the shrunk estimate discounts real signal. With 2 to 5 locations
  you cannot estimate how much variation is real: Clayton-Kaldor estimate the prior from dispersion
  across many areas [2], and you have too few. Treat `k` as a judgment dial: try 5, 10, 25, and check
  that no baking decision flips.
- **Censoring still biases the inputs.** Every sellout day understates demand in the data you feed the
  formula. The stock-out timing case study in this folder covers the recording habit that fixes the
  inputs; a spreadsheet cannot fix a biased input, only average it.
- **Exposure matters.** The formula assumes comparable days; if one location is open 6 hours and another 3,
  use per-hour (or per-passers-by) rates and express `k` in the same exposure units.
- **It is a rate estimator, not a demand distribution.** Fine for ranking locations and sanity-checking
  production levels; not a substitute for order-quantity optimization under uncertainty.

## References

- [1] Clayton, D., Kaldor, J. (1987). ["Empirical Bayes Estimates of Age-Standardized Relative Risks for Use in Disease Mapping."](https://pubmed.ncbi.nlm.nih.gov/3663823) *Biometrics* 43(3), 671-681.
- [2] The Poisson-Gamma empirical Bayes estimator `(O+v)/(E+u)` in R's DCluster, with dispersion-based estimation of the prior parameters: [DCluster, `empbaysmooth`](https://search.r-project.org/CRAN/refmans/DCluster/html/empbaysmooth.html)
- [3] He, J. (2023). ["How Instacart Modernized the Prediction of Real Time Availability for Hundreds of Millions of Items While Saving Costs."](https://tech.instacart.com/how-instacart-modernized-the-prediction-of-real-time-availability-for-hundreds-of-millions-of-items-59b2a82c89fe)
- [4] PyMC example gallery: ["Conditional Autoregressive (CAR) Models for Spatial Data"](https://www.pymc.io/projects/examples/en/latest/spatial/conditional_autoregressive_priors.html)
- [5] Orduz, J. ["Bayesian Censoring Data Modeling: A Primer."](https://juanitorduz.github.io/censoring/)
- [6] Orduz, J. ["Demand Forecasting with Censored Likelihoods."](https://juanitorduz.github.io/demand/)
- [7] PyMC case study: ["Hierarchical Partial Pooling for Repeated Binary Trials"](https://www.pymc.io/projects/examples/en/latest/case_studies/hierarchical_partial_pooling.html)
- [8] pymc-labs/pymc-marketing issue #1644, ["Add latent demand estimation functionality"](https://github.com/pymc-labs/pymc-marketing/issues/1644)
