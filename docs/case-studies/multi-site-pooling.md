# Case study: pooling across sites with thin history

## The situation

A producer sells the same three products at a busy weekly market and, more
recently, a small storefront stall. The market has 36 weeks of history; the
stall has six, and because its owner guessed quantities low while learning
the demand, its early weeks are sellouts the record shows only as lower
bounds. In the worked record below, 49 of 126 rows are sellouts.

Fit the stall alone and almost nothing identifies: a few rows must carry an
intercept, one offset per product, and a dispersion estimate. The question
this page answers: can one pooled model across both sites pin down the
stall's demand anyway, and what does that estimate cost?

[Partial pooling in a spreadsheet](diy-shrinkage.md) treats that estimation
problem in closed form; this case study covers what `nachfrage`'s
hierarchical partial pooling does, what it does not fix, and the data habits
behind it.

## The data cut: one frame, one more column

The data shape does not change: one row per product per day with `sold`,
`prepared` and `product` ([the input
contract](https://github.com/3pm-baking/nachfrage)). Multi-site adds one
`site` column and one `GroupContribution` term per grouping column:

```python
terms = [
    Intercept(prior=Prior("Normal", mu=np.log(12), sigma=0.5)),
    GroupContribution(
        data_source="product",
        prior=Prior(
            "Normal", mu=0, sigma=Prior("HalfNormal", sigma=0.5), dims="product"
        ),
    ),
    GroupContribution(
        data_source="site",
        prior=Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=0.3), dims="site"),
    ),
]
```

Each group term is a non-centered offset: a raw standard-normal effect per
level, scaled by a between-group scale, gathered onto the rows that belong
to it.

The linear predictor is `exp(intercept + product offset + site offset)`,
wrapped in one shared NegativeBinomial likelihood with one shared
overdispersion parameter for every product and site (PyMC example of the
mechanism:
[hierarchical partial pooling](https://www.pymc.io/projects/examples/en/latest/case_studies/hierarchical_partial_pooling.html)).

Fitting and reading out uncensored demand per product per site:

```python
model = DemandModel(terms=terms, group="product")
model.build(frame)
model.fit(draws=500, tune=500, chains=2, random_seed=1)
summary = summarize_demand(model)
```

`group="product"` keeps the decision dimension on products. With two group
terms, per-product-per-site demand comes from `sample_group_predictive()`
(uncensored draws over the product by site grid) or `summarize_demand()`,
which adds each cell's observation and sellout counts (both in
[the package README](https://github.com/3pm-baking/nachfrage)).

## What pooling buys: the fast site carries the slow one

Two consequences fall out of the shared structure:

- **A slow item borrows from fast ones.** Product offsets are estimated
  from all rows at once, so a rarely-seen product keeps its place relative
  to the others.
- **A new site borrows from established ones.** With few rows of its own,
  a site's level is pulled toward the shared mean instead of following its
  own noise.

In the worked record, the fit lands the established site near the truth
(Rye loaf 18.4 fitted vs 18.0 true; Seeded roll 11.3 vs 12.0; Pretzel
10.2 vs 9.0).

The product structure holds together across sites too: Seeded roll fitted
0.60 of Rye loaf vs 0.67 true, Pretzel fitted 0.55 vs 0.50 true.

The site effect is where the story gets interesting. Read the fitted group
offsets directly from the posterior:

```python
offsets = model.idata["posterior"].ds["site_offset"]
relative = np.exp(offsets.mean(("chain", "draw")) - reference_offset)
```

The offsets are confounded with the shared intercept, so only their
differences carry meaning: each site's multiplier is expressed relative to
the reference site.

![Scatter plot of fitted versus true relative traffic per site. Riverside
market sits at 1.00 for both. Orchard square's true traffic is 0.70 and its
fitted traffic is 0.87, with an arrow showing the pull of pooling toward
the network mean line at 1.00.](images/multi-site-pooling/site-traffic-shrinkage.png)

The stall's fitted traffic is 0.87 of the market's; the truth is 0.70. The
pull toward the network mean is the pooling, and it is the price of six
thin weeks, two of them pure bounds.

## What the shrinkage costs: the overshoot

Shrinkage is a bias toward the shared mean, and it shows up in the stall's
fitted demand levels.

![Grouped bar chart per product at Orchard square comparing true weekly
demand, fitted demand, and the recorded capped average. Rye loaf fits at
16.7 against a true 12.6, marked plus 33 percent; Seeded roll 9.9 against
8.4, plus 18 percent; Pretzel 8.9 against 6.3, plus 41 percent.](images/multi-site-pooling/site-level-overshoot.png)

The stall's fitted demand levels overshoot truth by 18 to 41%. With only
two sites the between-group scale is barely estimated, so the pull rests
mostly on the prior: treat the stall's fitted level as a network-informed
default, not a measurement.

More sites let the model estimate how different sites really are and shrink
adaptively.

Pooling also cannot recover demand the record hides. If a site
under-prepares everywhere, every one of its rows is a bound, "demand was at
least this", and the fit leans on the network rather than on that site:
pooling redistributes information, it does not create it.

The record itself has to improve: prepare above demand on purpose some
weeks ([Designing your own censored
observations](demand-experiments.md)), or record when the product sold out,
which recovers most of the information the bound destroys (Jain, Rudi and
Wang, [Operations Research 2015](https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html)).

Censoring also hurts least where stockouts are frequent relative to demand
variability (Besbes and Muharremoglu,
[Management Science 2013](https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html)).

This is the borrowing-strength idea from disease mapping (Clayton and
Kaldor, [Biometrics 1987](https://pubmed.ncbi.nlm.nih.gov/3663823)), and cross-site structure
is also what makes censored per-store estimates solvable: work on 45 retail
stores notes that one censored observation per store is only tractable
because of the cross-store structure
([Amjad and Shah 2017](https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/)).

## Unit counts and the production record

Whatever records the sales, the granularity decision is the same. Day-grain
dollar totals are enough for timing and growth reads (our assessment, not a
sourced claim), but they cannot feed per-product production planning: the
censored count model needs unit counts per product plus the batch, `sold`
and `prepared` per row ([the input
contract](https://github.com/3pm-baking/nachfrage)). The public datasets
that demonstrate demand recovery are itemized per product and annotated
for stockouts, not dollar totals (FreshRetailNet-50K, corporate preprint,
not peer reviewed, [arXiv:2505.16319](https://arxiv.org/abs/2505.16319)); the transform into
this frame is [the farm stand export bridge](farm-stand-export.md).

Sites differ in systems, footfall and chaos, but the `prepared` column is
the same discipline everywhere: one recorded number per product per day,
what was made. Without it a sellout is invisible and the sales count is
silently taken as demand; naive sales rates are biased even for items
that rarely sell out (Anupindi, Dada and Gupta,
[Marketing Science 1998](https://doi.org/10.1287/mksc.17.4.406)), and accounting for availability
significantly changes estimates in field data (Conlon and Mortimer,
[AEJ: Microeconomics 2013](https://doi.org/10.1257/mic.5.4.1)). A day with sales but no recorded
batch is unknown, not zero, and must be dropped rather than given a
fabricated bound ([the farm stand export bridge](farm-stand-export.md)).

## Caveats

- All numbers are synthetic, from `examples/multi_site_pooling.py` on a
  fixed seed: they show the direction of the pooling effect, not a
  benchmark.
- The model assumes each product's relative popularity is the same at every
  site: a product by site interaction is not representable with these
  terms, and two sites provide too little data to add more.
- Fitted demand from `sample_group_predictive()` is per reference window;
  scale it before comparing sites with different lengths.

## Provenance

Every number and figure on this page comes from one runnable script, run
with its default seed: [examples/multi_site_pooling.py](../../examples/multi_site_pooling.py).
Text output is the default mode; `uv run --group plot
examples/multi_site_pooling.py --figures` regenerates the two PNGs above.

## References

- Clayton, Kaldor (1987), [empirical Bayes for disease mapping, Biometrics 43(3)](https://pubmed.ncbi.nlm.nih.gov/3663823)
- Jain, Rudi, Wang (2015), [Operations Research 63(1)](https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html)
- Anupindi, Dada, Gupta (1998), [Marketing Science 17(4)](https://doi.org/10.1287/mksc.17.4.406)
- Conlon, Mortimer (2013), [AEJ: Microeconomics 5(4)](https://doi.org/10.1257/mic.5.4.1)
- Besbes, Muharremoglu (2013), [Management Science 59(6)](https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html)
