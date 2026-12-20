# Case study: pooling across sites with thin history

A producer sells the same three products at a busy weekly market and, more
recently, a small storefront stall. The market has a year of history; the
stall has a handful of weeks, and because its owner guessed quantities low,
its early days are sellouts the record shows only as lower bounds. Fit the
stall alone and almost nothing identifies: a few rows must carry an
intercept, one offset per product, and a dispersion estimate. [Partial
pooling in a spreadsheet](diy-shrinkage.md) treats that estimation problem
in closed form; this case study covers what `nachfrage`'s hierarchical
partial pooling does, what it does not fix, and the data habits behind it
(`examples/multi_site_pooling.py` is runnable).

## One frame, one more column

The data shape does not change: one row per product per day with `sold`,
`prepared` and `product` ([the input contract](https://github.com/3pm-baking/nachfrage)).
Multi-site adds one `site` column and one `GroupContribution` term per
grouping column (PyMC example of the mechanism:
https://www.pymc.io/projects/examples/en/latest/case_studies/hierarchical_partial_pooling.html):

```python
model = DemandModel(
    terms=[
        Intercept(prior=Prior("Normal", mu=np.log(12), sigma=0.5)),
        GroupContribution(data_source="product", prior=...),
        GroupContribution(data_source="site", prior=...),
    ],
    group="product",
)
```

`group="product"` keeps the decision dimension on products. With two group
terms, per-product-per-site demand comes from `sample_group_predictive()`
(uncensored draws over the product by site grid) or `summarize_demand()`,
which adds each cell's observation and sellout counts (both in
[the package README](https://github.com/3pm-baking/nachfrage)).

## What pooling does

Each group gets a non-centered offset: a raw standard-normal effect per
level, scaled by a between-group scale, gathered onto the rows that belong
to it. The linear predictor is `exp(intercept + product offset + site
offset)`, wrapped in one shared NegativeBinomial likelihood with one shared
overdispersion parameter for every product and site. Two consequences:

- **A slow item borrows from fast ones.** Product offsets are estimated from all
  rows at once, so a rarely-seen product keeps its place relative to the others.
- **A new site borrows from established ones.** With few rows of its own, a site's
  level is pulled toward the shared mean instead of following its own noise.

This is the borrowing-strength idea from disease mapping (Clayton and
Kaldor, https://pubmed.ncbi.nlm.nih.gov/3663823), and cross-site structure
is also what makes censored per-store estimates solvable: work on 45 retail
stores notes that one censored observation per store is only tractable
because of the cross-store structure
(https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/).

## What pooling does not rescue

Shrinkage is a bias toward the shared mean, and the worked example shows its
price: the stall's true traffic is 0.70 of the market's, the fitted relative
traffic comes out 0.85, and the stall's fitted demand levels overshoot truth
by 20 to 43%. With only two sites the between-group scale is barely
estimated, so the pull rests mostly on the prior: treat the stall's fitted
level as a network-informed default, not a measurement. More sites let the
model estimate how different sites really are and shrink adaptively.

Pooling also cannot recover demand the record hides. If a site
under-prepares everywhere, every one of its rows is a bound, "demand was at
least this", and the fit leans on the network rather than on that site:
pooling redistributes information, it does not create it. The record itself
has to improve, by preparing above demand on purpose some weeks
([Designing your own censored observations](demand-experiments.md)) or by
recording when the product sold out, which recovers most of the information
the bound destroys (Jain, Rudi and Wang,
https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html). Censoring also
hurts least where stockouts are frequent relative to demand variability
(Besbes and Muharremoglu, https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html).

## Dollar totals or unit counts

Whatever records the sales, the granularity decision is the same. Day-grain
dollar totals are enough for timing and growth reads (our assessment, not a
sourced claim). They cannot feed per-product production planning: the
censored count model needs unit counts per product plus the batch, `sold`
and `prepared` per row ([the input contract](https://github.com/3pm-baking/nachfrage)).
So plan from the itemized record; the public datasets that demonstrate
demand recovery are itemized per product and annotated for stockouts, not
dollar totals (FreshRetailNet-50K, corporate preprint, not peer reviewed,
https://arxiv.org/abs/2505.16319); the transform from an itemized export
plus a hand-kept production record into this frame is
[the farm stand export bridge](farm-stand-export.md).

## The one constant across sites: the production record

Sites differ in systems, footfall and chaos, but the `prepared` column is
the same discipline everywhere: one recorded number per product per day,
what was made. Without it a sellout is invisible and the sales count is
silently taken as demand; naive sales rates are biased even for items that
rarely sell out (Anupindi, Dada and Gupta,
https://doi.org/10.1287/mksc.17.4.406), and accounting for availability
significantly changes estimates in field data (Conlon and Mortimer,
https://doi.org/10.1257/mic.5.4.1). A day with sales but no recorded batch
is unknown, not zero, and must be dropped rather than given a fabricated
bound ([the farm stand export bridge](farm-stand-export.md)).

## Caveats

- All numbers are synthetic, from `examples/multi_site_pooling.py` on a fixed
  seed: they show the direction of the pooling effect, not a benchmark.
- The model assumes each product's relative popularity is the same at every
  site: a product by site interaction is not representable with these terms,
  and two sites provide too little data to add more.
- Fitted demand from `sample_group_predictive()` is per reference window; scale it before comparing sites with different lengths.

## References

- Clayton, Kaldor (1987), Biometrics 43(3), empirical Bayes for disease mapping: https://pubmed.ncbi.nlm.nih.gov/3663823
- Jain, Rudi, Wang (2015), Operations Research 63(1): https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html
- Anupindi, Dada, Gupta (1998), Marketing Science 17(4): https://doi.org/10.1287/mksc.17.4.406
- Conlon, Mortimer (2013), AEJ: Microeconomics 5(4): https://doi.org/10.1257/mic.5.4.1
- Besbes, Muharremoglu (2013), Management Science 59(6): https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html
