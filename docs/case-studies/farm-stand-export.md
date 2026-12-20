# Case study: the farm stand export bridge

A market-stand producer keeps two records: an itemized point-of-sale
export (one row per item per day: date, item, quantity sold) and a hand
written notebook column, how many of each item were made that day.

This page asks one question of those records: how much should the stand
bring next week? The export alone cannot answer it. Below: why, the join
that turns the two records into the frame the model takes as-is, and what
the numbers say about a stand's best seller.

## The situation

The export looks like the record production planning needs. It is almost
right, missing exactly one thing: it counts what sold, never what was
prepared. A sellout day reads "16" whether demand was 16 or 40, so the
recorded quantity is a lower bound on demand, not a measurement of it.
Sales are a censored version of demand (FreshRetailNet, corporate
preprint, not peer reviewed: https://arxiv.org/abs/2505.16319).

The bias is documented: naive sales rates are biased demand estimates even
for items that rarely sell out (Anupindi, Dada and Gupta,
https://doi.org/10.1287/mksc.17.4.406), and accounting for availability
rather than treating recorded sales as demand significantly changes
estimates in field data (Conlon and Mortimer,
https://doi.org/10.1257/mic.5.4.1).

And the export cannot even state the question "how often does demand
exceed what I prepared?": the batch size is the one column it does not
carry. That column exists, but in the notebook, not the till.

## Why export-only rules inherit the ceiling

The heuristics a stand naturally uses all read the export alone. The
relative rule ("it sold twice as much as the other item, bring twice as
much of it"; a common rule of thumb in market-vendor guidance, unaudited
paraphrase, no primary source on file) and the doubling rule ("it sold
out, so bring twice as much next week") both inherit the ceiling. The
ratio planner in the example is that rule written down:

```python
avg_sold = recent.groupby("product")["sold"].mean()
total_batch = frame.groupby("date")["prepared"].sum().iloc[-1]
plan = (avg_sold / avg_sold.sum() * total_batch).round()
```

Under the relative rule, an item pinned at 16 units can never out-sell a
20-unit item that never sells out: its observed share is set by the batch,
not demand. The doubling rule starts from the capped number too: from a
batch of 16 it cannot distinguish demand of 18 from demand of 60, so
whether it lands near the truth is luck.

## The data cut that answers it

Join the two records on date and item, and every day becomes a censored
observation, `sold` capped at `prepared`:

```python
sold_wide = pos.pivot_table(
    index="date", columns="item", values="quantity", aggfunc="sum"
)
prepared_wide = production.pivot_table(
    index="date", columns="item", values="prepared", aggfunc="sum"
)
frame = (
    sold_wide
    .stack()
    .rename("sold")
    .reset_index()
    .merge(
        prepared_wide.stack().rename("prepared").reset_index(),
        on=["date", "item"],
        how="outer",
    )
    .rename(columns={"item": "product"})
    .dropna(subset=["sold", "prepared"])
)  # no batch, no bound
```

The join has one deliberate gap: a day with sold counts but no hand
written batch is dropped, not treated as zero. A missing batch is
unknown, and the model must never see a fabricated bound.

That frame, with `sold`, `prepared` and `product` columns, is exactly what
`DemandModel.build` takes. The default likelihood is a censored
NegativeBinomial: a row where `sold == prepared` contributes
P(demand >= prepared) instead of a false exact count, so sellout days push
the fit upward instead of anchoring it at the batch size (PyMC example:
https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html).

```python
model = DemandModel(terms=default_terms(with_price=False))
model.build(frame)
model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
ppd = model.sample_product_predictive()  # uncensored demand draws
result = optimal_quantity(
    ppd.values[:, i], price=5.0, unit_cost=1.75, n_observations=72
)
```

`sample_product_predictive()` draws uncensored demand per product, and
`optimal_quantity()` turns those draws into the newsvendor quantity
choice per product.

## What the numbers say

The example simulates 72 market weeks for three products (seed 7), so the
truth is on the table for checking. The pie is the stuck pattern: the
stand brings 16 almost every week, with six one-off 24-unit weeks.

| product        | export avg sold | ratio plan | censored fit | true mean |
|----------------|-----------------|------------|--------------|-----------|
| Rye loaf       | 14.7            | 21         | 19           | 18        |
| Apple hand pie | 16.2            | 18         | 41           | 32        |
| Pretzel (bag)  | 8.0             | 11         | 10           | 9         |

![Sold counts against the prepared cap over 72 market weeks for the stuck product. Crimson crosses mark the weeks where sold hit the cap; each of those rows enters the fit as a bound, not a count.](images/farm-stand-export/pie-weeks.png)

The figure above is the whole problem in one panel: the sold dots flatten
onto the prepared line wherever the stand capped out. The export makes
the pie look barely stronger than the loaf (16.2 against 14.7), so the
ratio planner strands it at 18 units while the loaf keeps 21.

![Proposed quantities from the export-only ratio planner and the censored fit, against the true demand mean, for the three products.](images/farm-stand-export/planners-vs-truth.png)

The censored fit reads past the ceiling: 96 of the 216 bridged rows
entered the likelihood as bounds, and a bound on a sellout day points up,
not down. Scored against the true demand law, the pie line earns about
$76 per week under the fitted quantity versus about $55 under the ratio
plan; the stand total moves from about $148 to about $168 per week.
Synthetic numbers, showing direction, not a benchmark.

## What to do

- Keep the notebook column: it is the only record that lets a sellout day
  say "at least this much" instead of "exactly this much".
- Stop planning the repeat sellout from its capped sales average or the
  doubling rule: with this margin structure, erring generous beats erring
  capped.
- Feed the fit occasional bigger batches on purpose, and record sellout
  timing, to pin the tail the bounds cannot.

## What the fit still cannot see

The fit's pie number overshoots the truth (41 versus 32). Every pie row
is censored at or below 24, so above the highest batch ever prepared the
record says nothing: bounds keep the estimate off the ceiling but cannot
pin the tail.

Censoring is not always costly: Besbes and Muharremoglu show it can be
asymptotically harmless when stockouts are frequent relative to demand
variability (https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html).

Two upgrades tighten the tail: occasional deliberate over-preparation,
which gives the model uncensored high-bound days
([Designing your own censored observations](demand-experiments.md)), and
recording *when* the product sold out
([Stock-out timing and censored demand](stockout-timing.md)).
Jain, Rudi and Wang quantify the ordering gain once stockout timing is
added (https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html).

## Caveats

- The notebook column cannot be reconstructed later: the bridge drops
  export days with no production entry rather than fabricating a zero
  bound.
- Join on stable item names: a renamed item looks like a discontinued
  product plus a new one, and both halves lose their history.
- Day-grain dollar totals cannot substitute for the itemized export: the
  model frame needs unit counts per product.

## Provenance

All numbers, the table, and both figures come from
[`examples/export_bridge.py`](../examples/export_bridge.py): run it for
the printed table, run it with `--figures` for the PNGs. The data is
simulated on a fixed seed.

## References

- Jain, Rudi, Wang (2015), "Demand Estimation and Ordering Under Censoring," Operations Research 63(1): https://ideas.repec.org/a/inm/oropre/v63y2015i1p134-150.html
- Anupindi, Dada, Gupta (1998), "Estimation of Consumer Demand with Stock-Out Based Substitution," Marketing Science 17(4): https://doi.org/10.1287/mksc.17.4.406
- Conlon, Mortimer (2013), "Demand Estimation Under Incomplete Product Availability," AEJ: Microeconomics 5(4): https://doi.org/10.1257/mic.5.4.1
- Besbes, Muharremoglu (2013), "On Implications of Demand Censoring," Management Science 59(6): https://ideas.repec.org/a/inm/ormnsc/v59y2013i6p1407-1424.html
