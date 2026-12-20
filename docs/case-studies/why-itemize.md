# Case study: why itemize? daily totals versus per-product rows

## The situation

You need per-product bake quantities: how many loaves, how many tarts, how many
cookies. What the point-of-sale system hands over by default is often a daily
total report, one row per day.

An itemized export and a daily-total report describe the same sales at two
grains: one row per item per day, or one row per day. For some questions the
total is all you need. For the bake decision the gap is structural, not a
matter of model quality.

The model's decision inputs are per-product unit counts, `sold` and
`prepared`, one row per product
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/models.py).
A single daily total, whether units or dollars, cannot feed a per-product
decision no matter how well you fit it. Below: what the total grain supports,
what only itemized rows unlock, and a runnable comparison that puts numbers on
the difference.

## What the daily total supports

A daily total, in units or dollars, answers day-level questions well:

- **Timing and staffing**: which days run hot, how demand moves week to week,
  when to add an hour or a helper.
- **Growth and seasonality**: whether the stand is trending up, what a holiday
  week does to volume.
- **Total batch sizing**: one censored fit on daily totals (each row censored
  at the day's total `prepared`) answers "how many units should the whole
  stand make", and answers it honestly.

The trouble starts when a day-level answer is stretched into a product-level
one.

## Three things that fail at the total grain

**Per-product quantities do not exist there.** The newsvendor decision is made
per product: `optimal_quantity` consumes one product's uncensored predictive
draws against that product's price and unit cost
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/decision.py).
A total-grain fit can produce an optimal total batch, but turning it into
per-product quantities requires an allocation rule, and no allocation rule
lives inside the model.

Every rule you could apply, equal split, last week's guess, a remembered mix,
is made outside the model. A remembered mix is itemized knowledge kept in
someone's head: if you have it, you already have the itemized data.

**Pooling has nothing to pool.** The hierarchical term that lets a thin
product borrow strength from the busy ones, `GroupContribution`, operates
across group levels: per-product offsets drawn toward one shared scale
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/terms.py).
A daily total is a single group level, so the mechanism never engages. The
spreadsheet-scale version of the same idea, and why it matters for a new item
with a short history, is in diy-shrinkage.md.

**A sellout hides inside a total.** Censoring binds per row: each row is
censored at *its own* `prepared`, so a sellout row contributes
P(demand >= prepared) (models.py above; the mechanics are in
stockout-timing.md). At the total grain, the total only hits its bound when
*every* product sells out at once.

A day where the loaf sold out while the cookies had leftovers reads as a
modest, uncensored day. The recorded total inherits the sum of the caps, its
mean drifts down, and the bias is the one the censored-demand literature
documents for naive sales counts: recorded sales are a lower bound on demand,
and naive rates are biased even for rarely-stocked-out items (Anupindi, Dada
and Gupta 1998, https://doi.org/10.1287/mksc.17.4.406).

Aggregating before estimating discards where the constraint bit, which is why
unconstraining methods in revenue management work at the item level
(Kourentzes, Li and Strauss,
https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf).

A dollar total is worse still: it is a price-weighted mixture of units, so
even the aggregate-units read needs deflating, and a price change or
promotion reads as a demand spike.

## The cut: the same demand, read both ways

The demonstration draws one simulated history (52 days, deterministic seed)
with three products: a strong seller chronically under-prepared, a steady
middle product, and a new item with 14 days of history. The same demand is
read at both grains, both grains get a fit, and both plans are scored against
the truth the data was drawn from.

Both grains fit with the same model, because the censoring is per row:

```python
item, totals = make_frames()  # 118 itemized rows, 52 daily-total rows

model = DemandModel(terms=default_terms(with_price=False))
model.build(item)  # every row censored at its own `prepared`
model.fit(draws=400, tune=400, chains=2, random_seed=19, progressbar=False)
```

Sellout visibility is where the grains separate. **38 of 118 itemized rows
sit at their cap.** The total hits its own bound on **2 of 52 days**. One
real day from the frame:

| Product      |  Sold | Prepared |
|--------------|------:|---------:|
| Seed loaf    |    26 |       26 |
| Rustic tart  |    11 |       20 |
| Anise cookie |     0 |       10 |
| **Total**    | **37**|  **56**  |

The itemized rows state the loaf's sellout directly. The total row is 19
units short of its bound: a healthy-looking day with a sellout buried in it.
Days like this drag the recorded total's mean down while the per-product rows
keep the information.

## What the numbers say

The itemized fit recovers demand past the loaf's cap. The loaf's raw sold
mean is 23.2, pinned at its cap of 26; the censored fit reads 30.0 against a
true mean of 34. The tart fits at 12.5 (true 14). The cookie has only 14
rows, and the hierarchical term pulls its offset toward the shared level
instead of riding its own noise: it fits at 5.1 against a true mean of 5.0.

With per-product draws in hand, the plan is one optimization per product:

```python
ppd = model.sample_product_predictive()
plan = {}
for i, product in enumerate(ppd.coords["product"].values):
    result = optimal_quantity(
        ppd.values[:, i],
        price=prices[product],
        unit_cost=costs[product],
        n_observations=n_days[product],
    )
    plan[product] = int(result.best_q)
```

The total-grain fit does its own job fine: an optimal batch of 42 units for
the whole day. Then the allocation happens outside the model, equal thirds
because no better rule exists without item data:

```python
total_q = optimal_quantity(
    total_ppd.values[:, 0],  # one draw set for the whole day
    price=7.0,
    unit_cost=2.0,
).best_q  # 42: an honest total batch
split_q = int(np.round(total_q / 3))  # 14 each: a rule, not a fit
```

![Plan quantities per product: true mean demand (34, 14, 5) next to the
itemized plan (35, 14, 6) and the equal split of the total batch (14 for
every product). The itemized bars track each product's truth; the split gives
the loaf 14 units against a true mean of 34.](images/why-itemize/plan-quantities.png)

| Product      | True mean demand | Itemized plan | Equal split of the total |
|--------------|-----------------:|--------------:|-------------------------:|
| Seed loaf    |               34 |            35 |                       14 |
| Rustic tart  |               14 |            14 |                       14 |
| Anise cookie |                5 |             6 |                       14 |

![Expected daily lost sales plus waste per product under both plans, in
units per day: under the equal split the loaf loses 20.1 units a day to
missed sales and the cookie wastes 9.0; under the itemized plan the
loaf's lost sales drop to 5.5 and the cookie's waste to 1.8.](images/why-itemize/daily-loss-decomposition.png)

Against the simulated truth, the split starves the loaf (20.1 lost sales
a day) and pads the cookie (9.0 wasted units a day). The itemized plan
cuts both: the loaf's lost sales drop to 5.5 a day and the cookie's waste
to 1.8. Expected profit: **171 dollars a day under the itemized plan
versus 105 under the split**.

One honesty note on the wobble: the two fits are MCMC, so between machines an
itemized quantity can move by a unit and the itemized profit by a dollar. The
gap does not move: the split always starves the product that sells out and
pads the one that wastes, while the itemized plan prices each product against
its own censored history. And the exact numbers belong to the simulation, not
to your stand; the structural result, that the total grain never produces
per-product quantities at all, holds for any data.

## What to do

Itemize the products you actually make decisions about, and lump the long
tail, the one-off specials and near-retirement items, into an "other" row.
The default term list supports this mixed regime directly:

```python
terms = default_terms(with_category=True)
# adds a GroupContribution over a `category` column alongside the product one
```

The itemized products get their own quantities, thin items borrow strength,
and the "other" pool gets a quantity of its own with censoring handled at the
pool's boundary. What the pool does not rescue:

- **An unactionable quantity.** If nobody bakes "the pool", its optimal
  quantity is arithmetic without a decision behind it. A pool is only worth
  fitting if it is a real production unit.
- **Censoring inside the pool.** A sold-out item buried in "other" still reads
  as a normal pool day: the total-grain blindness recurs at whatever grain
  you stop itemizing at.
- **Incoherent decision math.** The newsvendor objective needs one price and
  one unit cost per unit (decision.py above). A pool of differently priced
  items has neither, so its quantity can be estimated but not meaningfully
  optimized.

Caveats worth keeping next to the plan:

- The equal split is the least favorable honest allocation. A producer
  working from a remembered mix does better than equal thirds, but that mix
  is itemized knowledge kept outside the system, which is the point the
  comparison makes rather than hides.
- Pooling helps thin items but does not replace data: below a few
  observations per product the optimizer flags the result as prior-dominated
  and it should be sanity-checked against raw sales (decision.py above,
  where the threshold and a real oversized-order story are recorded).
- The claim that a typical export records what sold and not what was
  prepared is the framing premise of this case study family, and it is
  stated from practice rather than cited: check your own export before
  relying on it. If your system does record production quantities, you
  skip the join step entirely.

- No real sales data was used in the demonstration; all numbers are
  simulated.

For the reshape that gets from a raw itemized export to the modeling frame,
see farm-stand-export.md and `examples/export_bridge.py`.

Side note, provenance only: every number and both figures on this page come
from one script, [`examples/why_itemize.py`](https://github.com/3pm-baking/nachfrage/blob/main/examples/why_itemize.py).
Run `uv run examples/why_itemize.py`
for the text report, or `uv run --group plot examples/why_itemize.py
--figures` to regenerate the PNGs above. The script is the record, not the
analysis; the page above is the analysis.

## References

- Anupindi, R., Dada, M., Gupta, S. (1998). "Estimation of Consumer Demand with Stock-Out Based Substitution." *Marketing Science* 17(4), 406-423. https://doi.org/10.1287/mksc.17.4.406
- Kourentzes, N., Li, F., Strauss, A. K. "Unconstraining Methods in Revenue Management Systems." https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf
- Nachfrage source: models.py, terms.py and decision.py at https://github.com/3pm-baking/nachfrage/tree/main/src/nachfrage
- Sibling case studies: stockout-timing.md (censoring mechanics, sellout timing), diy-shrinkage.md (pooling by hand), farm-stand-export.md (getting the itemized frame out of an export), spiral-down.md (what re-forecasting from capped sales does over time).
