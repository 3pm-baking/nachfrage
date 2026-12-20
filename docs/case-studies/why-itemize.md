# Case study: why itemize? daily totals versus per-product rows

An itemized point-of-sale export and a daily-total report describe the same sales at two grains: one row per item per day, or one row per day. The daily total is easier to get and easier to read, and for some questions it is all you need. For production planning it is not, and the gap is structural, not a matter of model quality: the model's decision inputs are per-product unit counts (`sold` and `prepared`, one row per product, https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/models.py), so a single daily total, whether units or dollars, cannot feed a per-product decision no matter how well you fit it. Below: what the total grain supports, what only itemized rows unlock, the mixed regime most small producers land in, and a runnable comparison (`examples/why_itemize.py`).

## What the daily total supports

A daily total, in units or dollars, answers day-level questions well:

- **Timing and staffing**: which days run hot, how demand moves week to week, when to add an hour or a helper.
- **Growth and seasonality**: whether the stand is trending up, what a holiday week does to volume.
- **Total batch sizing**: one censored model fit on daily totals (each row censored at the day's total `prepared`) answers "how many units should the whole stand make", and answers it honestly.

The trouble starts when a day-level answer is stretched into a product-level one.

## What the total cannot support

Three things fail at the total grain, each for a structural reason.

**Per-product quantities do not exist there.** The newsvendor decision is made per product: `optimal_quantity` consumes one product's uncensored predictive draws against that product's price and unit cost (https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/decision.py). A total-grain fit can produce an optimal *total* batch, but turning it into per-product quantities requires an allocation rule, and no allocation rule lives inside the model. Every rule you could apply, equal split, last week's guess, a remembered mix, is made outside the model, and a remembered mix is itemized knowledge kept in someone's head: if you have it, you already have the itemized data.

**Pooling has nothing to pool.** The hierarchical term that lets a thin product borrow strength from the busy ones, `GroupContribution`, operates across group levels: per-product offsets drawn toward one shared scale (https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/terms.py). A daily total is a single group level, so the mechanism never engages. The spreadsheet-scale version of the same idea, and why it matters for a new item with a short history, is in the partial-pooling case study (diy-shrinkage.md).

**A sellout hides inside a total.** Censoring binds per row: each row is censored at *its own* `prepared`, so a sellout row contributes P(demand >= prepared) (models.py above; the mechanics are in stockout-timing.md). At the total grain, the total only hits its bound when *every* product sells out at once. A day where the loaf sold out while the cookies had leftovers reads as a modest, uncensored day. The recorded total inherits the sum of the caps, its mean drifts down, and the bias is the one the censored-demand literature documents for naive sales counts: recorded sales are a lower bound on demand, and naive rates are biased even for rarely-stocked-out items (Anupindi, Dada and Gupta 1998, https://doi.org/10.1287/mksc.17.4.406). Aggregating before estimating discards where the constraint bit, which is why unconstraining methods in revenue management work at the item level (Kourentzes, Li and Strauss, https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf).

A dollar total is worse still: it is a price-weighted mixture of units, so even the aggregate-units read needs deflating, and a price change or promotion reads as a demand spike.

## The levers that unlock with per-product rows

With one row per product per day (`sold`, `prepared`, `product`), each of these becomes available, and none of them is available before:

1. `DemandModel.build` takes the frame as-is, and every row is censored at its own `prepared`, so sellouts are handled without any flag column (models.py above).
2. `sample_product_predictive()` returns uncensored demand draws per product (models.py above), which is what the decision math consumes.
3. `optimal_quantity` runs once per product against that product's price and unit cost, giving a quantity, a sellout probability and an expected leftover count per item (decision.py above).
4. `GroupContribution` pools the products: a slow item's offset shrinks toward the shared level instead of riding its own noise, which is what rescues a new item's short history (terms.py above).

For the reshape that gets from a raw itemized export to this frame, see farm-stand-export.md and `examples/export_bridge.py`.

## The mixed regime: itemized categories plus an "other" pool

Most small producers do not face a binary choice. The practical middle is to itemize the products you actually make decisions about and lump the long tail, the one-off specials and near-retirement items, into an "other" row. The default term list supports a second hierarchy for exactly this: `default_terms(with_category=True)` adds a `GroupContribution` over a `category` column alongside the product one (terms.py above).

What pooling does in this regime: the itemized products get their own quantities, thin items borrow strength, and the "other" pool gets a quantity of its own with censoring handled at the pool's boundary. What it does not rescue:

- **An unactionable quantity.** If nobody bakes "the pool", its optimal quantity is arithmetic without a decision behind it. A pool is only worth fitting if it is a real production unit.
- **Censoring inside the pool.** A sold-out item buried in "other" still reads as a normal pool day: the total-grain blindness recurs at whatever grain you stop itemizing at.
- **Incoherent decision math.** The newsvendor objective needs one price and one unit cost per unit (decision.py above). A pool of differently priced items has neither, so its quantity can be estimated but not meaningfully optimized.

## The demonstration

`examples/why_itemize.py` draws one set of demand realizations (a strong seller chronically under-prepared, a steady middle product, a new item with 14 days of history) and reads them at both grains, deterministic seed, under a minute of runtime. It shows:

- sellout visibility: 38 of 118 itemized rows sit at their cap, while the total hits its own bound on only 2 of 52 days, plus a worked example day where the total looks healthy with a sellout inside it;
- what each fit says: the itemized fit recovers per-product demand means past the loaf's cap, and the total-grain fit produces a sensible 42-unit total batch, which is then split into equal thirds because no better allocation exists without item data;
- the scored difference: against the simulated truth, the split starves the loaf (about 20 lost sales a day) and pads the cookie (about 9 wasted units a day), while the itemized plan cuts both, 172 dollars a day of expected profit versus 105.

The exact numbers belong to the simulation, not to your stand; the structural result, that the total grain never produces per-product quantities at all, holds for any data. The plan table, per product:

| Product | True mean demand | Itemized plan | Equal split of the total |
|---|---|---|---|
| Seed loaf | 34 | 36 | 14 |
| Rustic tart | 14 | 14 | 14 |
| Anise cookie | 5 | 6 | 14 |

The itemized plan tracks each product's own history, capped or not; the split gives every product a third of whatever the day-wide number turned out to be.

## Caveats

- The equal split is the least favorable honest allocation. A producer working from a remembered mix does better than equal thirds, but that mix is itemized knowledge kept outside the system, which is the point the comparison makes rather than hides.
- Pooling helps thin items but does not replace data: below a few observations per product the optimizer flags the result as prior-dominated and it should be sanity-checked against raw sales (decision.py above, where the threshold and a real oversized-order story are recorded).
- The claim that a typical export records what sold and not what was prepared is the framing premise of this case study family, and it is stated from practice rather than cited: check your own export before relying on it. If your system does record production quantities, you skip the join step entirely.
- No real sales data was used in the demonstration; all numbers are simulated.

## References

- Anupindi, R., Dada, M., Gupta, S. (1998). "Estimation of Consumer Demand with Stock-Out Based Substitution." *Marketing Science* 17(4), 406-423. https://doi.org/10.1287/mksc.17.4.406
- Kourentzes, N., Li, F., Strauss, A. K. "Unconstraining Methods in Revenue Management Systems." https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf
- Nachfrage source: models.py, terms.py and decision.py at https://github.com/3pm-baking/nachfrage/tree/main/src/nachfrage
- Sibling case studies: stockout-timing.md (censoring mechanics, sellout timing), diy-shrinkage.md (pooling by hand), farm-stand-export.md (getting the itemized frame out of an export), spiral-down.md (what re-forecasting from capped sales does over time).
