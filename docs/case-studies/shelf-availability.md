# Case study: divide by availability, not calendar days

A small retailer or wholesaler pulls the sales report, computes "units per week", and the number looks flat year over year. The shop is not flat; the record is. For part of every window the product was not purchasable at all, and the sales record never says which part. Every rate computed from that record, the per-day demand rate, the reorder point, the forecast, inherits the gaps as if the gaps were demand. This case study covers the one-line correction, the record inaccuracy problem hiding behind it, and the cheap data habits that make the problem visible.

## The problem: two different numbers got merged

Every "sales per day" figure divides units sold by calendar days. That is only correct if the product was purchasable on every one of those days. When it was not, the divisor silently includes the days the shelf was empty, and real demand is reported as a lower rate than it was. From the transaction system's point of view, an empty shelf looks exactly like a slow product.

A practitioner guide states the fix in plain terms: the days that count are the days the SKU was actually available to sell, and dividing by those rather than by every calendar day is what stops a sell-out period from dragging the rate down ([Monocle, calculating slow-moving inventory](https://monocleapp.co/blog/how-to-calculate-slow-moving-inventory)). The same guide makes the point by example: dividing by 365 calendar days instead of 305 in-stock days understates daily demand.

## The one-line fix: divide by in-stock days

The correction, in the form recorded in a practitioner sweep of small business tooling (SteadyShelf):

> 140 units sold over a 28-day window in which the product was in stock for 20 days. Divide by availability, not the calendar: 140 / 20 = 7 per day. The naive rate, 140 / 28 = 5 per day, understates demand by 40%.

That is the whole idea. The denominator should be the number of days the product could actually sell, and the rest of the planning follows from getting that one number right.

## Record inaccuracy is the hidden second problem

The in-stock-days fix assumes you know which days the product was available. Often you do not: the inventory record says stock is on the shelf when it is not, and vice versa. This is inventory record inaccuracy, and it quietly corrupts the denominator.

Steeneck, Eng-Larsson and Jauffred estimate lost sales for substitutable products at a major U.S. retailer with a partially hidden Markov model of on-shelf availability. For the category studied, their procedure finds lost sales of around 3.0% of demand, compared with 0.2% when the inventory record is trusted as the availability signal ([M&SOM 2021](https://doi.org/10.1287/msom.2021.1015)). That 15x gap is the invisible stock-gap problem in one number: a retailer trusting its own records concludes the category loses almost nothing to stockouts.

Mersereau (2015) studies demand estimation from censored observations when the inventory record is inaccurate, and the direction of the damage matters: ignoring the record inaccuracy biases demand estimates downward ([M&SOM 2015](https://doi.org/10.1287/msom.2015.0520)). The errors are not neutral noise. A wrong record underestimates demand, you order less, more days end unavailable, and the next estimate goes down again. Even a rough availability flag is enough to prevent that under-forecasting.

## Cheap data practices that fix it

You do not need sensors or continuous inventory feeds. The research record shows how little data is enough:

- **Periodic availability snapshots.** Conlon and Mortimer (2013) use a wireless inventory system on vending machines that tracked product availability every four hours. Availability becomes observed rather than assumed, which turns censoring into identification and lets the corrected model measure stock-out impacts on profitability ([AEJ: Micro 2013](https://www.aeaweb.org/articles?id=10.1257/mic.5.4.1)).
- **Partial availability information suffices.** Musalem, Olivares, Bradlow, Terwiesch and Corsten (2010) estimate demand with out-of-stocks from store-level sales and only partial information on product availability ([Management Science 2010](https://ideas.repec.org/a/inm/ormnsc/v56y2010i7p1180-1197.html)). Bracketing snapshots, not continuous observation, are the requirement.
- **The smallest useful schema: one flag per day per product.** "Was it available at open? Was it available at close?" Two booleans separate full days, partial days, and days the shelf was empty from open, which is all the divide-by-availability arithmetic needs. Start and end of day counts are enough; the vending machine and shampoo results say so from both directions.
- **The industrial version is availability prediction.** Instacart predicts the real-time availability of 200 million grocery items, because whether an item is purchasable drives search, substitution, and every downstream demand estimate ([Instacart engineering blog](https://tech.instacart.com/predicting-real-time-availability-of-200-million-grocery-items-in-us-canada-stores-61f43a16eafe)).

## What if you have no availability data at all

Amjad and Shah estimate true demand from a single noisy, potentially censored observation per store per time period, with no per-store availability signal, using retail data from Walmart. The trick is structure across stores: a matrix completion view of the stores x time table makes the estimator consistent as the number of store locations and time periods grows ([Amjad and Shah 2017](https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/)). The lesson for a small operator: if one location's record cannot separate stockout from demand, pooling across locations can, at least for average demand. A wholesaler with many customer accounts sits on exactly this kind of table.

## Folk versions

Small business practitioners reinvent this continuously, and their versions are worth borrowing:

- **Sell-through on in-stock days, plans on the full window.** Shopify merchants compute the daily rate only on days the product was in stock, then multiply by the full window when planning. Divide by availability first, never by the calendar first.
- **The cliff vs taper test.** Sales that hold a steady rate and then drop abruptly to zero look like a stockout; sales that taper gradually over days look like cooling demand. Same flat average on the report, two very different products and two very different reorder decisions. The shape of the sales series around the gap is the diagnostic.
- **A waitlist is a floor, not an estimate.** Preorders and waitlists are evidence of at least that much unmet demand; they do not bound total demand, which keeps growing past the list.

## Mapping to `nachfrage`

In `nachfrage`, a censored row is already an availability statement. `sold` censored at `prepared` says the product stopped being purchasable at the bound, which is exactly the information an availability flag carries. The censoring bound IS the availability flag; the point is to record it at the time rather than infer it later from a record that no longer contains it.

| What to record | What it gives the model |
|---|---|
| Sold-out (or stocked-out) flag per product per day | The availability denominator, and the censoring bound |
| Time of sellout (coarse is fine) | An effective window instead of a flat bound (see stockout-timing case study) |
| Start/end-of-day availability snapshots | Partial availability information, the level published methods require |
| Uncensored ordinary days | The anchor rows that calibrate the rate |

Two neighboring threads: the fresh retail stockouts example models availability as an explicit factor alongside the forecast rather than inside a censored likelihood ([Orduz, fresh retail stockouts](https://juanitorduz.github.io/fresh_retail_stockout/)), and latent-demand machinery is a recognized gap in the PyMC ecosystem ([PyMC-Marketing issue #1644](https://github.com/pymc-labs/pymc-marketing/issues/1644)).

## Caveats

- The SteadyShelf figure and the Shopify folk methods are practitioner evidence from a research sweep, self-reported and unaudited. The arithmetic is trivial and safe; treat the surrounding anecdotes as directional, not production-grade.
- The 3.0% vs 0.2% result is a category-level estimate at one U.S. retailer under an assumed model. It demonstrates the size of the gap record inaccuracy can create, not a universal ratio.
- Availability flags can still understate demand. An empty shelf does not mean zero demand; it often means demand moved to a substitute. The retail papers above model substitution; a plain availability-flag rate does not. Flagging availability removes the biggest downward bias, not every bias.
- The cross-store pooling result is asymptotic: consistency requires many locations and periods. A single-location operator should read it as a reason to pool with comparable accounts or venues, not as a small-sample guarantee.

## References

- Steeneck, D., Eng-Larsson, F., Jauffred, F. (2021). ["Estimating Lost Sales for Substitutable Products with Uncertain On-Shelf Availability."](https://doi.org/10.1287/msom.2021.1015) *Manufacturing & Service Operations Management*.
- Mersereau, A. J. (2015). ["Demand Estimation from Censored Observations with Inventory Record Inaccuracy."](https://doi.org/10.1287/msom.2015.0520) *Manufacturing & Service Operations Management* 17(3), 335-349.
- Conlon, C. T., Mortimer, J. H. (2013). ["Demand Estimation under Incomplete Product Availability."](https://www.aeaweb.org/articles?id=10.1257/mic.5.4.1) *American Economic Journal: Microeconomics* 5(4), 1-30.
- Musalem, A., Olivares, M., Bradlow, E. T., Terwiesch, C., Corsten, D. (2010). ["Structural Estimation of the Effect of Out-of-Stocks."](https://ideas.repec.org/a/inm/ormnsc/v56y2010i7p1180-1197.html) *Management Science* 56(7), 1180-1197.
- Amjad, M. J., Shah, D. (2017). ["Censored Demand Estimation in Retail."](https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/)
- Instacart Engineering (2018). ["Predicting the real-time availability of 200 million grocery items in US & Canada stores."](https://tech.instacart.com/predicting-real-time-availability-of-200-million-grocery-items-in-us-canada-stores-61f43a16eafe)
- Orduz, J. ["Fresh Retail Stockouts."](https://juanitorduz.github.io/fresh_retail_stockout/)
- PyMC-Marketing issue #1644, ["Add latent demand estimation functionality."](https://github.com/pymc-labs/pymc-marketing/issues/1644)
- Practitioner guide on in-stock-day denominators: [Monocle, "How to Calculate Slow-Moving Inventory"](https://monocleapp.co/blog/how-to-calculate-slow-moving-inventory)
