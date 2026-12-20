# Case study: how much to bake, shop by shop

A food producer with two or more locations has the same problem as a single-venue seller: the best products sell out, so the till records the batch size, not the demand, and every forecast trained on those totals drifts down. With multiple locations there is a second problem stacked on top: the venues have very different traffic, and the quiet ones have almost no usable history. This case study covers the spreadsheet-scale recipe (record when each product sold out per venue, inflate those days with an intraday profile, cap the correction, sanity check it), how pooling across venues fixes thin history, and where a tool like `nachfrage` fits. The single-venue mechanics of censored demand are covered in the stock-out timing case study.

## The problem: sold-out days bias every location at once

A model asked to reproduce sales reproduces the shelf. FreshRetailNet-50K, a public dataset of hourly sales at 898 fresh-food sites with every out-of-stock hour flagged, shows store-hours out of stock climbing through the day to about 26% by 8pm, and forecasts trained on sales under-predict demand most of all in the fresh categories that sell out most ([Wang et al. 2025](https://arxiv.org/abs/2505.16319)). The bias compounds operationally: a study of automated supermarket replenishment found managers cut the proposed order after a stock-out more often than they raised it, which makes the next stock-out more likely ([Ozdemir and Tenhiala, M&SOM](https://doi.org/10.1287/msom.2023.0426)). Revenue management names the same loop spiral-down: feeding constrained data back into a forecaster systematically underestimates demand ([Guo et al. 2012](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)).

## The mechanic: sellout time, an intraday profile, a cap

The most complete small-producer recipe is marql's method for bakeries that supply their own shops ([marql](https://marql.one/blog/how-much-to-bake)). The unit of analysis is one product, one shop, one weekday; the one extra field to record is the time of the last sale of each product each day, which a POS export with sale timestamps already carries. Then:

1. Build the intraday sales profile for the product from the days it did NOT sell out: what share of a normal day's sales of that line is done by each hour. Build it per kind of line (morning pastry, bread, lunch rolls), not shop-wide.
2. On a sold-out day, inflate: if a shop usually sells 62% of its Saturday croissants by 11:00 and the 24 on hand were gone at 11:00, the day wanted about 24 / 0.62, roughly 39.
3. Cap the correction at double what sold. A line gone by nine in the morning has too little of the day behind it to extrapolate from.
4. Sanity check the category: some of the added demand was never lost, because a customer who finds croissants gone takes a pain au chocolat instead. Substitution within a category is modeled explicitly in a large German bakery chain study ([Muller et al., EJOR](https://doi.org/10.1016/j.ejor.2025.12.034)), so corrected totals for a whole category should not exceed what the shop's busiest days ever sold.

The same arithmetic appears in baikely's bakery production guide: 176 croissants gone at 1:15pm where a normal Saturday has 70% sold by then implies about 176 / 0.70, roughly 250, and they too say to treat an early-sellout correction as an upper bound rather than a target ([baikely](https://baikely.com/en/blog/bakery-production-planning)). The research result behind the timestamp is Jain, Rudi and Wang (2015): recording the time of the stock-out recovers almost all the demand information the censoring bound destroys ([Operations Research 2015](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)).

## Pooling across venues with unequal traffic

Two different things get pooled, and they should not be confused:

- The level stays per venue. A shop near the station sells its croissants by nine while another sells them all day; a total across shops hides exactly that ([marql](https://marql.one/blog/how-much-to-bake)).
- The shape gets pooled. The intraday profile and the weekday multiplier can be borrowed from venues or lines with more data. marql's rule for a line selling in single figures on four Saturdays: use the line's average over all days times how much busier that weekday is for its whole category. Saturday's pattern for all pastry is a steadier guide to Saturday's pain aux raisins than four Saturdays of pain aux raisins alone.

This is the airline revenue management "booking profile" idea transplanted: assume the shape of demand arrival is stable and independent of the level, fit the shape on unconstrained periods, and use it to inflate constrained ones (Wickham's Booking Profile method, surveyed in [Guo et al. 2012](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)). Kourentzes, Li and Strauss make the same point about aggregation: pooling without keeping the timing loses where the constraint bit, and their methods estimate the demand curve from unconstrained periods and extrapolate over constrained ones ([White Rose working paper](https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf)). A forecasting study at Icelandair Hotels compares unconstraining methods for room allocation and implements the Booking Profile method as the most applicable ([Skemman MSc thesis](https://skemman.is/bitstream/1946/28751/1/MSC-Helgi_%C3%9E%C3%B3r_Gu%C3%B0j%C3%B3nsson-2017.pdf)). The measured payoff of unconstraining in airline RM is real but modest: revenue impact up to 3.5% in Skwarek's two-airline test, 2 to 12% with data from a major US airline (both cited in Guo et al. 2012, URL above).

Cross-venue structure is not optional either: retail censored-demand work on Walmart data (45 stores) notes that one censored observation per store is only solvable because of the cross-store structure ([Amjad and Shah 2017](https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/)).

For history too thin to pool sideways, Instacart's rule is to pool outward until there is enough data. Their hierarchical G-T-R availability model has General patterns over 7 to 180 days, Trending deviations over 0.5 to 30 days, and Real-Time corrections only where observations are recent; for rare items with sparse local data they widen to national trends to get a solid sample size ([Instacart engineering blog](https://www.instacart.com/company/how-its-made/how-instacart-modernized-the-prediction-of-real-time-availability-for-hundreds-of-millions-of-items-while-saving-costs)). Scaled to a two-shop bakery: start at product by shop by weekday, and when that cell is thin, borrow the shape from the product's other venues before widening to the category.

The strongest production evidence for the whole pipeline is a German bakery chain with 40 points of sale: after algorithm-based reconstructing and cleaning of the censored sales data, two data-driven newsvendor approaches beat human planners with cost savings up to 30% ([Seubert, Stein, Taigel and Winkelmann, AMCIS 2020](https://aisel.aisnet.org/amcis2020/data_science_analytics_for_decision_support/data_science_analytics_for_decision_support/37/)).

## Worked example (invented numbers)

One product, two venues, the last four Saturdays. The intraday profile is pooled across uncensored Saturdays at both venues: 62% of a normal Saturday's sales of this line happen by 11:00.

| Venue | Sold | Sellout | Correction | Cap (2x sold) | Corrected |
|---|---|---|---|---|---|
| A, market square | 31 | no | none | n/a | 31 |
| A, market square | 34 | no | none | n/a | 34 |
| A, market square | 24 | gone 11:00 | 24 / 0.62 = 38.7 | 48 | 39 |
| A, market square | 36 | no | none | n/a | 36 |
| B, side street | 9 | no | none | n/a | 9 |
| B, side street | 6 | gone 11:00 | 6 / 0.62 = 9.7 | 12 | 10 |
| B, side street | 11 | no | none | n/a | 11 |
| B, side street | 8 | no | none | n/a | 8 |

Corrected averages: venue A about 35, venue B about 9.5. The levels stay venue-specific; B is roughly a quarter of A and that is real traffic difference, not something to pool away. Only the 62% profile was pooled, since venue B alone has too few uncensored Saturdays to build one.

Turn the average into a bake quantity with the newsvendor rule: the share of days to cover in full equals the missed-sale cost divided by the sum of both costs ([marql](https://marql.one/blog/how-much-to-bake); the data-driven censored newsvendor formalization is [Hssaine and Sinclair](https://arxiv.org/abs/2412.01763)). At a $5 price with $1.50 of ingredients and packaging and nothing earned back on a leftover, that is 3.50 / 5.00 = 70%. Venue A's corrected Saturdays spread 31 to 39, so bake about 39, not 35. Venue B's spread 8 to 11, so bake about 11. Sanity check: A's corrected totals across the whole pastry category stay under the shop's record Saturday, and any deliberate early-sellout days are planning choices, not observations to learn from.

## Where a tool like `nachfrage` fits

The recipe above is the spreadsheet rung; it is static and it carries no uncertainty. `nachfrage` automates the same corrections: demand modeled as latent with the observation censored at the quantity prepared, per-group terms for venue pooling, an exposure offset for effective windows, and a decision layer that turns the posterior predictive into a newsvendor quantity. Worked PyMC examples of the two halves exist: censored-likelihood demand forecasting ([Orduz](https://juanitorduz.github.io/demand/)) and forecast-to-decision, posterior draws to order plans ([Orduz](https://juanitorduz.github.io/forecast_to_decision/)), plus censored demand under extreme stockouts ([Caron](https://kylejcaron.github.io/posts/censored_demand/2024-02-06-censored-demand.html)). That the gap is recognized infrastructure-level, not idiosyncratic, is visible in PyMC-Marketing's open issue on latent demand estimation ([PyMC-Marketing issue #1644](https://github.com/pymc-labs/pymc-marketing/issues/1644)).

Honest limits: the sellout-time habit is the prerequisite, and converting a sellout time into an effective window inside the likelihood mixes it with the censoring bound, a composition nachfrage's exposure example flags as unstable pending follow-up. Until that is resolved, record sellout times as data; the spreadsheet correction above does not wait on the model.

## Caveats

- marql, baikely and Instacart numbers are self-reported practitioner evidence without audits; treat them as field notes, not production-grade results. The AMCIS 2020 and FreshRetailNet results are peer-reviewed or public-dataset based and are the load-bearing citations.
- The 2x cap is a practitioner default, not a theorem. The purpose is to stop an early sellout from extrapolating a whole day out of one thin hour.
- Substitution means part of any correction is recaptured sales of sibling products, which is why the category-level sanity check matters.
- When judging a change, do not score it only on days that did not sell out; those are the quiet days and they flatter any change that bakes less. Score every like weekday, counting corrected demand on sold-out days.
- Complete pooling across venues is as wrong as none: it biases toward the average venue and erases real traffic differences.

## References

- marql, ["How Much to Bake Each Day" (2026)](https://marql.one/blog/how-much-to-bake) and ["Empty-Shelf Days Are Not Zero Demand" (2026)](https://marql.one/blog/censored-demand)
- baikely, ["Bakery Production Planning: How Much to Bake"](https://baikely.com/en/blog/bakery-production-planning)
- Wang, Y., et al. (2025). [FreshRetailNet-50K](https://arxiv.org/abs/2505.16319)
- Ozdemir, B., Tenhiala, A. (2026). [Discretion in automated supermarket replenishment](https://doi.org/10.1287/msom.2023.0426)
- Guo, P., et al. (2012). [Unconstraining Methods in Revenue Management Systems](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)
- Muller, J., et al. (2026). [Data-driven inventory management under customer substitution (German bakery chain)](https://doi.org/10.1016/j.ejor.2025.12.034)
- Jain, S., Rudi, N., Wang, T. (2015). [Stock-Out Timing Is (Almost) All You Need](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)
- Kourentzes, N., Li, D., Strauss, A. [Unconstraining methods under small demand](https://eprints.whiterose.ac.uk/id/eprint/124040/2/unconstraining_methods_revenue_FINAL.pdf)
- Gudjonsson, H. T. (2017). [Demand forecasting and room allocation at Icelandair Hotels](https://skemman.is/bitstream/1946/28751/1/MSC-Helgi_%C3%9E%C3%B3r_Gu%C3%B0j%C3%B3nsson-2017.pdf)
- [Retail censored demand estimation (Walmart, 45 stores)](https://devavrat.mit.edu/publication/censored-demand-estimation-in-retail/)
- Instacart engineering, [hierarchical G-T-R availability model](https://www.instacart.com/company/how-its-made/how-instacart-modernized-the-prediction-of-real-time-availability-for-hundreds-of-millions-of-items-while-saving-costs)
- Seubert, F., Stein, N., Taigel, F., Winkelmann, A. (2020). [Making the Newsvendor Smart (AMCIS 2020, bakery chain, 40 POS)](https://aisel.aisnet.org/amcis2020/data_science_analytics_for_decision_support/data_science_analytics_for_decision_support/37/)
- Hssaine, C., Sinclair, S. R. (2026). [The data-driven censored newsvendor problem](https://arxiv.org/abs/2412.01763)
- Orduz, J. [Censored-likelihood demand forecasting](https://juanitorduz.github.io/demand/) and [forecast-to-decision](https://juanitorduz.github.io/forecast_to_decision/)
- Caron, K. [Censored demand under extreme stockouts](https://kylejcaron.github.io/posts/censored_demand/2024-02-06-censored-demand.html)
- PyMC-Marketing issue #1644, [latent demand estimation](https://github.com/pymc-labs/pymc-marketing/issues/1644)
