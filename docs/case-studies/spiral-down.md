# Case study: the forecast that ratchets down (spiral-down)

You keep a forecast. Each period you compare it against what actually sold and adjust. But some of what "actually
sold" is not what people wanted: it is what you chose to make available. Feeding that number back in quietly ratchets
the forecast down, while your best sellers keep running out early anyway. Revenue management calls this the
**spiral-down effect** (Cooper, Homem-de-Mello and Kleywegt 2006).

## The mechanism, in plain terms

A sellout teaches the model a false equality: demand equals supply. You sold out, so the record says demand was
exactly what you had; you bake or order less next time, sell out again a bit sooner, and the new, lower number
becomes the training data. Nothing about your customers changed; your estimate of them did.

The effect was first worked out on paper. Cooper et al. (2006) show an airline protecting seats for high-fare buyers
based on past high-fare *sales*, ignoring that cheap-fare availability suppresses those sales: protection levels,
high-fare sales, and revenue all decrease monotonically, period after period
([Operations Research 2006](https://pubsonline.informs.org/doi/10.1287/opre.1060.0304)). In the hotel version, the Royal Hotel protects ten of
thirty rooms for business travelers, the protected rooms all sell, and the ten recorded bookings become a ceiling;
re-estimating from such data means "monotonically decreasing protection levels that lead to a spiral down
phenomenon" ("Unconstraining: Is It Really Needed?": [ebrary.net](https://ebrary.net/57284/management/unconstraining_needed)).

The loop is not hypothetical. With real hotel/casino booking data, forecasters who skipped the correction ("Spiral")
never improved past about 89 percent of optimal revenue when starting low, and revenue *decreased* with every
recalculation when starting high, while corrected methods converged to nearly the perfect-information benchmark
(Queenan et al. 2007: [POMS 2007](https://journals.sagepub.com/doi/10.1111/j.1937-5956.2007.tb00292.x)).

A merchant states the folk version: "Say it sold 400 units last December. That 400 is not what people wanted, it is
what was on the shelf. Order 420 this year and it sells out on the 12th. Next year the number to beat is 420." And:
"It compounds quietly, and it does it hardest on the products that sell best, because those are the ones that run
out" (Shopify Community,
["Last December you sold out on the 10th" thread](https://community.shopify.com/t/last-december-you-sold-out-on-the-10th-what-number-are-you-ordering-from-this-year/682390)).

## Why it compounds hardest on your best products

The ratchet is selective. Products that never sell out keep generating exact, uncensored observations, while the
products that sell out most often are the ones whose every recent observation is a ceiling: the more popular the
product, the more of its history is censored, the more biased the estimate, the lower the next quantity. Revenue management sees the same gradient: the damage grows as the
demand-to-capacity ratio rises, which is why underestimating demand by 12.5 to 25 percent costs 1 to 3 percent of
revenue on high-demand flights (Guo et al. 2012, [Advances in Operations Research](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)).
Weatherford and Poelt (2002) quantify how bad naive handling gets: once 60 to 80 percent of the data is censored,
simple methods underestimate the unconstrained mean by 20 to 80 percent, while correcting properly was worth 2 to 12
percent of revenue on real airline data ([JRPM 2002](https://doi.org/10.1057/palgrave.rpm.5170027)). A ticketing study found the
same signature: the standard pickup method was biased downward by 72.5 percent of capacity early in a sale for
ticket types that went on to sell out (Michael and Tenyigwa 2026,
[Loft paper PDF](https://loft.ug/research/loft-sellout-model-paper.pdf)).

## The cheapest fixes, ranked

1. **Record the sellout time (or the out-of-stock window).** One timestamp per product per sellout day is the
   cheapest, highest-value habit: keep "a dumb note of OOS dates next to the SKU. That record is what stops the
   compounding" (Shopify Community, URL above). A sellout time converts a bound into evidence about a rate.
2. **Divide by availability, not calendar days.** Stop averaging zeros into the demand rate: "add a column for days
   in stock and divide sales by that instead of by 30"
   ([Shopify Community thread](https://community.shopify.com/t/how-are-you-guys-handling-inventory-reorders/681984/15)).
3. **Occasionally over-produce on purpose (probe days).** A model fed only ceilings can never learn what is above
   the ceiling, so deliberately supply above the forecast on a few days. This is experimental design: the EM method
   in the hotel/casino test cannot start until at least one booking curve is unconstrained, and the workaround is
   to raise protection limits step by step until one is (Queenan et al. 2007, URL above). Practitioners accept the
   waste: "I would rather eat leftovers on the heroes than keep training myself on capped numbers."
4. **Borrow uncensored shapes from sibling products and venues.** When your own history is capped, import the
   *shape* of demand from periods or products that were not. The ticketing model fits demand-curve archetypes on
   the uncensored parts of past sales and uses them to infer what censored sales would have done (Loft paper, URL
   above). The classical booking-profile method is the same idea: extend a censored total using average pickup from
   comparable periods that never closed (Guo et al. 2012, URL above).

## Where `nachfrage` addresses the mechanism structurally

The censored likelihood attacks the false equality itself. Every row is censored at the prepared quantity, so a
sellout day contributes the probability that latent demand was *at least* the amount made, not a false exact count
that equals supply:

```
demand ~ NegativeBinomial(mu, alpha)
sold   ~ Censored(demand, upper=prepared)
```

This is the Bayesian analogue of the unconstraining step the revenue management literature insists on (PyMC censored
regression example,
[truncated/censored regression](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html);
demand version: [Orduz, censored likelihood](https://juanitorduz.github.io/demand/)). Two structural details matter for the ratchet:

- **Pooled structure borrows uncensored observations.** With venues or sibling products sharing parameters, the
  uncensored days of quieter products inform the hero products' demand: pooling inside the likelihood, not by hand.
- **Probe days plug straight in.** A deliberate over-production day is just an uncensored row with a large
  `prepared` value; the same likelihood uses it with no special casing.
- The gap is recognized beyond this project: PyMC-Marketing carries an open issue for latent demand estimation from
  censored sales ([PyMC-Marketing issue #1644](https://github.com/pymc-labs/pymc-marketing/issues/1644)).

## Caveats

- The headline numbers come from revenue management (airlines, hotels) and from practitioner forums (Shopify). The
  forum numbers are self-reported with no audits; the Royal Hotel example is a teaching illustration showing the
  direction of the bias, not a realistic model.
- A censored likelihood is not a substitute for measurement. It only sees the bounds you recorded: without sellout
  times or probe days, two very different sellout days still collapse to the same likelihood contribution.
- Waiting lists and back-in-stock signups undercount demand: they skew toward your most loyal buyers, so treat the
  count as a floor, not an estimate (same Shopify thread). Over-production costs waste, which the ranking accepts.

## References

- Cooper, W. L., Homem-de-Mello, T., Kleywegt, A. J. (2006). ["Models of the Spiral-Down Effect in Revenue
  Management," *Operations Research* 54(5)](https://pubsonline.informs.org/doi/10.1287/opre.1060.0304)
- Queenan, C. C., Ferguson, M., Higbie, J., Kapoor, R. (2007). ["A Comparison of Unconstraining Methods to Improve
  Revenue Management Systems," *Production and Operations Management* 16(5)](https://journals.sagepub.com/doi/10.1111/j.1937-5956.2007.tb00292.x)
- Weatherford, L. R., Poelt, S. (2002). ["Better unconstraining of airline demand data in revenue management
  systems," *Journal of Revenue and Pricing Management* 1(3), 234-254](https://doi.org/10.1057/palgrave.rpm.5170027)
- Guo, P., et al. (2012). ["Unconstraining Methods in Revenue Management Systems: Research Overview and Prospects,"
  *Advances in Operations Research*](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)
- Michael, T., Tenyigwa, R. (2026). ["Forecasting sell-outs in advance ticket sales with a Bayesian mixture model."
  Loft Technologies](https://loft.ug/research/loft-sellout-model-paper.pdf)
- Shopify Community (2026). ["Last December you sold out on the 10th. What number are you ordering from this year?"](https://community.shopify.com/t/last-december-you-sold-out-on-the-10th-what-number-are-you-ordering-from-this-year/682390)
- Shopify Community (2026). ["How are you guys handling inventory reorders?"](https://community.shopify.com/t/how-are-you-guys-handling-inventory-reorders/681984/15)
- ["Unconstraining: Is It Really Needed?" (Royal Hotel example)](https://ebrary.net/57284/management/unconstraining_needed)
- PyMC, ["Bayesian regression with truncated or censored data"
  (censored regression example)](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-truncated-censored-regression.html)
- Orduz, J. ["Censored Likelihood Demand Forecasting."](https://juanitorduz.github.io/demand/)
- PyMC-Marketing issue #1644: [latent demand estimation](https://github.com/pymc-labs/pymc-marketing/issues/1644)
