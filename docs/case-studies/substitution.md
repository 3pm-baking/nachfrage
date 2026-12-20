# Case study: where does the demand go? Substitution and recapture

A multi-product owner (a menu, a product line, a stall with several items) has a problem the
single-product producer does not: when product A sells out, its demand does not vanish.
Customers who wanted A either **recapture**, meaning they buy some other product you carry,
or **spill**, meaning they leave without buying. A sale of B on a day A was out looks
identical to a sale of B on any other day, so the record cannot tell you which happened.

This case study explains why censored demand estimation has to think about both destinations,
what the evidence says customers actually do, and how that maps onto `nachfrage`. The
single-product censoring problem and the sellout-time fix are covered in
[stockout-timing.md](stockout-timing.md).

## The problem: censored demand has two destinations

The plain censored model treats each product independently: a sellout row on A says "demand
for A was at least `prepared`" and nothing else. But in a menu setting the sellout also
perturbs every other product:

1. **Recapture inflates the substitute.** Customers who wanted A buy B instead, so B's
   recorded sales that day exceed B's free demand. A per-product model credits the bump to
   B's popularity and bakes it into B's forecast; next time both are stocked, B misses.
2. **Spill shrinks the household.** Customers who leave carry demand out the door. If B
   absorbed some of A's demand, A's true lost demand is hidden twice: by A's censoring bound
   and by B's inflated count.

This is the setting Vulcano, Van Ryzin and Ratliff formalize: sales data where products stock
out, and the seller must split observed sales into *primary* demand versus substituted and
lost demand ([Vulcano, Van Ryzin and Ratliff 2012](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1923711)). Their method pairs
a multinomial logit choice model with a non-homogeneous Poisson arrival process and recovers
the split with expectation-maximization, treating observed sales as an incomplete observation
of primary demand. The data requirement is modest: sales, availability per period, and one
aggregate market share estimate.

## The evidence: substitution is the norm, not the exception

- **Retail lost sales are much larger than the inventory record admits.** Steeneck,
  Eng-Larsson and Jauffred analyze a major U.S. retailer where trusting the inventory record
  as the availability signal yields estimated lost sales of 0.2%, while a model handling
  substitutable products and uncertain on-shelf availability finds about 3.0%
  ([M&SOM 2021](https://dl.acm.org/doi/abs/10.1287/msom.2021.1015)). Their estimator needs only sales, a
  market share estimate, and an overall availability estimate, not per-SKU shelf audits.
- **Even a rough availability signal prevents systematic under-forecasting.** Mersereau shows
  that ignoring inventory record inaccuracy under censored observations biases demand
  estimates systematically downward, and a simple heuristic built on a single error statistic
  sharply reduces that bias ([M&SOM 2015](https://ideas.repec.org/a/inm/ormsom/v17y2015i3p335-349.html)).
  You do not need perfect shelf audits; you need *some* honest availability signal.
- **The bike-share analog makes substitution visible.** When a rider's first-choice station
  is empty, they walk to a nearby station with bikes or give up. Goh, Yan and Jaillet model
  this with a consideration radius: riders substitute by proximity, and accounting for that
  substitution substantially improves demand estimates versus ignoring it
  ([SSRN working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3311371), published as Xu, Yan, Goh and
  Jaillet, [M&SOM 2023](https://pubsonline.informs.org/doi/abs/10.1287/msom.2023.0306)). A nearby station
  under another name is a different product; a muffin next to a sold-out rye roll is similar.
- **Substitution is measurable at single-category scale.** Musalem, Olivares, Bradlow,
  Terwiesch and Corsten estimate demand and substitution in one shampoo category using 291
  recorded zero-inventory days ([Musalem et al. 2010 PDF](https://www.dii.uchile.cl/~amusalem/OOS%20paper%202010.pdf)).

## What this means for a small multi-product owner

The failure mode is quiet and self-reinforcing: a sellout on A inflates B's sales, a naive
per-product forecast credits B's popularity, you bake more of B and less of A, and both
products miss. Remedies, cheapest first:

1. **Record availability moments, not just sales.** A start-of-day, end-of-day, or
   per-service flag of "we are out of X" is cheap censoring information. The shampoo study
   worked from 291 such recorded days ([Musalem et al. 2010 PDF](https://www.dii.uchile.cl/~amusalem/OOS%20paper%202010.pdf)), and Mersereau's result says
   an imperfect signal already removes most of the bias
   ([M&SOM 2015](https://ideas.repec.org/a/inm/ormsom/v17y2015i3p335-349.html)).
2. **Track what sellout-day customers bought instead.** A simple tally: "A was out from hour
   2; customers who asked for it bought B (3), C (1), or left (2)." That is a
   spreadsheet-scale estimate of recapture and spill, the same quantities the choice models
   recover formally ([Vulcano, Van Ryzin and Ratliff 2012](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1923711)).
3. **Do not read B's bump as B's popularity.** Any day another product was out is a
   contaminated observation for B's uncensored demand. At minimum, note which other products
   were out alongside each row, so a later model can condition on it.
4. **Spill is not recoverable from sales alone.** Waiting lists, "did you find everything"
   asks, or a crowd-count denominator turn walk-aways into estimable data. Without one,
   treat the censored bound on A as a floor.

## Where `nachfrage` sits today

`nachfrage` fits per-product hierarchical censored NegativeBinomial models with a shared
intercept and per-product offsets ([the nachfrage repo](https://github.com/3pm-baking/nachfrage)). The hierarchy
shares strength across products, but the likelihood does not move demand between them: a
censored row on A contributes nothing to B's `mu`, and B's sellout-day bump is treated as
free B demand. Cross-substitution is a known, tractable extension: the EM pattern that
recovers primary demand in the substitutable-products literature
([Vulcano, Van Ryzin and Ratliff 2012](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1923711)), and diffusion-aware censored
likelihoods that pass unsatisfied demand between similar products through a graph
([arXiv:2501.12354](https://arxiv.org/abs/2501.12354)), are candidate templates.

We start without it deliberately. Cross-substitution needs availability flags and a rough
substitute-adjacency as data, and the single-product censored fix is the larger share of the bias at small scale. Record the inputs now; the model can absorb them later.

## Caveats

- The published bike-share paper is paywalled; the substitution behavior and proximity
  structure are stated in the open working paper, and the error-reduction and ridership
  numbers are from the authors' reported experiments
  ([SSRN working paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3311371)).
- The substitutable-products EM method assumes the seller knows an aggregate market share
  ([Vulcano, Van Ryzin and Ratliff 2012](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1923711)); a small owner usually does
  not. The spreadsheet-scale tally is the honest substitute until a comparable anchor exists.
- Substitution is asymmetric: B may absorb A's demand but not the reverse, and where
  recapture lands depends on menu proximity, not name similarity. Tally what happened
  rather than guessing adjacency from category labels.

## References

- Vulcano, Van Ryzin, Ratliff (2012), ["Estimating Primary Demand for Substitutable Products
  from Sales Transaction Data," *Operations Research* 60(2)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1923711)
- Steeneck, Eng-Larsson, Jauffred (2022), ["Estimating Lost Sales for Substitutable Products
  with Uncertain On-Shelf Availability," *M&SOM* 24(3)](https://dl.acm.org/doi/abs/10.1287/msom.2021.1015)
- Xu, Yan, Goh, Jaillet (2025), ["A Locational Demand Model for Bike-Sharing," *M&SOM*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3311371)
- Mersereau (2015), ["Demand Estimation from Censored Observations with Inventory Record
  Inaccuracy," *M&SOM* 17(3)](https://ideas.repec.org/a/inm/ormsom/v17y2015i3p335-349.html)
- Musalem, Olivares, Bradlow, Terwiesch, Corsten (2010), ["Structural Estimation of the
  Effect of Out-of-Stocks," *Management Science* 56(7)](https://pubsonline.informs.org/doi/10.1287/mnsc.1100.1170)
- [Diffusion-aware censored demand models](https://arxiv.org/abs/2501.12354)
