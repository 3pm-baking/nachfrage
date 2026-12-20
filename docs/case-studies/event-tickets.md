# Case study: capacity-censored demand for events and venues

An event organizer, venue operator, or market-day vendor knows the pattern:
the days you would most like to learn from are the days that sold out, and
the record says only "full". Event ticketing research states it directly:
"the central difficulty in forecasting sell-outs is censoring: the sales
that matter most record their capacity, not their demand"
([LOFT, 2026](https://loft.ug/research-sellout-model)). This is the events
sibling of the stock-out timing study: the bound is the seat count or
prepared quantity; the fix is modeling the arrival process.

## The problem: your best days teach your model the wrong lesson

Demand that exceeds capacity is invisible: sales stop at the bound and
everything after is unrecorded. The pickup method of revenue management is
"biased downward by the capacity limits of the past sales from which they
are derived", with early-window forecasts as much as minus 72.5% of
capacity in bias terms ([LOFT,
2026](https://loft.ug/research-sellout-model)). The result is a loop:
underestimate, size the next allocation to the underestimate, sell out
again, re-estimate the same low number. When 60 to 80 percent of data is
censored, naive methods understate demand by 20 to 80 percent
([Guo et al., 2012](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910);
[Weatherford and Pölt, 2002](https://link.springer.com/article/10.1057/palgrave.rpm.5170027)).

## Model the arrival process, not the totals

The LOFT model attacks censoring directly: it models how demand *arrives*
over the sale window as launch, deadline, and door components on a
purchasing-weighted clock, and Bayesian inference over archetypes turns a
censored total into an estimate of that process. Out of sample, the
sell-out probability reaches an AUC of 0.92 at 10 percent of capacity
sold. Demand scales with capacity as roughly capacity to the power 0.50:
twice the allocation draws about 1.4 times the buyers
([LOFT, 2026](https://loft.ug/research-sellout-model)).

## Segmentation survives censoring, if the estimator handles it

The Perm Opera and Ballet Theatre study covers four seasons of ticket sales
at seating-area and performance level, where observed demand is limited by
house capacity. Extending regression trees and bagging to censored data,
the combined estimator beats models that handle only censoring or only
heterogeneity, and it identifies segments with different willingness to pay
for price setting ([Ozhegov and Ozhegova,
2020](https://onlinelibrary.wiley.com/doi/10.1002/for.2643)). Put censoring
inside the estimator and segmentation survives.

## Borrow uncensored shapes to inflate censored totals

Booking curves are the workhorse of revenue management: the multiplicative
booking profile method assumes the *shape* of the curve is independent of
the demand level, and replays the percentage buildup observed on uncensored
journeys onto censored ones to estimate uncensored demand
([Guo et al., 2012](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910);
[method review](https://strathprints.strath.ac.uk/70560/1/EJOR_2019_final.pdf)).
The corpus behind this case study records an Icelandair application of
borrowing uncensored booking-curve shapes to inflate censored weeks, worth
a reported +7.4% in revenue (practitioner-reported; see Caveats). For a
venue operator: uncensored weeks teach the *curve*, censored weeks the
*level*; the curve scales the level up to demand.

## Different venues censor differently

The dynamic pricing literature motivates censored-demand learning with a
touring company that plays venues of different capacities across cities:
each stop censors at its own bound, and the optimal price differs by venue
because the demand curve and the capacity interact ([Xu et al.,
2025](https://arxiv.org/html/2502.06168v1)). Practitioners hit the same
wall: the Stonemaier Wyrmspan post-mortem describes an upgrade pack with
10,000 webstore units, enough in Europe but sold out in the US, Canada,
and Australia, the per-region history flagged as the input that will
change future forecasts
([Stonemaier, 2024](https://stonemaiergames.com/solving-the-mystery-of-forecasting-and-gauging-demand/)).

## A practical pattern for a venue owner

1. **Record the bound and the clock**: capacity and the sell-out time (or
   "did not sell out") next to total sales, for every event.
2. **Model the rate of ticket sales over time on uncensored days**: fit the
   buildup curve only on days that never hit capacity.
3. **Use that curve to inflate censored days**: scale the uncensored shape
   to each censored day. An estimate, not an observation.
4. **Price against the corrected distribution**: demand grows sublinearly
   with capacity (roughly the square root, per LOFT).
5. **Expect censoring to differ by venue or region**: pool across venues
   only after accounting for each one's bound.

## Mapping to `nachfrage`

| Events concept | nachfrage concept |
|---|---|
| Sales window from on-sale to event | `ExposureOffset`: `mu_sold = mu_rate * exposure` |
| Sell-out time | effective window: `exposure = sellout_time / reference_hours` |
| Capacity bound | `sold` censored at `prepared` (default) |
| Latent arrival rate | `mu` under the `exp` link |
| Pricing against corrected demand | `nachfrage.decision.optimal_quantity` on the uncensored posterior predictive |

Market day is the sales window, sell-out time the censoring clock,
prepared quantity the capacity bound; `ExposureOffset` models demand
accumulating over the window rather than a lump sum.

## Caveats

- The minus 72.5% pickup bias and the 0.50 capacity exponent come from one
  mobile-ticketing market; the LOFT authors flag both as possibly
  different elsewhere ([LOFT, 2026](https://loft.ug/research-sellout-model)).
- The Icelandair +7.4% figure comes from the corpus note dated 2026-12-19;
  the primary study could not be located at writing time. Directional only.
  The Stonemaier numbers are likewise self-reported, no audit.
- A sold-out record still carries real information: change what likelihood it contributes, and keep uncensored days in the sample.

## References

- Tendo, M., Tenyigwa, R. (2026). ["Forecasting Sell-outs in Advance Ticket Sales with a Bayesian Mixture Model."](https://loft.ug/research-sellout-model) Loft Technologies ([PDF](https://loft.ug/research/loft-sellout-model-paper.pdf))
- Ozhegov, E. M., Ozhegova, A. (2020). ["Regression tree model for prediction of demand with heterogeneity and censorship."](https://onlinelibrary.wiley.com/doi/10.1002/for.2643) *Journal of Forecasting* 39(3), 489-500 ([working paper](https://wp.hse.ru/data/2017/09/14/1173350151/174EC2017.pdf))
- Guo, P., et al. (2012). ["Unconstraining Methods in Revenue Management Systems."](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910) *Advances in Operations Research*.
- Weatherford, L. R., Pölt, S. (2002). ["Better unconstraining of airline demand data in revenue management systems."](https://link.springer.com/article/10.1057/palgrave.rpm.5170027) *Journal of Revenue and Pricing Management* 1, 234-254.
- Xu, J., Wang, Y., Chen, X., Wang, Y.-X. (2025). ["Dynamic Pricing with Adversarially-Censored Demands."](https://arxiv.org/html/2502.06168v1) arXiv:2502.06168.
- Stonemaier Games (2024). ["Solving the Mystery of Forecasting and Gauging Demand."](https://stonemaiergames.com/solving-the-mystery-of-forecasting-and-gauging-demand/)
- Li, Z., et al. (2019). ["Passenger Demand Forecasting in Scheduled Transportation."](https://strathprints.strath.ac.uk/70560/1/EJOR_2019_final.pdf) *EJOR* (booking profile method review).
