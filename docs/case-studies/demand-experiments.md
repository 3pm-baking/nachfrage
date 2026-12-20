# Case study: designing your own censored observations

A maker running limited drops records only the bound they chose, not the demand they faced:
sales stop where supply stops. That bound is a decision, so make it on purpose: drop sizes,
waitlists, and preorders become parts of a demand experiment.

## The problem: every drop is an experiment, just a badly designed one

Stock conservatively every time and your sales history converges to your own caution: demand
of 40 with a bound of 24 reads as 24, next drop you prepare 24 again, and the record never
gets to say 40. This is the spiral-down effect (Guo et al. 2012): feeding censored sales back
into forecasting systematically underestimates demand. A limited drop is already a demand
experiment, with a treatment (the prepared quantity) and an outcome (sales capped at it);
running it deliberately means choosing the bound for what it teaches and collecting the
signals the cap destroys.

## The read is sell-through speed, not the sellout itself

Earthletica, an activewear brand, built its early product test on limited drops: keep each
drop deliberately small and watch how long it takes to sell out. Its bestseller sold out in
10 days, and the sell-through pattern across drops told the founders what to develop next
([Add to Cart #659](https://addtocart.buzzsprout.com/2521371/episodes/19735151-how-to-prove-demand-before-you-buy-the-stock-659)). The same episode gives the reading rule: two 400-unit drops can both be "sellouts",
but one cleared in 9 days and the other took 11 months, same revenue, very different demand.
A fast sellout is not automatically success; it can mean you did not buy enough to capture
demand. Speed turns a bound into a rate estimate, exactly the information censoring destroys,
the result the stock-out timing literature formalizes ([Jain, Rudi and Wang 2015](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)).

## Waitlists and preorders: censored observations designed on purpose

A waitlist is a deliberate censoring device: the product is capped, and the cap's overflow
lands in a countable place instead of walking away. Keep sold-out pages live with a signup
where the buy button was; read the signup count as a floor on demand, not a total, since
stated demand runs hotter than paid demand and the restock purchase is the real measurement;
capture at variant level and the waitlist becomes a size curve sourced from actual demand
rather than last season's capped sales ([AmImA](https://www.amima.me/blog/back-in-stock-as-a-revenue-channel)). Demand also leaks rather than waits when an
item is missing (in one retail study 31% bought elsewhere, 26% switched brands, 19%
substituted, 15% delayed, 9% bought nothing), so the waitlist catches only the delayers,
documenting demand you failed to serve ([InventoryX](https://getinventoryx.com/blogs/shopify-waitlist)). For a small brand the signups may be worth more
than the sale, because they say what to fund before the next purchase order ([Ecommerce Fastlane #483](https://ecommercefastlane.com/podcast/episode-483/)); a preorder
is the same device earlier in time, paid stated demand observed before the bound.

## The crowd denominator trick

The Sennen worked example converts a sellout into an estimate with a denominator. A festival
poster stall sells 24 units on Sunday and runs out at 2 pm; read literally, the busiest
period had the lowest conversion, 24 of 600 visitors or 4%. But the gate counts say 240
people arrived while stock remained, and the stall sold 24 to those 240, 10%, the same rate
as all weekend; the next 360 visitors bought zero because the box was empty, not because they
did not want posters ([Sennen](https://sennenac.com/writing/forecasting-demand-when-stock-runs-out/)). Generalize: conversion while stocked times post-sellout visitors
is a first-order demand estimate. Online, page views on a sold-out product are the gate
counter and a back-in-stock signup the explicit request, and genuine full-price offers beat
curious questions because interest is not willingness to spend ([Sennen](https://sennenac.com/writing/forecasting-demand-when-stock-runs-out/)).

## Undersupply makes transactions understate demand: Uber's framing

Uber's airport forecasting work states the general form: when demand is high relative to
driver supply ("undersupply"), completed transactions understate true demand, and the poor
experience lands on the buyer side. Its demand model leans on upstream engagement signals
rather than completed trips alone, people searching trips and people with the app open,
alongside flight schedules ([Uber Engineering](https://www.uber.com/us/en/blog/demand-and-etr-forecasting-at-airports/)). When you are systematically undersupplied, stop reading
fulfilled demand as demand and instrument upstream interest instead: for a small seller, page
views on sold-out items, notify-me clicks, search impressions, and messages. Two cautions:
Uber has not published its exact estimator, so the analogy is directional, and engagement is
cheaper evidence than explicit requests, since an app open is a glance, not a stated
willingness to pay.

## Scarcity marketing and demand measurement are different goals

Selling out inside a defined window can be the marketing strategy itself: a fast sellout
sends a high-demand message, and some brands build hype drops around deliberately tiny runs
([Add to Cart #659](https://addtocart.buzzsprout.com/2521371/episodes/19735151-how-to-prove-demand-before-you-buy-the-stock-659)). A real tactic, but a different goal from measurement, and blurring them corrupts the
data: a drop sized for buzz produces bounds, not estimates. The customer cost is real too:
restocking 500 units to a 10,000-person waitlist sends roughly 9,500 people to a sold-out
page ([Ecommerce Fastlane #483](https://ecommercefastlane.com/podcast/episode-483/)), and false scarcity framing costs the trust of your best customers ([InventoryX](https://getinventoryx.com/blogs/shopify-waitlist)). For
food producers, where oversupply is costly but undersupply is self-deception, the honest
version is the probe: occasionally produce above the forecast on purpose, the standard fix
from the demand-unconstraining literature (Guo et al. 2012), buying uncensored, high-bound
observations instead of scarcity theater.

## Where nachfrage fits

The model treats `prepared` as the censoring bound on every row, so the choices above map
directly. A probe day becomes a high-information observation automatically: it sells through
and moves the posterior tail, or it does not and the row is an uncensored exact count.
Sell-through speed fits the effective-window idea, a sellout at hour `s` of a longer window
carrying rate information, not just a bound. A waitlist count is auxiliary evidence about the
censored mass, in the same spirit as noting "N people asked after sellout".

## Caveats

- Seller-side numbers (50% repeat rate, 10-day sellout, waitlist conversion stories) are unaudited practitioner self-reports; treat them as anecdotes, not benchmarks.
- Waitlist conversion is store-specific and time-dependent; measure your own over a restock cycle instead of borrowing published rates.
- Scarcity design changes the thing measured: if every drop is capped low for buzz, the model only sees bounds near the cap and no estimator recovers the tail; probes are not optional there.
- The Uber engagement analogy is directional; the underlying machinery is unpublished.

## References

- Add to Cart #659, ["How to Prove Demand Before You Buy the Stock"](https://addtocart.buzzsprout.com/2521371/episodes/19735151-how-to-prove-demand-before-you-buy-the-stock-659)
- Sennen, ["How do you forecast demand when the stall sold out?"](https://sennenac.com/writing/forecasting-demand-when-stock-runs-out/)
- InventoryX, ["Shopify waitlists"](https://getinventoryx.com/blogs/shopify-waitlist)
- AmImA, ["Back in stock as a revenue channel"](https://www.amima.me/blog/back-in-stock-as-a-revenue-channel)
- Ecommerce Fastlane #483 (STOQ): [episode page](https://ecommercefastlane.com/podcast/episode-483/)
- Uber Engineering, ["Demand and ETR Forecasting at Airports"](https://www.uber.com/us/en/blog/demand-and-etr-forecasting-at-airports/)
- Guo, P., et al. (2012), ["Unconstraining Methods in Revenue Management Systems"](https://onlinelibrary.wiley.com/doi/10.1155/2012/270910)
- Jain, S., Rudi, N., Wang, T. (2015), ["Demand Estimation and Ordering Under Censoring"](https://pubsonline.informs.org/doi/abs/10.1287/opre.2014.1326)
