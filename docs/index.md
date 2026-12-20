# nachfrage

Demand forecasting for sellers whose best days sell out.

When you only record what sold, your best days look like your worst ones:
the sale counts are capped by what you made. nachfrage treats those caps
as censored observations and fits demand to what the record can and cannot
say, so production quantities follow from the model instead of a guess.

- **Censored likelihoods**: row-level caps enter the likelihood, not the data
- **Sellout-time extrapolation**: record when you sold out and the arrival curve comes back
- **Partial pooling**: thin locations borrow structure from data-rich ones
- **Newsvendor decision layer**: quantities and profit profiles straight from the posterior

Get started in the
[README](https://github.com/3pm-baking/nachfrage#readme). Every claim in the
case studies is worked end to end, each with a runnable example in the
repository.
