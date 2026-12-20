"""Pooling across sites: a new stall borrows strength from the market.

A producer sells the same products at more than one site. The busy site has
a long history; the new stall has a handful of weeks, and because its owner
guessed quantities low while learning the demand, its early days are
sellouts that the record shows only as bounds (``sold`` capped at
``prepared``). Fit everything together with one group term per site and the
model shares what is shareable, how the products compare with each other,
while keeping what is site-specific, how busy the site is.

This script simulates both sites (the truth is known because the record is
simulated), fits the pooled model, and reads out two things: the fitted
demand per product per site, and the fitted group effects themselves, which
show the shrinkage toward the shared mean that thin data buys. The fitted
numbers are not a benchmark: they show the direction of the pooling effect,
not a guarantee.

Run:

    uv run nachfrage/examples/multi_site_pooling.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymc_extras.prior import Prior
from pymc_marketing.terms import Intercept

from nachfrage import DemandModel
from nachfrage.summary import summarize_demand
from nachfrage.terms import GroupContribution

RNG = np.random.default_rng(11)
ALPHA = 6.0  # NB dispersion, shared across products and sites
WEEKS = {"Riverside market": 36, "Orchard square": 6}
# Site traffic multiplier, and how the owner sizes batches at each site.
# Riverside is established: batches run above expected demand, so most days
# are uncensored. Orchard square is new: the owner guessed low for the
# first two weeks (nearly every one of those days a sellout, the record
# holds bounds) and sized batches sensibly from week three on.
SITE_SCALE = {"Riverside market": 1.0, "Orchard square": 0.7}
BATCH_FACTOR = {
    "Riverside market": np.full(36, 1.15),
    "Orchard square": np.array([0.7, 0.7, 1.15, 1.15, 1.15, 1.15]),
}
TRUTH = {"Rye loaf": 18.0, "Seeded roll": 12.0, "Pretzel (bag)": 9.0}
REFERENCE_PRODUCT = "Rye loaf"
REFERENCE_SITE = "Riverside market"


def make_frame() -> pd.DataFrame:
    """One row per product per week per site: sold, prepared, product, site."""
    rows = []
    for site, weeks in WEEKS.items():
        for product, mu_product in TRUTH.items():
            mu = mu_product * SITE_SCALE[site]
            demand = RNG.negative_binomial(ALPHA, ALPHA / (ALPHA + mu), size=weeks)
            prepared = np.ceil(mu * BATCH_FACTOR[site]).astype(int)
            sold = np.minimum(demand, prepared)
            rows.extend(
                {"sold": int(s), "prepared": int(p), "product": product, "site": site}
                for s, p in zip(sold, prepared, strict=True)
            )
    return pd.DataFrame(rows)


def pooled_terms() -> list:
    """Intercept plus one non-centered group term per grouping column."""
    return [
        Intercept(prior=Prior("Normal", mu=np.log(12), sigma=0.5)),
        GroupContribution(
            data_source="product",
            prior=Prior(
                "Normal",
                mu=0,
                sigma=Prior("HalfNormal", sigma=0.5),
                dims="product",
            ),
        ),
        GroupContribution(
            data_source="site",
            prior=Prior(
                "Normal",
                mu=0,
                sigma=Prior("HalfNormal", sigma=0.3),
                dims="site",
            ),
        ),
    ]


def group_multipliers(model: DemandModel, group: str) -> pd.Series:
    """Posterior-mean group offsets, exponentiated and made relative.

    The offsets are confounded with the shared intercept, so only their
    differences carry meaning: each group's multiplier is expressed
    relative to a reference level of the same group.
    """
    offsets = model.idata["posterior"].ds[f"{group}_offset"]
    mean_offset = offsets.mean(("chain", "draw"))
    reference = mean_offset.sel({
        group: REFERENCE_SITE if group == "site" else REFERENCE_PRODUCT
    })
    return np.exp(mean_offset - reference)


def main() -> None:
    frame = make_frame()
    sellouts = int((frame["sold"] == frame["prepared"]).sum())

    print("Part 1 -- the pooled frame: the usual shape, one more column")
    print("=" * 74)
    print(
        f"  {len(frame)} rows, columns {list(frame.columns)}; "
        f"{sellouts} of {len(frame)} rows are sellouts (sold == prepared)"
    )
    print(frame.head(3).to_string(index=False))

    print("\nPart 2 -- pooled fit: uncensored demand per product x site")
    print("=" * 74)
    model = DemandModel(terms=pooled_terms(), group="product")
    model.build(frame)
    model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    summary = summarize_demand(model).sort_values(["site", "product"])
    header = (
        f"  {'product':14s} {'site':17s} {'n_obs':>5s} {'n_soldout':>9s} "
        f"{'obs avg':>7s} {'fit mean':>8s} {'true mean':>9s}"
    )
    print(header)
    for _, row in summary.iterrows():
        site_scale = SITE_SCALE[row["site"]]
        true_mu = TRUTH[row["product"]] * site_scale
        observed = frame[
            (frame["site"] == row["site"]) & (frame["product"] == row["product"])
        ]["sold"].mean()
        print(
            f"  {row['product']:14s} {row['site']:17s} {int(row['n_obs']):5d} "
            f"{int(row['n_censored']):9d} {observed:7.1f} "
            f"{row['demand_mean']:8.1f} {true_mu:9.1f}"
        )
    print(
        "  reading: the established site's fitted levels land near the truth;\n"
        "  its 36 weeks of mostly uncensored rows carry the fit. The new\n"
        "  stall's fitted levels sit between its own capped averages and the\n"
        "  network level: six weeks, two of them pure bounds, cannot pin the\n"
        "  site's level, so the estimate leans on the other site."
    )

    print("\nPart 3 -- the shrinkage, read off the fitted group effects")
    print("=" * 74)
    site_mult = group_multipliers(model, "site")
    truth_mult = SITE_SCALE["Orchard square"] / SITE_SCALE[REFERENCE_SITE]
    fitted_mult = float(site_mult.sel(site="Orchard square"))
    print(
        f"  Orchard square traffic vs {REFERENCE_SITE}: "
        f"fitted {fitted_mult:.2f}, truth {truth_mult:.2f}"
    )
    product_mult = group_multipliers(model, "product")
    for product in TRUTH:
        truth_rel = TRUTH[product] / TRUTH[REFERENCE_PRODUCT]
        print(
            f"  {product:14s} vs {REFERENCE_PRODUCT}: fitted "
            f"{float(product_mult.sel(product=product)):.2f}, "
            f"truth {truth_rel:.2f}"
        )
    print(
        "  reading: the stall's traffic is pulled from its true 0.70 toward\n"
        "  the network: that pull is the pooling, and it is the price of six\n"
        "  thin weeks. The product structure, by contrast, is estimated from\n"
        "  all rows at once, so the slow item keeps its place relative to\n"
        "  the fast one even where its own site has seen little of it."
    )


if __name__ == "__main__":
    main()
