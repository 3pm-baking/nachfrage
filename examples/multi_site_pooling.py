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

With ``--figures`` the same fit also writes the case study's PNGs to
``docs/case-studies/images/multi-site-pooling/`` (requires the ``plot``
dependency group):

    uv run --group plot nachfrage/examples/multi_site_pooling.py --figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
FIGURE_DIR = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "case-studies"
    / "images"
    / "multi-site-pooling"
)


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


def pooled_model(frame: pd.DataFrame) -> DemandModel:
    """Build and fit the pooled model on the frame."""
    model = DemandModel(terms=pooled_terms(), group="product")
    model.build(frame)
    model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    return model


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


def observed_average(frame: pd.DataFrame, site: str, product: str) -> float:
    """Mean recorded sold for one product at one site (capped at prepared)."""
    rows = frame[(frame["site"] == site) & (frame["product"] == product)]
    return float(rows["sold"].mean())


def site_traffic(model: DemandModel) -> tuple[list[float], list[float]]:
    """Fitted and true relative site traffic, in WEEKS order."""
    site_mult = group_multipliers(model, "site")
    truth = [SITE_SCALE[s] / SITE_SCALE[REFERENCE_SITE] for s in WEEKS]
    fitted = [float(site_mult.sel(site=s)) for s in WEEKS]
    return fitted, truth


def write_figures(
    model: DemandModel, frame: pd.DataFrame, summary: pd.DataFrame
) -> None:
    """Write the case study's figures as PNGs (imports matplotlib here only)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    sites = list(WEEKS)
    fitted, truth = site_traffic(model)

    # Figure 1: fitted vs true relative traffic per site, shrinkage visible.
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(sites))
    ax.axhline(1.0, color="grey", linestyle=":", linewidth=1)
    ax.text(
        len(sites) - 0.55,
        1.01,
        "network mean (Riverside = 1.00)",
        color="grey",
        fontsize=9,
        ha="right",
    )
    ax.scatter(
        x, truth, marker="o", s=70, color="tab:green", label="true traffic", zorder=3
    )
    ax.scatter(
        x, fitted, marker="D", s=60, color="tab:blue", label="fitted traffic", zorder=3
    )
    ax.annotate(
        "",
        xy=(x[1], fitted[1]),
        xytext=(x[1], truth[1]),
        arrowprops={"arrowstyle": "->", "color": "tab:red", "linewidth": 1.5},
    )
    ax.annotate(
        "the pull of pooling",
        (x[1], (truth[1] + fitted[1]) / 2),
        textcoords="offset points",
        xytext=(12, -4),
        color="tab:red",
        fontsize=9,
    )
    ax.annotate(
        "reference site: fitted 1.00, true 1.00",
        (x[0], truth[0]),
        textcoords="offset points",
        xytext=(-10, -22),
        fontsize=9,
    )
    ax.annotate(
        f"true {truth[1]:.2f}",
        (x[1], truth[1]),
        textcoords="offset points",
        xytext=(-58, -6),
    )
    ax.annotate(
        f"fitted {fitted[1]:.2f}",
        (x[1], fitted[1]),
        textcoords="offset points",
        xytext=(-70, 6),
    )
    ax.set_xticks(x, sites)
    ax.set_ylabel("traffic relative to Riverside market")
    ax.set_ylim(0.5, 1.15)
    ax.set_title("Relative site traffic: fitted vs true")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    site_path = FIGURE_DIR / "site-traffic-shrinkage.png"
    fig.savefig(site_path, dpi=150)
    plt.close(fig)
    print(
        f"  figure 1, {site_path.name}: site traffic fitted "
        f"{fitted[1]:.2f} vs truth {truth[1]:.2f} (network mean 1.00)"
    )

    # Figure 2: fitted stall demand levels vs truth (the overshoot).
    stall = summary[summary["site"] == "Orchard square"].set_index("product")
    products = list(TRUTH)
    true_means = [TRUTH[p] * SITE_SCALE["Orchard square"] for p in products]
    fitted_means = [float(stall.loc[p, "demand_mean"]) for p in products]
    obs_means = [observed_average(frame, "Orchard square", p) for p in products]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(products))
    width = 0.26
    ax.bar(x - width, true_means, width, label="true mean", color="tab:green")
    ax.bar(x, fitted_means, width, label="fitted mean", color="tab:blue")
    ax.bar(x + width, obs_means, width, label="recorded avg (capped)", color="tab:grey")
    for xi, (f, t) in enumerate(zip(fitted_means, true_means, strict=True)):
        overshoot = (f - t) / t * 100
        ax.annotate(
            f"+{overshoot:.0f}%",
            (xi, f),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            color="tab:blue",
            fontsize=9,
        )
    ax.set_xticks(x, products)
    ax.set_ylabel("weekly demand per product")
    ax.set_title("Orchard square: fitted levels overshoot the truth")
    ax.legend(fontsize=9)
    fig.tight_layout()
    level_path = FIGURE_DIR / "site-level-overshoot.png"
    fig.savefig(level_path, dpi=150)
    plt.close(fig)
    for product, f, t in zip(products, fitted_means, true_means, strict=True):
        print(
            f"  figure 2, {product}: fitted {f:.1f} vs truth {t:.1f} "
            f"(+{(f - t) / t * 100:.0f}% overshoot)"
        )

    for path in (site_path, level_path):
        print(f"  wrote {path} ({path.stat().st_size} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write the case study figures as PNGs instead of the text report",
    )
    args = parser.parse_args()

    frame = make_frame()
    sellouts = int((frame["sold"] == frame["prepared"]).sum())

    print("Part 1 -- the pooled frame: the usual shape, one more column")
    print("=" * 74)
    print(
        f"  {len(frame)} rows, columns {list(frame.columns)}; "
        f"{sellouts} of {len(frame)} rows are sellouts (sold == prepared)"
    )
    print(frame.head(3).to_string(index=False))

    model = pooled_model(frame)
    summary = summarize_demand(model).sort_values(["site", "product"])

    if args.figures:
        print(f"Figures mode: writing PNGs to {FIGURE_DIR}")
        print("=" * 74)
        write_figures(model, frame, summary)
        return

    print("\nPart 2 -- pooled fit: uncensored demand per product x site")
    print("=" * 74)
    header = (
        f"  {'product':14s} {'site':17s} {'n_obs':>5s} {'n_soldout':>9s} "
        f"{'obs avg':>7s} {'fit mean':>8s} {'true mean':>9s}"
    )
    print(header)
    for _, row in summary.iterrows():
        site_scale = SITE_SCALE[row["site"]]
        true_mu = TRUTH[row["product"]] * site_scale
        observed = observed_average(frame, row["site"], row["product"])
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
