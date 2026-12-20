"""Price elasticity from itemized rows: the log_price column.

The export bridge joins itemized sales to a production record and fits
censored demand per product. Itemized rows usually carry one more number:
line revenue. Line revenue divided by quantity is the per-unit price the
customer actually paid, and when that price moves over time, through
promotions, seasonal pricing, or deliberate experiments, the model can
read how demand responds to it.

Mechanically it is one column. Add ``log_price = log(price)`` to the frame
the model already takes. The default term list already includes a ``Dot``
term on ``log_price``, and because the terms are summed under a single
``exp`` link, its coefficient is an elasticity: the percent change in mean
demand per percent change in price (the log-log reading of a coefficient:
University of Virginia StatLab,
https://data.library.virginia.edu/interpreting-log-transformations-in-a-linear-model/).
A coefficient of -1.2 means a 10% price increase cuts mean demand by about
11%, and a 10% price cut lifts it by about 11%.

This script simulates a stand with a known elasticity and a price schedule
(promo weeks and festival weeks), fits the model, reads the coefficient
back, and shows the two uses the number has: counterfactual demand at a
candidate price, and a newsvendor quantity per price. Price effects are
identified mostly from uncensored days; the script reports the censored
share so that caveat is visible, not hidden.

Run:

    uv run nachfrage/examples/price_elasticity.py

Figures mode writes the case-study PNGs under
``docs/case-studies/images/price-elasticity/`` and exits:

    uv run --group plot nachfrage/examples/price_elasticity.py --figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms

RNG = np.random.default_rng(11)
ALPHA = 10.0  # NB dispersion, shared across products
WEEKS = 104
BETA_TRUE = -1.2  # true elasticity of mean demand w.r.t. price
PROMO_FACTOR = 0.70  # promo weeks: 30% off
FESTIVAL_FACTOR = 1.30  # festival weeks: 30% up
IMAGES_DIR = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "case-studies"
    / "images"
    / "price-elasticity"
)

# True base demand mean at the base price, base price, unit cost.
TRUTH: dict[str, dict[str, float]] = {
    "Rye loaf": {"mu": 16.0, "price": 6.0, "cost": 2.0},
    "Berry jam (jar)": {"mu": 10.0, "price": 7.0, "cost": 2.5},
    "Hand pie": {"mu": 22.0, "price": 5.0, "cost": 1.75},
}


def price_series(product_index: int, base: float) -> np.ndarray:
    """The price charged each week: the base price with scheduled promos
    and festival markups. Promos run every 4th market week and festivals
    every 12th, staggered so the products vary on different weeks."""
    price = np.full(WEEKS, base)
    promo_weeks = list(range(product_index, WEEKS, 4))
    # Festival weeks sit off each product's own promo grid, staggered
    # across products.
    festival_weeks = list(range((product_index * 11 + 8) % 4, WEEKS, 12))
    price[promo_weeks] = base * PROMO_FACTOR
    price[festival_weeks] = base * FESTIVAL_FACTOR
    return price


def prepared_for(product: str, mu: np.ndarray) -> np.ndarray:
    """What the stand prepared. The hand pie is sized tighter and sells
    out more often; the other two get generous batches and are mostly
    uncensored, which is where the price signal lives."""
    if product == "Hand pie":
        return np.ceil(mu * 1.3).astype(int)
    return np.ceil(mu * 1.7).astype(int)


def make_frame() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Simulate the frame the model takes, plus the log_price column."""
    frames = []
    prices: dict[str, np.ndarray] = {}
    for i, (product, spec) in enumerate(TRUTH.items()):
        price = price_series(i, spec["price"])
        prices[product] = price
        # True demand mean: the base mean scaled by the elasticity.
        mu = spec["mu"] * (price / spec["price"]) ** BETA_TRUE
        demand = RNG.negative_binomial(ALPHA, ALPHA / (ALPHA + mu))
        prepared = prepared_for(product, mu)
        sold = np.minimum(demand, prepared)
        frames.append(
            pd.DataFrame({
                "sold": sold,
                "prepared": prepared,
                "product": product,
                "log_price": np.log(price),
            })
        )
    return pd.concat(frames, ignore_index=True), prices


def fit(frame: pd.DataFrame) -> DemandModel:
    """Fit the censored demand model (identical seeds in both modes)."""
    model = DemandModel(terms=default_terms())
    model.build(frame)
    model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    return model


def report(
    frame: pd.DataFrame, prices: dict[str, np.ndarray], model: DemandModel
) -> None:
    print("Part 1 -- the price schedule the stand ran")
    print("=" * 74)
    print(f"  {WEEKS} market weeks, {len(frame)} rows")
    censored = (frame["sold"] == frame["prepared"]).groupby(frame["product"]).mean()
    for product, spec in TRUTH.items():
        price = prices[product]
        print(
            f"  {product:16s} base ${spec['price']:.2f}, "
            f"promos ${spec['price'] * PROMO_FACTOR:.2f}, "
            f"festivals ${spec['price'] * FESTIVAL_FACTOR:.2f}, "
            f"price range ${price.min():.2f}-${price.max():.2f}, "
            f"censored {censored[product]:.0%}"
        )
    print("  promo and festival weeks are the price variation the model reads")

    print("\nPart 2 -- fit and the elasticity coefficient")
    print("=" * 74)
    beta = model.idata.posterior["beta_log_price"].values.reshape(-1)
    lo, hi = np.percentile(beta, [3, 97])
    print(f"  true elasticity: {BETA_TRUE}")
    print(
        f"  fitted beta_log_price: mean {beta.mean():.2f}, "
        f"94% interval [{lo:.2f}, {hi:.2f}]"
    )
    print("  reading: a 10% price increase changes mean demand by about")
    print(
        f"  {(1.1 ** beta.mean() - 1) * 100:+.0f}% per the fitted coefficient "
        f"({(1.1**BETA_TRUE - 1) * 100:+.0f}% per the truth)"
    )

    print("\nPart 3 -- counterfactual demand at a candidate price")
    print("=" * 74)
    at_base = model.predict_demand_at_price(6.0, random_seed=5)
    at_promo = model.predict_demand_at_price(6.0 * PROMO_FACTOR, random_seed=5)
    header = (
        f"  {'product':16s} {'usual demand':>12s} {'promo demand':>12s} "
        f"{'fitted change':>13s} {'true change':>11s}"
    )
    print(header)
    for i, product in enumerate(TRUTH):
        base_mean = at_base.values[:, i].mean()
        promo_mean = at_promo.values[:, i].mean()
        fitted_change = promo_mean / base_mean - 1
        true_change = PROMO_FACTOR**BETA_TRUE - 1
        print(
            f"  {product:16s} {base_mean:12.1f} {promo_mean:12.1f} "
            f"{fitted_change:+12.0%} {true_change:+11.0%}"
        )
    print(
        "  both columns are the same fitted model read at two prices, so\n"
        "  the change column is the model's own price response, not a\n"
        "  comparison between two different fits"
    )

    print("\nPart 4 -- the pricing read: quantity and profit per price")
    print("=" * 74)
    i = 0  # Rye loaf
    spec = TRUTH["Rye loaf"]
    n_obs = int((frame["product"] == "Rye loaf").sum())
    for label, ppd, price in [
        ("usual", at_base, spec["price"]),
        ("promo", at_promo, spec["price"] * PROMO_FACTOR),
    ]:
        r = optimal_quantity(
            ppd.values[:, i], price=price, unit_cost=spec["cost"], n_observations=n_obs
        )
        print(
            f"  {label:8s} ${price:.2f}: bake {r.best_q}, "
            f"expected profit ${r.profit:.0f}/wk, "
            f"sellout prob {r.sellout_prob:.0%}"
        )
    print(
        "  the two rows are one demand model read at two prices, so the\n"
        "  profit comparison is a model statement with posterior spread,\n"
        "  not a story about one good weekend"
    )
    print(
        "\n  caveat: with an elasticity near -1, a price cut raises demand\n"
        "  about proportionally, so revenue moves little and the promo's\n"
        "  profit verdict is within the noise of the estimate. The honest\n"
        "  answer is the interval in Part 2, not the point estimate: price\n"
        "  variation this thin identifies the elasticity only roughly, and\n"
        "  more varied price history would tighten it"
    )


def figures(frame: pd.DataFrame, prices: dict[str, np.ndarray]) -> None:
    """Write the case-study PNGs. matplotlib is imported here only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: the price schedule over 104 weeks, promo and festival
    # weeks staggered across products.
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    weeks = np.arange(1, WEEKS + 1)
    for product, price in prices.items():
        ax.plot(weeks, price, label=product, linewidth=1.4)
    ax.set_xlabel("market week")
    ax.set_ylabel("price per unit ($)")
    ax.set_title("The price schedule: promo weeks (30% off), festival weeks (30% up)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    schedule_path = IMAGES_DIR / "price-schedule.png"
    fig.savefig(schedule_path, dpi=144)
    plt.close(fig)

    # Figure 2: sold vs price per product with the fitted elasticity
    # curve. The curve is each product's fitted mean demand at its base
    # price, rescaled by the fitted beta_log_price across the observed
    # price range; the band uses the 3rd and 97th percentiles of beta.
    model = fit(frame)
    beta = model.idata.posterior["beta_log_price"].values.reshape(-1)
    beta_lo, beta_hi = np.percentile(beta, [3, 97])
    base_at_own_price = {}
    for i, (product, spec) in enumerate(TRUTH.items()):
        at = model.predict_demand_at_price(spec["price"], random_seed=5)
        base_at_own_price[product] = float(at.values[:, i].mean())

    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for i, (product, spec) in enumerate(TRUTH.items()):
        color = colors[i % len(colors)]
        rows = frame[frame["product"] == product]
        price = prices[product]
        sold = rows["sold"].to_numpy()
        censored = sold == rows["prepared"].to_numpy()
        jitter = rng.uniform(-0.055, 0.055, len(rows))
        base = base_at_own_price[product]
        grid = np.linspace(price.min(), price.max(), 100)
        curve_mean = base * (grid / spec["price"]) ** beta.mean()
        curve_hi = base * (grid / spec["price"]) ** beta_lo
        curve_low = base * (grid / spec["price"]) ** beta_hi
        band_lo = np.minimum(curve_hi, curve_low)
        band_hi = np.maximum(curve_hi, curve_low)
        ax.plot(grid, curve_mean, color=color, linewidth=2)
        ax.fill_between(grid, band_lo, band_hi, color=color, alpha=0.14, linewidth=0)
        ax.scatter(
            price[~censored] + jitter[~censored],
            sold[~censored],
            s=18,
            color=color,
            alpha=0.55,
            label=product,
        )
        ax.scatter(
            price[censored] + jitter[censored],
            sold[censored],
            s=30,
            facecolors="none",
            edgecolors=color,
            linewidth=1.2,
        )
    ax.set_xlabel("price per unit ($)")
    ax.set_ylabel("sold units per week")
    ax.set_title("Demand vs price: sold weeks (dots), fitted curve with 94% band")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    demand_path = IMAGES_DIR / "demand-vs-price.png"
    fig.savefig(demand_path, dpi=144)
    plt.close(fig)

    print(f"wrote {schedule_path}")
    print(f"wrote {demand_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Price elasticity from itemized rows (see module docstring)"
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write the case-study PNGs under docs/case-studies/images/ and exit",
    )
    args = parser.parse_args()
    frame, prices = make_frame()
    if args.figures:
        figures(frame, prices)
        return
    report(frame, prices, fit(frame))


if __name__ == "__main__":
    main()
