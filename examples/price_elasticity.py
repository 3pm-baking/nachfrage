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

The elasticity prior is overridden at the example level, not in the
library: ``beta = -exp(eta)`` with ``eta ~ Normal(0.26, 0.6)``, a negated
LogNormal magnitude that keeps the prior strictly on negative
coefficients (a positive elasticity is not a live hypothesis for demand)
while staying wide on the magnitude (median 1.3, 90% between about 0.5
and 3.5).

``--pricing`` goes one step further and prices off the full posterior
instead of the fitted coefficient. Over a grid of candidate prices it
carries every posterior draw through the newsvendor decision, so the
profit curve, the best price, and the flatness of the top of the curve
all carry parameter uncertainty, not just a point estimate:

    uv run nachfrage/examples/price_elasticity.py --pricing

Run:

    uv run nachfrage/examples/price_elasticity.py

Figures mode writes the case-study PNGs under
``docs/case-studies/images/price-elasticity/`` and exits: the price
schedule, demand vs price, and the posterior profit curve behind the
pricing section:

    uv run --group plot nachfrage/examples/price_elasticity.py --figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytensor.xtensor.math as ptx_math
from pymc_extras.prior import Prior, register_tensor_transform
from pymc_marketing.terms import Dot

from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms


def _neg_exp(x):
    """Directional elasticity transform: the coefficient is ``-exp(eta)``."""
    return -ptx_math.exp(x)


register_tensor_transform("neg_exp", _neg_exp)

# The elasticity prior, example-level override of the library default.
# beta = -exp(eta) with eta ~ Normal(0.26, 0.6): a negated LogNormal
# magnitude, strictly negative, median about -1.3, 90% of the magnitude
# between about 0.5 and 3.5. NUTS samples eta on an unbounded scale.
ELASTICITY_MU = 0.26  # eta mean on the log-magnitude scale
ELASTICITY_SIGMA = 0.6  # eta sd on the log-magnitude scale
ELASTICITY_PRIOR = Prior(
    "Normal",
    mu=ELASTICITY_MU,
    sigma=ELASTICITY_SIGMA,
    dims="feature",
    transform="neg_exp",
)

RNG = np.random.default_rng(11)
ALPHA = 10.0  # NB dispersion, shared across products
WEEKS = 104
BETA_TRUE = -1.2  # true elasticity of mean demand w.r.t. price
PROMO_FACTOR = 0.70  # promo weeks: 30% off
FESTIVAL_FACTOR = 1.30  # festival weeks: 30% up
PRICING_GRID_STEPS = 13  # candidate prices per product, 5% apart
PRICING_NOISE = 200  # NB replicates per posterior draw and price
PRICING_SEED = 21
ANCHOR_NOISE = 4000  # NB replicates behind the single-distribution anchors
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


def example_terms() -> list:
    """The default terms with the directional elasticity prior swapped in.

    The library default in ``src/nachfrage`` stays untouched: only the
    ``log_price`` ``Dot`` term is replaced by one carrying the negated
    LogNormal magnitude prior.
    """
    return [
        (
            Dot(var_name="log_price", name="beta_log_price", prior=ELASTICITY_PRIOR)
            if getattr(term, "var_name", None) == "log_price"
            else term
        )
        for term in default_terms()
    ]


def fit(frame: pd.DataFrame) -> DemandModel:
    """Fit the censored demand model (identical seeds in both modes)."""
    model = DemandModel(terms=example_terms())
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

    # Figure 2: the price response, estimated. Panel a: sold vs price per
    # product with the fitted elasticity curve. The curve is each
    # product's fitted mean demand at its base price, rescaled by the
    # fitted beta_log_price across the observed price range; the band uses
    # the 3rd and 97th percentiles of beta. Panel b: the prior to
    # posterior density shift for beta_log_price, exact prior pdf vs
    # posterior KDE, smooth fills with no histograms, true elasticity
    # marked. Sanity-checks the prior with its mass over a magnitude band.
    model = fit(frame)
    beta = model.idata.posterior["beta_log_price"].values.reshape(-1)
    beta_lo, beta_hi = np.percentile(beta, [3, 97])
    base_at_own_price = {}
    for i, (product, spec) in enumerate(TRUTH.items()):
        at = model.predict_demand_at_price(spec["price"], random_seed=5)
        base_at_own_price[product] = float(at.values[:, i].mean())

    import preliz as pz
    from scipy.stats import gaussian_kde

    prior_dist = pz.LogNormal(mu=ELASTICITY_MU, sigma=ELASTICITY_SIGMA)
    prior_band_mass = float(prior_dist.cdf(3.0) - prior_dist.cdf(0.5))
    print(
        f"  prior shift check: magnitude LogNormal(mu={ELASTICITY_MU}, "
        f"sigma={ELASTICITY_SIGMA}), mass in [0.5, 3.0] = {prior_band_mass:.0%}"
    )

    rng = np.random.default_rng(7)
    fig, (ax, ax_shift) = plt.subplots(
        1, 2, figsize=(9.8, 4.2), width_ratios=(1.45, 1.0)
    )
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
    ax.set_title("(a) Demand vs price: sold weeks (dots), fitted curve, 94% band")
    ax.legend(loc="upper left", fontsize=8)

    shift_grid = np.linspace(-6.0, -0.05, 600)
    prior_pdf = prior_dist.pdf(-shift_grid)
    posterior_pdf = gaussian_kde(beta)(shift_grid)
    ax_shift.fill_between(
        shift_grid, prior_pdf, color="0.55", alpha=0.30, linewidth=0, label="prior"
    )
    ax_shift.fill_between(
        shift_grid,
        posterior_pdf,
        color="#1f77b4",
        alpha=0.30,
        linewidth=0,
        label="posterior",
    )
    ax_shift.axvline(
        BETA_TRUE,
        color="0.2",
        linestyle="--",
        linewidth=1.2,
        label=f"true {BETA_TRUE}",
    )
    ax_shift.set_xlim(-4.5, 0.0)
    ax_shift.set_xlabel("elasticity beta_log_price")
    ax_shift.set_ylabel("density")
    ax_shift.set_title("(b) Elasticity: prior to posterior")
    ax_shift.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    demand_path = IMAGES_DIR / "demand-vs-price.png"
    fig.savefig(demand_path, dpi=144)
    plt.close(fig)

    # Figure 3: the decision view. Posterior mean profit vs price for
    # the rye loaf with its 94% band, same fit and seed as --pricing
    # (rye loaf is the first consumer of the pricing rng there, so this
    # curve matches the numbers the pricing report prints). The argmax
    # piles at the grid's top edge, so the annotation reads "at least
    # this high" instead of claiming an optimum.
    post = model.idata.posterior
    intercept = post["intercept"].values.reshape(-1)
    offset = post["product_offset"].values.reshape(-1, len(TRUTH))
    alpha = post["demand_alpha"].values.reshape(-1)
    spec = TRUTH["Rye loaf"]
    grid = _pricing_grid(spec["price"])
    n_obs = int((frame["product"] == "Rye loaf").sum())
    profits = _posterior_profit_curve(
        beta,
        intercept,
        offset[:, 0],
        alpha,
        grid,
        spec["cost"],
        n_obs,
        np.random.default_rng(PRICING_SEED),
    )
    mean_profit = profits.mean(axis=0)
    band = np.percentile(profits, [3, 97], axis=0)
    best = int(np.argmax(mean_profit))
    counts = np.bincount(profits.argmax(axis=1), minlength=grid.size)
    top_share = counts.max() / counts.sum()

    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.plot(grid, mean_profit, color="#1f77b4", linewidth=2)
    ax.fill_between(grid, band[0], band[1], color="#1f77b4", alpha=0.16, linewidth=0)
    ax.scatter([grid[best]], [mean_profit[best]], s=45, color="#1f77b4", zorder=5)
    ax.annotate(
        f"${mean_profit[best]:.0f}/wk, {top_share:.0%} of draws peak here\n"
        "(grid edge: at least this high)",
        xy=(grid[best], mean_profit[best]),
        xytext=(0.62, 0.32),
        textcoords="axes fraction",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "0.35"},
    )
    ax.annotate(
        f"promo \\${grid[0]:.2f}: \\${mean_profit[0]:.0f}/wk",
        xy=(grid[0], mean_profit[0]),
        xytext=(0.08, 0.62),
        textcoords="axes fraction",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "0.35"},
    )
    ax.set_xlabel("price per unit ($)")
    ax.set_ylabel("expected profit per week ($)")
    ax.set_title(
        "Pricing the lever: posterior mean profit vs price (rye loaf, 94% band)"
    )
    fig.tight_layout()
    profit_path = IMAGES_DIR / "profit-vs-price.png"
    fig.savefig(profit_path, dpi=144)
    plt.close(fig)

    print(f"wrote {schedule_path}")
    print(f"wrote {demand_path}")
    print(f"wrote {profit_path}")


def _draw_noise(
    mu: np.ndarray, alpha: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Negative binomial replicates per posterior draw and price.

    ``mu`` has shape (n_draws, n_prices) and ``alpha`` shape (n_draws,);
    the result has shape (replicates, n_draws, n_prices). Each column is
    the demand distribution one posterior draw implies at one price, so
    parameter uncertainty and observation noise stay separable.
    """
    alpha2 = np.broadcast_to(alpha[:, None], mu.shape)
    p = alpha2 / (alpha2 + mu)
    return rng.negative_binomial(alpha2, p, size=(PRICING_NOISE, *mu.shape))


def _profit_curve(
    noise: np.ndarray, prices: np.ndarray, unit_cost: float, n_obs: int
) -> np.ndarray:
    """Per-draw newsvendor profit, shape (n_draws, n_prices).

    Each draw prices its own demand distribution through the library's
    ``optimal_quantity``, the same policy the decision layer uses.
    """
    profits = np.empty(noise.shape[1:])
    for s in range(noise.shape[1]):
        for j in range(noise.shape[2]):
            r = optimal_quantity(
                noise[:, s, j],
                price=float(prices[j]),
                unit_cost=unit_cost,
                n_observations=n_obs,
            )
            profits[s, j] = r.profit
    return profits


def _flat_price_range(mean_profit: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Grid prices whose mean profit holds at least 95% of the peak."""
    return grid[mean_profit >= 0.95 * mean_profit.max()]


def _argmax_summary(
    grid: np.ndarray, profits: np.ndarray
) -> tuple[str, str, float, float]:
    """Argmax-price shares, its central 90% range, and the peak price."""
    counts = np.bincount(profits.argmax(axis=1), minlength=grid.size)
    total = counts.sum()
    order = np.argsort(counts)[::-1]
    parts = [f"${grid[j]:.2f} {counts[j] / total:.0%}" for j in order[:3]]
    other = total - counts[order[:3]].sum()
    shares = " | ".join(parts) + f" | other {other / total:.0%}"
    lo, hi = np.percentile(grid[profits.argmax(axis=1)], [10, 90])
    mode_price = float(grid[int(order[0])])
    mode_share = counts[order[0]] / total
    return shares, f"${lo:.2f}-${hi:.2f}", mode_price, mode_share


def _anchor_price(
    grid: np.ndarray,
    mu_prices: np.ndarray,
    alpha: float,
    unit_cost: float,
    n_obs: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Optimal price and profit for one fixed demand distribution.

    The point-estimate optimizer: posterior-mean parameters give one
    demand distribution per price, the same newsvendor policy picks a
    quantity, and the best grid price wins.
    """
    noise = rng.negative_binomial(
        alpha, alpha / (alpha + mu_prices), size=(ANCHOR_NOISE, grid.size)
    )
    profits = np.array([
        optimal_quantity(
            noise[:, j],
            price=float(grid[j]),
            unit_cost=unit_cost,
            n_observations=n_obs,
        ).profit
        for j in range(grid.size)
    ])
    best = int(np.argmax(profits))
    return float(grid[best]), float(profits[best])


def _pricing_grid(price0: float) -> np.ndarray:
    """Candidate prices for one product: 13 steps, 5% apart, spanning its
    observed range (70% to 130% of the base price)."""
    return np.linspace(
        price0 * PROMO_FACTOR, price0 * FESTIVAL_FACTOR, PRICING_GRID_STEPS
    )


def _posterior_profit_curve(
    beta: np.ndarray,
    intercept: np.ndarray,
    offset: np.ndarray,
    alpha: np.ndarray,
    grid: np.ndarray,
    unit_cost: float,
    n_obs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Per-draw profit over the candidate grid, shape (n_draws, n_prices).

    Each posterior draw prices its own demand distribution (intercept,
    product offset, fitted elasticity, fitted dispersion) through the
    library's ``optimal_quantity``, the same policy the decision layer
    uses, so parameter uncertainty and observation noise both land in
    the curve.
    """
    mu = np.exp(
        intercept[:, None] + offset[:, None] + beta[:, None] * np.log(grid)[None, :]
    )
    noise = _draw_noise(mu, alpha, rng)
    return _profit_curve(noise, grid, unit_cost, n_obs)


def pricing_report(frame: pd.DataFrame, model: DemandModel) -> None:
    """Price off the full posterior instead of the fitted coefficient.

    Per posterior draw, demand at each candidate price comes from that
    draw's own parameters (intercept, product offset, fitted elasticity,
    fitted dispersion), so the profit curve over the grid carries
    parameter uncertainty and observation noise together.
    """
    post = model.idata.posterior
    beta = post["beta_log_price"].values.reshape(-1)
    intercept = post["intercept"].values.reshape(-1)
    offset = post["product_offset"].values.reshape(-1, len(TRUTH))
    alpha = post["demand_alpha"].values.reshape(-1)
    n_draws = beta.size
    rng = np.random.default_rng(PRICING_SEED)

    print("\nPart 5 -- posterior pricing: expected profit over the candidate grid")
    print("=" * 74)
    print(
        f"  {PRICING_GRID_STEPS} prices per product, 5% apart, spanning its\n"
        f"  observed range (70% to 130% of base); {n_draws} posterior draws,\n"
        f"  {PRICING_NOISE} noise replicates per draw and price (seed {PRICING_SEED})"
    )
    print(
        "  policy: optimal_quantity per draw and price, fed that draw's own\n"
        "  demand distribution; unit costs and prices come from the same\n"
        "  constants the report above uses"
    )

    summaries: dict[str, dict[str, float]] = {}
    for i, (product, spec) in enumerate(TRUTH.items()):
        grid = _pricing_grid(spec["price"])
        n_obs = int((frame["product"] == product).sum())
        profits = _posterior_profit_curve(
            beta, intercept, offset[:, i], alpha, grid, spec["cost"], n_obs, rng
        )
        mean_profit = profits.mean(axis=0)
        band = np.percentile(profits, [3, 97], axis=0)
        best = int(np.argmax(mean_profit))
        shares, argmax_range, mode_price, mode_share = _argmax_summary(grid, profits)
        flat = _flat_price_range(mean_profit, grid)
        edge_lo = mean_profit[0] / mean_profit[best]
        edge_hi = mean_profit[-1] / mean_profit[best]

        summaries[product] = {
            "peak_price": float(grid[best]),
            "peak_profit": float(mean_profit[best]),
            "mode_price": mode_price,
            "mode_share": mode_share,
            "argmax_lo": float(np.percentile(grid[profits.argmax(axis=1)], 10)),
            "argmax_hi": float(np.percentile(grid[profits.argmax(axis=1)], 90)),
        }

        print(f"\n  {product} (unit cost ${spec['cost']:.2f})")
        if i == 0:
            print(f"  {'price':>7s} {'mean profit':>11s} {'94% band':>18s}")
            for j in range(grid.size):
                print(
                    f"  ${grid[j]:.2f} {mean_profit[j]:11.1f} "
                    f"[{band[0, j]:6.1f}, {band[1, j]:6.1f}]"
                )
        print(f"  argmax price per draw: {shares}")
        print(f"  central 90% of draws peak in {argmax_range}")
        print(
            f"  flatness: mean profit stays within 5% of the peak "
            f"(${mean_profit[best]:.0f}/wk at ${grid[best]:.2f}) across\n"
            f"  ${flat.min():.2f}-${flat.max():.2f}; the grid edges hold "
            f"{edge_lo:.0%} and {edge_hi:.0%} of the peak"
        )

    print("\nPart 6 -- anchor: the point-estimate optimizer vs the full posterior")
    print("=" * 74)
    print(
        "  one line per product: the posterior-mean parameters collapse to\n"
        "  a single demand distribution per price and pick one best price;\n"
        "  the full posterior instead reports a spread of best prices"
    )
    for i, (product, spec) in enumerate(TRUTH.items()):
        grid = _pricing_grid(spec["price"])
        n_obs = int((frame["product"] == product).sum())
        mu_point = np.exp(
            float(intercept.mean())
            + float(offset[:, i].mean())
            + float(beta.mean()) * np.log(grid)
        )
        point_price, point_profit = _anchor_price(
            grid, mu_point, float(alpha.mean()), spec["cost"], n_obs, rng
        )
        mu_true = spec["mu"] * (grid / spec["price"]) ** BETA_TRUE
        truth_price, truth_profit = _anchor_price(
            grid, mu_true, ALPHA, spec["cost"], n_obs, rng
        )
        s = summaries[product]
        print(
            f"  {product:16s} point estimate says ${point_price:.2f} "
            f"(${point_profit:.0f}/wk); the posterior mode says "
            f"${s['mode_price']:.2f} ({s['mode_share']:.0%} of draws),\n"
            f"  {'':16s} 90% of draws peak in "
            f"${s['argmax_lo']:.2f}-${s['argmax_hi']:.2f}; the truth says "
            f"${truth_price:.2f} (${truth_profit:.0f}/wk)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Price elasticity from itemized rows (see module docstring)"
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write the case-study PNGs under docs/case-studies/images/ and exit",
    )
    parser.add_argument(
        "--pricing",
        action="store_true",
        help="price off the full posterior: profit over the candidate grid",
    )
    args = parser.parse_args()
    frame, prices = make_frame()
    if args.figures:
        figures(frame, prices)
        return
    model = fit(frame)
    if args.pricing:
        pricing_report(frame, model)
        return
    report(frame, prices, model)


if __name__ == "__main__":
    main()
