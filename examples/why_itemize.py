"""Why itemize: what per-product rows unlock that daily totals cannot.

A point-of-sale system can hand over two grains of the same history: daily
totals (one row per day, units or dollars) and itemized rows (one row per
item per day). Both describe the same sales. This script runs the same
underlying demand through both grains and shows where they separate.

At the total grain the day looks healthy even when one product sold out
behind another's leftovers, and the model's decision inputs do not exist:
``DemandModel.build`` takes ``sold`` and ``prepared`` per product row
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/models.py),
so a total cannot be turned into per-product bake quantities without an
allocation rule the model never sees. At the itemized grain every row is
censored at its own ``prepared``, sellouts are detected per product, the
hierarchical term pools a thin product against the busy ones
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/terms.py),
and ``optimal_quantity`` answers one product at a time
(https://github.com/3pm-baking/nachfrage/blob/main/src/nachfrage/decision.py).

The data is simulated, so the script can also score each plan against the
truth it was generated from.

Run:

    uv run examples/why_itemize.py

Add ``--figures`` to write the two case-study PNGs
(docs/case-studies/images/why-itemize/) instead of printing the text
report:

    uv run --group plot examples/why_itemize.py --figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms

FIGURE_DIR = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "case-studies"
    / "images"
    / "why-itemize"
)

RNG = np.random.default_rng(19)
SCORE_RNG = np.random.default_rng(2024)
ALPHA = 6.0  # NB dispersion, shared across products
DRAW_SAMPLE = 100_000  # draws used to score a plan against the truth

# The stand: a strong seller that is chronically under-prepared, a steady
# middle product, and a new item with a short history. True demand means
# and what was actually prepared each day:
#   - "Seed loaf" wants ~34, gets 26: sells out most days.
#   - "Rustic tart" wants ~14, gets 20: rarely sells out.
#   - "Anise cookie" wants ~5, gets 10: brand new, 14 days of history,
#     and over-prepared, so it is the main source of waste.
DAYS = 52
TRUTH: dict[str, tuple[float, np.ndarray, int]] = {
    "Seed loaf": (34.0, np.full(DAYS, 26), DAYS),
    "Rustic tart": (14.0, np.full(DAYS, 20), DAYS),
    "Anise cookie": (5.0, np.full(DAYS, 10), 14),
}
PRICES = {"Seed loaf": 7.0, "Rustic tart": 5.0, "Anise cookie": 3.0}
COSTS = {"Seed loaf": 2.0, "Rustic tart": 1.6, "Anise cookie": 0.9}


def nb_draws(mu: float, size: int) -> np.ndarray:
    """Draw demand from the true NegativeBinomial law of one product."""
    return RNG.negative_binomial(ALPHA, ALPHA / (ALPHA + mu), size=size)


def make_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate the same demand twice: itemized rows and daily totals.

    Both frames come from the identical demand draws. The itemized frame is
    what an itemized point-of-sale export joined with a production record
    looks like (for the reshape itself, see ``export_bridge.py``). The
    totals frame is what the same history looks like after it has been
    collapsed to one row per day.
    """
    item_rows = []
    for product, (mu, prepared, n_days) in TRUTH.items():
        demand = nb_draws(mu, DAYS)[:n_days]
        prep = prepared[:n_days]
        sold = np.minimum(demand, prep)
        for d, s, p in zip(range(n_days), sold, prep, strict=True):
            item_rows.append({
                "day": d,
                "product": product,
                "sold": int(s),
                "prepared": int(p),
            })
    item = pd.DataFrame(item_rows)
    # The daily-total view: sum both columns across products per day.
    totals = item.groupby("day")[["sold", "prepared"]].sum().reset_index()
    totals["product"] = "Everything"
    return item, totals


def fit_model(frame: pd.DataFrame, seed: int) -> DemandModel:
    """Fit the default censored model on either grain."""
    model = DemandModel(terms=default_terms(with_price=False))
    model.build(frame)
    model.fit(draws=400, tune=400, chains=2, random_seed=seed, progressbar=False)
    return model


def truth_score(
    quantity: int, mu: float, price: float, cost: float
) -> dict[str, float]:
    """Expected sold, waste, lost sales and profit of a fixed quantity
    against the true demand law."""
    demand = nb_draws(mu, DRAW_SAMPLE)
    sold = np.minimum(demand, quantity)
    waste = np.maximum(quantity - demand, 0)
    lost = np.maximum(demand - quantity, 0)
    return {
        "sold": float(sold.mean()),
        "waste": float(waste.mean()),
        "lost": float(lost.mean()),
        "profit": float(sold.mean() * price - quantity * cost),
    }


def build_results() -> dict:
    """Run both grains end to end: frames, fits, plans, scores.

    All randomness flows from the module seeds in a fixed call order, so
    every run reproduces the same numbers and the same figures.
    """
    item, totals = make_frames()
    item_model = fit_model(item, seed=19)
    total_model = fit_model(totals, seed=23)
    item_ppd = item_model.sample_product_predictive()
    total_ppd = total_model.sample_product_predictive()

    # Itemized plan: one optimized quantity per product.
    fitted_plan: dict[str, int] = {}
    fitted_mean: dict[str, float] = {}
    for i, product in enumerate(item_ppd.coords["product"].values):
        result = optimal_quantity(
            item_ppd.values[:, i],
            price=PRICES[product],
            unit_cost=COSTS[product],
            n_observations=TRUTH[product][2],
        )
        fitted_plan[product] = int(result.best_q)
        fitted_mean[product] = float(item_ppd.values[:, i].mean())

    # Total plan: one optimized quantity for the whole day, then the only
    # allocation that needs no item-level knowledge: equal thirds.
    total_q = optimal_quantity(
        total_ppd.values[:, 0],
        price=7.0,
        unit_cost=2.0,
    ).best_q
    split_q = int(np.round(total_q / 3))
    total_plan = dict.fromkeys(TRUTH, split_q)

    scores = {}
    for product, (mu, _, _) in TRUTH.items():
        s_item = truth_score(fitted_plan[product], mu, PRICES[product], COSTS[product])
        s_split = truth_score(total_plan[product], mu, PRICES[product], COSTS[product])
        scores[product] = (s_item, s_split)
    return {
        "item": item,
        "totals": totals,
        "fitted_plan": fitted_plan,
        "fitted_mean": fitted_mean,
        "total_plan": total_plan,
        "total_q": int(total_q),
        "split_q": split_q,
        "scores": scores,
    }


def figures(results: dict) -> None:
    """Write the case-study PNGs. Matplotlib is imported here only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    products = list(TRUTH)
    true_mu = [TRUTH[p][0] for p in products]
    item_plan = [results["fitted_plan"][p] for p in products]
    split_plan = [results["total_plan"][p] for p in products]
    x = np.arange(len(products))
    width = 0.27

    def annotate(ax, rects):
        for rect in rects:
            ax.annotate(
                f"{rect.get_height():.0f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )

    # Figure 1: plan quantities per product vs the equal split and truth.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    b1 = ax.bar(x - width, true_mu, width, label="true mean demand")
    b2 = ax.bar(x, item_plan, width, label="itemized plan")
    b3 = ax.bar(x + width, split_plan, width, label="equal split of the total")
    for bars in (b1, b2, b3):
        annotate(ax, bars)
    ax.set_xticks(x, products)
    ax.set_ylabel("units per day")
    ax.set_title(
        "Plans for the same history: itemized rows give each product its\n"
        "own quantity; the daily total can only be split into equal thirds"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "plan-quantities.png", dpi=150)
    plt.close(fig)

    # Figure 2: daily loss decomposition (lost sales vs waste), both plans.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lost_split = [results["scores"][p][1]["lost"] for p in products]
    waste_split = [results["scores"][p][1]["waste"] for p in products]
    lost_item = [results["scores"][p][0]["lost"] for p in products]
    waste_item = [results["scores"][p][0]["waste"] for p in products]
    b1 = ax.bar(
        x - width / 2, lost_split, width, color="#c44e52", label="lost sales, split"
    )
    ax.bar(
        x - width / 2,
        waste_split,
        width,
        bottom=lost_split,
        color="#dd8452",
        label="waste, split",
    )
    b3 = ax.bar(
        x + width / 2, lost_item, width, color="#4c72b0", label="lost sales, itemized"
    )
    ax.bar(
        x + width / 2,
        waste_item,
        width,
        bottom=lost_item,
        color="#8cb3e0",
        label="waste, itemized",
    )
    for b, ls, ws in ((b1, lost_split, waste_split), (b3, lost_item, waste_item)):
        for rect, lost, waste in zip(b, ls, ws, strict=True):
            ax.annotate(
                f"{lost:.1f}+{waste:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, lost + waste),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(x, products)
    ax.set_ylabel("units per day")
    ax.set_ylim(0, 24)
    ax.set_title(
        "Daily loss under each plan: lost sales plus waste, units per day\n"
        "(the equal split starves the loaf and pads the cookie)"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "daily-loss-decomposition.png", dpi=150)
    plt.close(fig)
    print(f"wrote 2 figures to {FIGURE_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write the case-study PNGs instead of printing the text report",
    )
    args = parser.parse_args()
    results = build_results()
    if args.figures:
        figures(results)
        return

    item = results["item"]
    totals = results["totals"]

    print("Part 1 -- the same demand at two grains")
    print("=" * 74)
    print(f"  itemized frame: {len(item)} rows (one per product per day)")
    print(item.head(3).to_string(index=False))
    print(f"  daily totals frame: {len(totals)} rows (one per day)")
    print(totals.head(3).to_string(index=False))

    print("\nPart 2 -- sellouts: visible per product, hidden in the total")
    print("=" * 74)
    item_sellouts = int((item["sold"] == item["prepared"]).sum())
    total_sellouts = int((totals["sold"] == totals["prepared"]).sum())
    print(f"  itemized sellout rows (sold == prepared): {item_sellouts}")
    print(f"  days where the TOTAL itself hits its bound: {total_sellouts}")
    # A day where the loaf sold out but the cookie had leftovers.
    mask = (item["product"] == "Seed loaf") & (item["sold"] == item["prepared"])
    day = int(item.loc[mask, "day"].iloc[0])
    rows = item[item["day"] == day]
    tot = totals[totals["day"] == day].iloc[0]
    print(f"  example: day {day}, the loaf sells out")
    for r in rows.itertuples():
        print(f"    itemized: {r.product:13s} sold {r.sold:3d} of {r.prepared:3d}")
    print(f"    total:    {'Everything':13s} sold {tot.sold:3d} of {tot.prepared:3d}")
    gap = int(tot.prepared - tot.sold)
    print(f"  the total row is {gap} units short of its bound: a")
    print("  healthy-looking day that hides a sellout the itemized rows")
    print("  state directly.")

    print("\nPart 3 -- two fits on the same history")
    print("=" * 74)
    fitted_plan = results["fitted_plan"]
    fitted_mean = results["fitted_mean"]
    total_plan = results["total_plan"]
    total_q = results["total_q"]
    split_q = results["split_q"]

    print("  fitted demand mean per product (itemized fit):")
    for product in TRUTH:
        raw = item[item["product"] == product]["sold"].mean()
        print(
            f"    {product:13s} raw sold mean {raw:5.1f}   "
            f"fitted mean {fitted_mean[product]:5.1f}   "
            f"true mean {TRUTH[product][0]:5.1f}"
        )
    print("  the loaf's raw mean sits at its cap; the censored fit reads")
    print("  past it. The cookie has only 14 rows, and the hierarchical")
    print("  term pulls its offset toward the shared level instead of")
    print("  riding its own noise.")
    print(f"  total-grain fit: optimal batch {total_q} units/day,")
    print(f"  allocated by equal split: {split_q} per product")

    print("\nPart 4 -- scoring both plans against the truth (simulated)")
    print("=" * 74)
    header = (
        f"  {'product':13s} {'true mu':>7s} {'item Q':>6s} {'split Q':>7s} "
        f"{'waste item':>10s} {'waste split':>11s} {'lost item':>9s} "
        f"{'lost split':>10s}"
    )
    print(header)
    total_profit_item = total_profit_split = 0.0
    for product, (mu, _, _) in TRUTH.items():
        s_item, s_split = results["scores"][product]
        total_profit_item += s_item["profit"]
        total_profit_split += s_split["profit"]
        print(
            f"  {product:13s} {mu:7.1f} {fitted_plan[product]:6d} "
            f"{total_plan[product]:7d} {s_item['waste']:10.1f} "
            f"{s_split['waste']:11.1f} {s_item['lost']:9.1f} "
            f"{s_split['lost']:10.1f}"
        )
    print(
        f"  {'TOTAL':13s} {'':7s} {'':6s} {'':7s} {'':10s} {'':11s} {'':9s} "
        f"profit ${total_profit_item:5.0f} vs ${total_profit_split:5.0f} per day"
    )
    print(
        "  reading: the total grain answers 'how big should my whole batch\n"
        "  be', and its fit does that fine. It cannot answer 'how much of\n"
        "  the batch is the loaf': every allocation is a rule made outside\n"
        "  the model, and the only rule that needs no item knowledge, the\n"
        "  equal split, starves the product that sells out and pads the\n"
        "  product that wastes. The itemized fit optimizes each product\n"
        "  against its own censored history, so the waste column moves\n"
        "  from the slow item to almost nobody."
    )
    print(
        "  caveat: the 'true mu' column exists only because this record is\n"
        "  simulated. On a real export you compare the plans, not their\n"
        "  scores against truth; the structural point stands either way:\n"
        "  the total grain never produces per-product quantities at all."
    )


if __name__ == "__main__":
    main()
