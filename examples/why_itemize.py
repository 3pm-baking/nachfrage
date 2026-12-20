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

    uv run nachfrage/examples/why_itemize.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms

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
            item_rows.append(
                {
                    "day": d,
                    "product": product,
                    "sold": int(s),
                    "prepared": int(p),
                }
            )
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


def main() -> None:
    item, totals = make_frames()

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
        s_item = truth_score(fitted_plan[product], mu, PRICES[product], COSTS[product])
        s_split = truth_score(total_plan[product], mu, PRICES[product], COSTS[product])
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
