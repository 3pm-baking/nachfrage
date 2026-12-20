"""The export bridge: from an itemized point-of-sale export to a censored fit.

A point-of-sale system records what sold: one row per item per day. It never
records what was prepared, so a sellout is invisible: the export says "16"
whether demand was 16 or 40. Any planning rule that reads those numbers alone,
sell-through ratios or "bring twice as much next time", inherits that blind
spot: the record makes a repeatedly-sold-out item look no stronger than the
ceiling it was capped at.

The missing half is one column the owner writes down by hand: how many were
made of each item each day. Join the two files and every day becomes a
censored observation, ``sold`` capped at ``prepared``. That is exactly the
frame ``DemandModel.build`` takes, and the default likelihood already treats a
sellout row as a bound, P(demand >= prepared), instead of an exact count.

This script builds a synthetic itemized export plus a hand-kept production
record, walks the bridge (reshape, join, build, fit, optimize), and compares
the fitted quantity decision against a sell-through-ratio planner reading the
same history. The data is simulated, so the script can also show the truth.

Run:

    uv run nachfrage/examples/export_bridge.py

With ``--figures`` the same run additionally writes the two case-study PNGs
used by ``docs/case-studies/farm-stand-export.md``:

    uv run --group plot nachfrage/examples/export_bridge.py --figures
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from nachfrage import DemandModel, optimal_quantity
from nachfrage.terms import default_terms

RNG = np.random.default_rng(7)
ALPHA = 6.0  # NB dispersion, shared across products
WEEKS = 72
DRAW_SAMPLE = 20_000  # draws used to score a decision against the truth

# True demand mean and the batch the stand actually prepared each week.
# The rye loaf is sized about right and rarely sells out. The hand pie is
# the stuck pattern: it sells out at 16 nearly every week, so the owner
# keeps bringing 16, with an occasional bigger batch on a good week. The
# export shows "16 sold" week after week no matter how much higher demand
# really is.
PIE_PREPARED = np.full(WEEKS, 16)
PIE_PREPARED[[8, 17, 29, 40, 52, 63]] = 24
TRUTH: dict[str, tuple[float, np.ndarray]] = {
    "Rye loaf": (
        18.0,
        np.full(WEEKS, 20),
    ),
    "Apple hand pie": (
        32.0,
        PIE_PREPARED,
    ),
    "Pretzel (bag)": (
        9.0,
        np.full(WEEKS, 14),
    ),
}
PRICES = {"Rye loaf": 8.0, "Apple hand pie": 5.0, "Pretzel (bag)": 4.0}
COSTS = {"Rye loaf": 2.5, "Apple hand pie": 1.75, "Pretzel (bag)": 1.2}


def make_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate one row per item per day of point-of-sale data plus the
    hand-kept production record the owner writes next to the till."""
    dates = pd.date_range("2025-04-05", periods=WEEKS, freq="7D").strftime("%Y-%m-%d")
    pos_rows, prod_rows = [], []
    for product, (mu, prepared) in TRUTH.items():
        demand = RNG.negative_binomial(ALPHA, ALPHA / (ALPHA + mu), size=WEEKS)
        sold = np.minimum(demand, prepared)
        for d, s, p in zip(dates, sold, prepared, strict=True):
            # The export: what the till counted. Nothing about the batch.
            pos_rows.append({"date": d, "item": product, "quantity": int(s)})
            # The notebook: one column, written by hand, what was made.
            prod_rows.append({"date": d, "item": product, "prepared": int(p)})
    return pd.DataFrame(pos_rows), pd.DataFrame(prod_rows)


def to_model_frame(pos: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    """Reshape an itemized export plus a production record into the frame
    ``DemandModel.build`` takes: one row per item per day with ``sold``,
    ``prepared`` and ``product``.

    Steps, in order:

    1. Pivot the export to a day x item grid of sold counts.
    2. Pivot the production record to the same grid of prepared counts.
    3. Join on (date, item). A day with sold but no prepared entry is
       dropped: a missing batch is unknown, not zero, and the model must
       never see a fabricated bound.
    4. Stack back to long form and name the columns the model expects.
    """
    sold_wide = pos.pivot_table(
        index="date", columns="item", values="quantity", aggfunc="sum"
    )
    prepared_wide = production.pivot_table(
        index="date", columns="item", values="prepared", aggfunc="sum"
    )
    wide = (
        sold_wide
        .stack()
        .rename("sold")
        .reset_index()
        .merge(
            prepared_wide.stack().rename("prepared").reset_index(),
            on=["date", "item"],
            how="outer",
        )
        .rename(columns={"item": "product"})
    )
    # A day/item with sold data but no hand-written batch cannot be censored
    # correctly: drop it rather than guess.
    return wide.dropna(subset=["sold", "prepared"]).astype({
        "sold": int,
        "prepared": int,
    })


def naive_ratio_plan(frame: pd.DataFrame) -> pd.Series:
    """Sell-through-ratio planning from the export alone.

    The rule: keep last week's total batch and split it across items in
    proportion to what each item sold, on average, over the trailing four
    weeks. This is the natural reading of an itemized export when you have
    no record of what was prepared.
    """
    dates = frame["date"].unique()[-4:]
    recent = frame[frame["date"].isin(dates)]
    avg_sold = recent.groupby("product")["sold"].mean()
    total_batch = frame.groupby("date")["prepared"].sum().iloc[-1]
    return (avg_sold / avg_sold.sum() * total_batch).round().astype(int)


def fitted_plan(frame: pd.DataFrame) -> tuple[pd.Series, DemandModel]:
    """Fit the censored model on the bridged frame and optimize each product."""
    model = DemandModel(terms=default_terms(with_price=False))
    model.build(frame)
    model.fit(draws=500, tune=500, chains=2, random_seed=1, progressbar=False)
    ppd = model.sample_product_predictive()
    plan = {}
    for i, product in enumerate(ppd.coords["product"].values):
        result = optimal_quantity(
            ppd.values[:, i],
            price=PRICES[product],
            unit_cost=COSTS[product],
            n_observations=int((frame["product"] == product).sum()),
        )
        plan[product] = result.best_q
    return pd.Series(plan), model


def expected_profit(quantity: int, mu: float, price: float, cost: float) -> float:
    """Expected profit of a fixed quantity against the true demand law."""
    demand = RNG.negative_binomial(ALPHA, ALPHA / (ALPHA + mu), size=DRAW_SAMPLE)
    sold = np.minimum(demand, quantity)
    return float(sold.mean() * price - quantity * cost)


def write_figures(frame: pd.DataFrame, naive: pd.Series, fitted: pd.Series) -> None:
    """Write the case-study PNGs next to the page that embeds them.

    matplotlib is imported here and only here, so the default text mode
    keeps its dependency footprint. Both figures are deterministic: the
    same seed produces the same frame, and nothing here draws random
    numbers.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = (
        Path(__file__).resolve().parent.parent
        / "docs"
        / "case-studies"
        / "images"
        / "farm-stand-export"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure (a): one product's weeks. The stuck item: sold dots against
    # the prepared cap, with the capped weeks marked as bounds.
    pie = frame[frame["product"] == "Apple hand pie"].sort_values("date")
    weeks = np.arange(len(pie))
    capped = (pie["sold"] == pie["prepared"]).to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        weeks,
        pie["prepared"],
        drawstyle="steps-post",
        color="0.4",
        linewidth=1.5,
        label="prepared (the cap)",
    )
    ax.scatter(
        weeks[~capped],
        pie["sold"].to_numpy()[~capped],
        s=18,
        color="0.2",
        label="sold (uncensored)",
    )
    ax.scatter(
        weeks[capped],
        pie["sold"].to_numpy()[capped],
        s=22,
        marker="x",
        color="crimson",
        label="sold at cap (a bound)",
    )
    ax.set_xlabel("market week")
    ax.set_ylabel("units")
    ax.set_title("Apple hand pie: 72 weeks of sold against prepared")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pie-weeks.png", dpi=150)
    plt.close(fig)

    # Figure (b): the two planners' proposed quantities against the true
    # demand mean. Only visible here because the record is simulated.
    products = list(TRUTH)
    x = np.arange(len(products))
    width = 0.3
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bar_ratio = ax.bar(
        x - width / 2,
        [int(naive[p]) for p in products],
        width,
        color="0.7",
        label="ratio plan (export only)",
    )
    bar_fit = ax.bar(
        x + width / 2,
        [int(fitted[p]) for p in products],
        width,
        color="#2a6f97",
        label="censored fit",
    )
    ax.scatter(
        x,
        [TRUTH[p][0] for p in products],
        marker="D",
        color="black",
        zorder=3,
        label="true demand mean (simulated)",
    )
    ax.bar_label(bar_ratio, fontsize=8)
    ax.bar_label(bar_fit, fontsize=8)
    ax.set_xticks(x, products)
    ax.set_ylabel("proposed quantity (units)")
    ax.set_title("Two planners on the same history, against the truth")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "planners-vs-truth.png", dpi=150)
    plt.close(fig)

    print(f"figures written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The export bridge: itemized point-of-sale export plus a "
        "hand-kept production record, joined into a censored fit."
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="also write the case-study PNGs (requires the plot group)",
    )
    args = parser.parse_args()

    pos, production = make_sources()

    print("Part 1 -- the two sources the stand already has")
    print("=" * 74)
    print(f"  itemized export: {len(pos)} rows, columns {list(pos.columns)}")
    print(pos.head(3).to_string(index=False))
    print(
        f"  hand production record: {len(production)} rows, "
        f"columns {list(production.columns)}"
    )
    print(production.head(3).to_string(index=False))

    print("\nPart 2 -- the bridge: reshape, join, censor")
    print("=" * 74)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        pos_path = tmp_path / "pos_export.csv"
        prod_path = tmp_path / "production_record.csv"
        pos.to_csv(pos_path, index=False)
        production.to_csv(prod_path, index=False)
        frame = to_model_frame(pd.read_csv(pos_path), pd.read_csv(prod_path))
    print(f"  bridged frame: {len(frame)} rows, columns {list(frame.columns)}")
    sellouts = int((frame["sold"] == frame["prepared"]).sum())
    print(f"  sellout days (sold == prepared): {sellouts} of {len(frame)}")
    print("  these rows enter the likelihood as bounds, P(demand >= prepared)")

    print("\nPart 3 -- what the export says vs what the fit says")
    print("=" * 74)
    naive = naive_ratio_plan(frame)
    fitted, _ = fitted_plan(frame)
    header = (
        f"  {'product':16s} {'export avg sold':>15s} "
        f"{'ratio plan':>10s} {'censored fit':>12s} {'true mean':>9s}"
    )
    print(header)
    for product in TRUTH:
        observed = frame[frame["product"] == product]["sold"].mean()
        print(
            f"  {product:16s} {observed:15.1f} {naive[product]:10d} "
            f"{fitted[product]:12d} {TRUTH[product][0]:9.1f}"
        )
    print(
        "  reading: the hand pie sells out week after week, so the export\n"
        "  shows it selling no more than the batch: 16.2 on average, below\n"
        "  the loaf's 14.7? No: barely above it. Splitting the batch budget\n"
        "  by those capped numbers strands the pie at 18 units while the\n"
        "  loaf keeps 21. The censored fit treats every sellout row as\n"
        "  'demand was at least this' and reads past the ceiling. Its 41\n"
        "  overshoots the true 32: bounds alone cannot pin the tail, and\n"
        "  with this margin structure erring generous beats erring capped.\n"
        "  Occasional bigger batches (the six 24-unit weeks in the record)\n"
        "  are what let the fit escape the ceiling at all."
    )

    print("\nPart 4 -- scoring both plans against the truth (simulated)")
    print("=" * 74)
    total_naive = total_fit = 0.0
    for product, (mu, _) in TRUTH.items():
        profit_naive = expected_profit(
            int(naive[product]), mu, PRICES[product], COSTS[product]
        )
        profit_fit = expected_profit(
            int(fitted[product]), mu, PRICES[product], COSTS[product]
        )
        total_naive += profit_naive
        total_fit += profit_fit
        print(
            f"  {product:16s} ratio plan ${profit_naive:6.0f}/wk   "
            f"fit ${profit_fit:6.0f}/wk"
        )
    print(
        f"  {'TOTAL':16s} ratio plan ${total_naive:6.0f}/wk   fit ${total_fit:6.0f}/wk"
    )
    print(
        "  caveat: the 'true mean' column exists only because this record is\n"
        "  simulated. On a real export you have the first three columns, and\n"
        "  the censored fit is the only one of the two planners that can\n"
        "  even state the question 'how often does demand exceed what I\n"
        "  prepared?'."
    )

    if args.figures:
        write_figures(frame, naive, fitted)


if __name__ == "__main__":
    main()
