"""Sellout-time information gain: the same days, two estimation regimes.

Two sellers run the same product with the same batch size. One records only
how many units sold each day; on sold-out days that record is just a lower
bound on demand (the censored-demand default). The other records one extra
field, the time the product sold out.

Under a constant-rate assumption, a batch of size N that sells out at time
t under Poisson arrivals makes t an observation of the N-th arrival: an
Erlang (Gamma) likelihood on the day's rate. If the product never sells out,
that passage time is right-censored at the full window. This is the
first-passage framing assembled from Jain, Rudi and Wang (2015) and
Bensoussan and Guo (2015); no single paper owns it, so this example states
it as an explicit lightweight likelihood rather than library behavior.

The script builds one fixed set of synthetic days and fits three models to
it:

- Regime A, censored-only: sold-out rows contribute only
  P(demand >= prepared), the information content of the censored-demand
  default.
- Regime B, sellout-time informed: the same sold counts, plus the sellout
  time as an Erlang observation of the day's rate.
- Naive reference: a plain Normal likelihood on the sold counts, sellout
  rows read as exact demand. The reference floor for the profit ladder.

It then turns each posterior into a newsvendor quantity and prices the
policies against the true demand distribution. Run from the package root:

    uv run examples/sellout_time_gain.py

Pass --figures to write the case-study PNGs (posterior demand estimates
and expected-profit bars) to docs/case-studies/images/sellout-time-gain/:

    uv run --group plot examples/sellout_time_gain.py --figures

Everything here is self-contained (pymc, numpy, scipy): no library imports,
no dependency on the exposure composition, which is documented as unstable
in examples/exposure_demo.py. Matplotlib is imported only inside the
figures mode.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy import stats

RNG = np.random.default_rng(7)

MU_TRUE = 30.0  # true mean demand over a full window
ALPHA_TRUE = 6.0  # Gamma shape of the day-rate distribution: NB dispersion
PREPARED = 18  # batch size, also the censoring bound
N_DAYS = 80
PRICE, UNIT_COST = 5.0, 1.5
CRITICAL_RATIO = (PRICE - UNIT_COST) / PRICE  # 0.70 newsvendor ratio

DRAWS = 600


def simulate_days() -> dict[str, np.ndarray]:
    """Draw day rates, demands, and sellout passage times.

    The sellout time is the fraction of the window at which the PREPARED-th
    unit sold: PREPARED-th arrival time under rate ``lam`` per window,
    Gamma(PREPARED, rate=lam). Rows that never sell out carry the
    right-censored placeholder t = 1, which regime B does not use as data.
    """
    lam = RNG.gamma(ALPHA_TRUE, MU_TRUE / ALPHA_TRUE, size=N_DAYS)
    demand = RNG.poisson(lam)
    sold_out = demand >= PREPARED
    passage = RNG.gamma(PREPARED, 1.0 / np.maximum(lam, 1e-9))
    t = np.where(sold_out, passage, 1.0)
    sold = np.minimum(demand, PREPARED)
    return {"lam": lam, "sold": sold, "sold_out": sold_out, "t": t}


def _sample(model: pm.Model, seed: int):
    return pm.sample(
        draws=DRAWS,
        tune=DRAWS,
        chains=2,
        cores=2,
        random_seed=seed,
        target_accept=0.9,
        progressbar=False,
    )


def fit_censored(data: dict[str, np.ndarray]):
    sold, sold_out = data["sold"], data["sold_out"]
    with pm.Model() as model:
        intercept = pm.Normal("intercept", 0.0, 1.5)
        alpha = pm.HalfNormal("alpha", 10.0)
        mu = pm.math.exp(intercept)
        nb = pm.NegativeBinomial.dist(mu=mu, alpha=alpha)
        exact = pm.logp(nb, sold)
        # P(demand >= prepared) = 1 - CDF(prepared - 1), log-stable form
        surv = pm.math.log(-pm.math.expm1(pm.logcdf(nb, PREPARED - 1)))
        pm.Potential("obs", pt.where(sold_out, surv, exact).sum())
        idata = _sample(model, seed=11)
    return idata


def fit_sellout_time(data: dict[str, np.ndarray]):
    sold, sold_out, t = data["sold"], data["sold_out"], data["t"]
    with pm.Model() as model:
        intercept = pm.Normal("intercept", 0.0, 1.5)
        alpha = pm.HalfNormal("alpha", 10.0)
        mu = pm.math.exp(intercept)
        # latent per-day rate, Gamma-Poisson mixture: marginal is NB(mu, alpha)
        lam = pm.Gamma("lam", alpha=alpha, beta=alpha / mu, shape=N_DAYS)
        exact = pm.logp(pm.Poisson.dist(mu=lam), sold)
        # sellout day: passage time is Erlang(PREPARED, rate=lam)
        passage = pm.logp(pm.Gamma.dist(alpha=PREPARED, beta=lam), t)
        pm.Potential("obs", pt.where(sold_out, passage, exact).sum())
        idata = _sample(model, seed=23)
    return idata


def fit_naive(data: dict[str, np.ndarray]):
    """Naive reference: Normal likelihood on the sold counts as recorded.

    Same priors as the informed regimes, no censoring bound, no
    sellout-time information: a sellout row reads as exact demand. The
    scale prior mirrors the alpha prior family; the quantity uses the
    Normal quantile at the critical ratio, priced like the others.
    """
    sold = data["sold"]
    with pm.Model() as model:
        intercept = pm.Normal("intercept", 0.0, 1.5)
        sigma = pm.HalfNormal("sigma", 10.0)
        mu = pm.math.exp(intercept)
        pm.Normal("obs", mu=mu, sigma=sigma, observed=sold)
        idata = _sample(model, seed=5)
    return idata


def naive_row(idata_naive) -> dict:
    """Summarize the naive posterior into a comparison row."""
    post = idata_naive.posterior
    mu_draws = np.exp(post["intercept"].values.ravel())
    sigma_draws = post["sigma"].values.ravel()
    quantity = float(np.mean(stats.norm.ppf(CRITICAL_RATIO, mu_draws, sigma_draws)))
    return {
        "label": "naive",
        "mu": mu_draws.mean(),
        "mu_sd": mu_draws.std(),
        "sigma": sigma_draws.mean(),
        "quantity": quantity,
    }


def price_naive(row: dict, oracle_profit: float) -> dict:
    """Price the naive policy against the true demand distribution.

    Priced on its own seeded stream so the shared stream in
    ``price_rows`` keeps the existing censored-only, sellout-time, and
    oracle numbers unchanged.
    """
    row["profit"] = expected_profit(row["quantity"], np.random.default_rng(99))
    row["loss"] = oracle_profit - row["profit"]
    return row


def newsvendor_quantity(mu_draws: np.ndarray, alpha_draws: np.ndarray) -> float:
    """Mean over posterior draws of the NB quantile at the critical ratio."""
    p = alpha_draws / (alpha_draws + mu_draws)
    return float(np.mean(stats.nbinom.ppf(CRITICAL_RATIO, alpha_draws, p)))


def posterior_rows(idata_a, idata_b) -> list[dict]:
    """Summarize both posteriors into the comparison rows."""
    rows = []
    for label, idata in (("censored-only", idata_a), ("sellout-time", idata_b)):
        post = idata.posterior
        mu_draws = np.exp(post["intercept"].values.ravel())
        alpha_draws = post["alpha"].values.ravel()
        rows.append({
            "label": label,
            "mu": mu_draws.mean(),
            "mu_sd": mu_draws.std(),
            "alpha": alpha_draws.mean(),
            "quantity": newsvendor_quantity(mu_draws, alpha_draws),
        })
    return rows


def price_rows(rows: list[dict], oracle_quantity: float, rng: np.random.Generator):
    """Price each policy against the true demand distribution.

    Returns the oracle profit; each row gains ``profit`` and ``loss``.
    """
    oracle_profit = expected_profit(oracle_quantity, rng)
    for row in rows:
        row["profit"] = expected_profit(row["quantity"], rng)
        row["loss"] = oracle_profit - row["profit"]
    return oracle_profit


def make_figures(
    rows: list[dict],
    idata_a,
    idata_b,
    idata_naive,
    naive: dict,
    oracle_profit: float,
    out_dir: Path,
) -> None:
    """Write the case-study PNGs. Matplotlib is imported here only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure (a): posterior demand mean under both regimes plus the naive
    # reference, against the true mean.
    mu_a = np.exp(idata_a.posterior["intercept"].values.ravel())
    mu_b = np.exp(idata_b.posterior["intercept"].values.ravel())
    mu_n = np.exp(idata_naive.posterior["intercept"].values.ravel())
    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")

    def kde_fill(samples, color, label):
        """Draw a smooth kernel-density curve instead of a histogram."""
        grid = np.linspace(samples.min() - 1.0, samples.max() + 1.0, 300)
        density = stats.gaussian_kde(samples)(grid)
        ax.fill_between(grid, density, color=color, alpha=0.25)
        ax.plot(grid, density, color=color, linewidth=1.8, label=label)

    kde_fill(
        mu_n,
        "#5d7fa3",
        label=f"naive: mean {mu_n.mean():.1f}, sd {mu_n.std():.1f}",
    )
    kde_fill(
        mu_a,
        "#c8b7a6",
        label=f"censored-only: mean {mu_a.mean():.1f}, sd {mu_a.std():.1f}",
    )
    kde_fill(
        mu_b,
        "#6d9773",
        label=f"sellout-time: mean {mu_b.mean():.1f}, sd {mu_b.std():.1f}",
    )
    ax.axvline(MU_TRUE, color="black", linestyle="--", linewidth=1.2)
    ax.text(MU_TRUE + 0.5, ax.get_ylim()[1] * 0.95, f"true mean {MU_TRUE:.0f}")
    ax.set_xlabel("posterior demand mean over a full window")
    ax.set_ylabel("posterior density")
    ax.set_title("What the posterior knows about average daily demand")
    ax.legend()
    path_a = out_dir / "posterior-demand.png"
    fig.savefig(path_a, dpi=150)
    plt.close(fig)

    # Figure (b): expected profit per day under the true demand
    # distribution, as a four-bar ladder from the naive floor to the oracle.
    labels = ["naive", *[row["label"] for row in rows], "oracle"]
    profits = [naive["profit"], *[row["profit"] for row in rows], oracle_profit]
    colors = ["#5d7fa3", "#c8b7a6", "#6d9773", "#40513b"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    bars = ax.bar(labels, profits, color=colors, width=0.6)
    for bar, profit, row in zip(
        bars, profits, [naive, *rows, {"loss": 0.0}], strict=True
    ):
        loss_suffix = "" if row["loss"] == 0 else f"\nloss ${row['loss']:.2f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"${profit:.2f}{loss_suffix}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("expected profit per day ($)")
    ax.set_ylim(0, max(profits) * 1.18)
    ax.set_title("Pricing the policy ladder against the true demand distribution")
    path_b = out_dir / "expected-profit.png"
    fig.savefig(path_b, dpi=150)
    plt.close(fig)

    return path_a, path_b


def expected_profit(quantity: float, rng: np.random.Generator) -> float:
    """Profit of a fixed quantity under the true demand distribution."""
    demand = rng.negative_binomial(
        ALPHA_TRUE, ALPHA_TRUE / (ALPHA_TRUE + MU_TRUE), size=400_000
    )
    return float(np.mean(PRICE * np.minimum(demand, quantity) - UNIT_COST * quantity))


def run_figures() -> None:
    """Fit both regimes silently and write the case-study PNGs."""
    start = time.time()
    data = simulate_days()
    idata_a = fit_censored(data)
    idata_b = fit_sellout_time(data)
    idata_naive = fit_naive(data)
    rows = posterior_rows(idata_a, idata_b)
    oracle_quantity = newsvendor_quantity(np.array([MU_TRUE]), np.array([ALPHA_TRUE]))
    rng = np.random.default_rng(99)
    oracle_profit = price_rows(rows, oracle_quantity, rng)
    naive = price_naive(naive_row(idata_naive), oracle_profit)

    out_dir = (
        Path(__file__).resolve().parents[1]
        / "docs/case-studies/images/sellout-time-gain"
    )
    path_a, path_b = make_figures(
        rows, idata_a, idata_b, idata_naive, naive, oracle_profit, out_dir
    )
    print("Figures written (seeded, numbers match the text run):")
    for path in (path_a, path_b):
        print(f"  {path} ({path.stat().st_size / 1024:.0f} KB)")
    for row in rows + [{"label": "oracle", "profit": oracle_profit, "loss": 0.0}]:
        print(
            f"  {row['label']:14s} profit {row['profit']:.2f}  loss {row['loss']:.2f}"
        )
    print(
        f"  {'naive':14s} profit {naive['profit']:.2f}  loss {naive['loss']:.2f}"
        f"  (mu {naive['mu']:.2f}, sd {naive['mu_sd']:.2f},"
        f" quantity {naive['quantity']:.2f})"
    )
    print(f"\n  total runtime {time.time() - start:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures",
        action="store_true",
        help="write the case-study PNGs instead of the text report",
    )
    args = parser.parse_args()
    if args.figures:
        run_figures()
        return
    _main_text()


def _main_text() -> None:
    start = time.time()
    data = simulate_days()
    n_censored = int(data["sold_out"].sum())
    print("Sellout-time information gain: same days, two regimes")
    print("=" * 66)
    print(
        f"  {N_DAYS} simulated days, batch {PREPARED}, true demand"
        f" mean {MU_TRUE:.0f} (dispersion alpha {ALPHA_TRUE:.0f}),"
        f" {n_censored} sold-out days"
    )
    mean_t = data["t"][data["sold_out"]].mean()
    print(
        f"  sold-out days sold out on average {mean_t * 100:.0f}% through the window\n"
    )

    print("  fitting regime A: censored-only (sold counts, bounds on sellout days)")
    idata_a = fit_censored(data)
    print("  fitting regime B: sellout-time informed (adds the passage times)")
    idata_b = fit_sellout_time(data)

    rows = posterior_rows(idata_a, idata_b)
    oracle_quantity = newsvendor_quantity(np.array([MU_TRUE]), np.array([ALPHA_TRUE]))
    rng = np.random.default_rng(99)
    oracle_profit = price_rows(rows, oracle_quantity, rng)

    header = (
        f"  {'regime':14s} {'mu (sd)':16s} {'alpha':6s}"
        f" {'quantity':9s} {'profit':8s} {'loss':7s}"
    )
    print(header)
    for row in rows:
        print(
            f"  {row['label']:14s} {row['mu']:6.2f} ({row['mu_sd']:4.2f})"
            f"   {row['alpha']:5.2f} {row['quantity']:9.2f}"
            f" {row['profit']:8.2f} {row['loss']:7.2f}"
        )
    print(
        f"  {'oracle':14s} {MU_TRUE:6.2f} ( 0.00)   {ALPHA_TRUE:5.2f}"
        f" {oracle_quantity:9.2f} {oracle_profit:8.2f} {0.0:7.2f}"
    )

    loss_a, loss_b = rows[0]["loss"], rows[1]["loss"]
    if loss_a > 1e-9 and loss_b >= 0:
        share = 1.0 - loss_b / loss_a
        print(
            f"\n  sellout times eliminated {share * 100:.1f}% of the"
            " expected-profit loss on these days. Jain, Rudi and Wang"
            " (2015) report 76.1% eliminated in their numerical study;"
            " this simulation is an illustration of the mechanism, not a"
            " replication."
        )
    else:
        print("\n  regimes too close to separate a gain on this seed.")

    idata_naive = fit_naive(data)
    naive = price_naive(naive_row(idata_naive), oracle_profit)
    print("\n  naive reference route: plain Normal likelihood on the sold counts")
    print("  (no censoring bound, sellout rows read as exact demand)")
    print(
        f"    mu {naive['mu']:6.2f} ({naive['mu_sd']:4.2f})"
        f"   sigma {naive['sigma']:5.2f} {naive['quantity']:9.2f}"
        f" {naive['profit']:8.2f} {naive['loss']:7.2f}"
    )

    print(f"\n  total runtime {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
