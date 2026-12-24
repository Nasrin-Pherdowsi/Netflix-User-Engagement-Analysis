"""Churn association analysis: three pre-specified questions, one-vs-rest.

Questions chosen before looking at results:
  1. Does churn differ by subscription plan?
  2. Does churn differ by primary device?
  3. Does churn differ by recommendation click rate band?

Decision rules fixed before looking at results:
  * smallest difference worth acting on: 2 percentage points
  * minimum group size: 1,000 users
  * significance level: 0.05, after Holm correction across all tests
"""

import os

import numpy as np

from src.analysis.stats import (
    bootstrap_difference,
    churn_rate,
    holm_correction,
    observed_difference,
    permutation_test_difference,
)

MIN_EFFECT = 0.02
MIN_GROUP_SIZE = 1000
ALPHA = 0.05
N_RESAMPLES = 10_000
SEED = 42

CLICK_BANDS = (
    ("Low (0-24)", 0, 24),
    ("Medium (25-49)", 25, 49),
    ("High (50-74)", 50, 74),
    ("Very high (75-100)", 75, 100),
)

QUESTIONS = (
    ("Subscription plan", "subscription_type"),
    ("Primary device", "primary_device"),
    ("Recommendation click rate", "click_rate_band"),
)


def add_click_rate_band(clean):
    """Attach a recommendation click rate band to a structured array."""
    rates = clean["recommendation_click_rate"]
    band = np.full(len(clean), "", dtype="U20")
    for label, low, high in CLICK_BANDS:
        mask = (rates >= low) & (rates <= high)
        band[mask] = label
    if np.any(band == ""):
        raise ValueError("recommendation_click_rate outside 0-100")
    dtype = clean.dtype.descr + [("click_rate_band", "U20")]
    extended = np.empty(len(clean), dtype=dtype)
    for name in clean.dtype.names:
        extended[name] = clean[name]
    extended["click_rate_band"] = band
    return extended


def group_order(column, bands=None):
    values = [str(v) for v in np.unique(column)]
    if bands is not None:
        order = [label for label, _, _ in bands]
        return [v for v in order if v in values] + [v for v in values if v not in order]
    if set(values) == {"Basic", "Standard", "Premium"}:
        return ["Basic", "Standard", "Premium"]
    if set(values) == {"Laptop", "Mobile", "Smart TV", "Tablet"}:
        return ["Laptop", "Mobile", "Smart TV", "Tablet"]
    return values


def analyse_churn(clean, seed=SEED):
    """Summarise groups and test each group against everyone else."""
    data = add_click_rate_band(clean)
    churn = data["churned"].astype(np.float64)
    rng = np.random.default_rng(seed)

    rows = []
    for question, column in QUESTIONS:
        bands = CLICK_BANDS if column == "click_rate_band" else None
        for group in group_order(data[column], bands=bands):
            mask = data[column] == group
            group_churn = churn[mask]
            rest_churn = churn[~mask]
            n_group = int(mask.sum())
            n_rest = int((~mask).sum())
            row = {
                "question": question,
                "group": group,
                "n": n_group,
                "churned": int(group_churn.sum()),
                "churn_rate": churn_rate(group_churn),
                "rest_n": n_rest,
                "rest_churn_rate": churn_rate(rest_churn) if n_rest else np.nan,
                "diff": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "p_raw": np.nan,
                "p_holm": np.nan,
                "decision": "Too small to test",
            }
            if n_group >= MIN_GROUP_SIZE and n_rest >= MIN_GROUP_SIZE:
                diff = observed_difference(group_churn, rest_churn)
                ci_low, ci_high = bootstrap_difference(
                    group_churn, rest_churn, n_boot=N_RESAMPLES, alpha=ALPHA, rng=rng
                )
                p_raw = permutation_test_difference(
                    group_churn, rest_churn, n_perm=N_RESAMPLES, rng=rng
                )
                row.update(
                    diff=diff,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    p_raw=p_raw,
                )
            rows.append(row)

    tested = [i for i, r in enumerate(rows) if not np.isnan(r["p_raw"])]
    adjusted = holm_correction([rows[i]["p_raw"] for i in tested])
    for i, p_adj in zip(tested, adjusted):
        rows[i]["p_holm"] = float(p_adj)
        significant = p_adj < ALPHA
        large_enough = abs(rows[i]["diff"]) >= MIN_EFFECT
        if significant and large_enough:
            direction = "higher" if rows[i]["diff"] > 0 else "lower"
            rows[i]["decision"] = (
                f"Act: churn is {abs(rows[i]['diff']) * 100:.1f} pp {direction} than rest"
            )
        elif significant:
            rows[i]["decision"] = "Significant but below 2 pp threshold"
        else:
            rows[i]["decision"] = "No clear difference"

    return rows


def format_report(rows):
    lines = []
    lines.append(
        f"Rules: min effect = {MIN_EFFECT * 100:.0f} pp, "
        f"min group size = {MIN_GROUP_SIZE}, alpha = {ALPHA}, "
        f"resamples = {N_RESAMPLES}, Holm-corrected across {len(rows)} tests"
    )
    lines.append("")
    for question in dict.fromkeys(r["question"] for r in rows):
        lines.append(question)
        lines.append(
            f"{'Group':<22}{'N':>7}{'Churned':>9}{'Rate':>8}"
            f"{'Diff pp':>10}{'95% CI pp':>18}{'p raw':>10}{'p Holm':>10}  Decision"
        )
        for r in rows:
            if r["question"] != question:
                continue
            ci = f"[{r['ci_low'] * 100:+.2f}, {r['ci_high'] * 100:+.2f}]"
            lines.append(
                f"{r['group']:<22}{r['n']:>7}{r['churned']:>9}"
                f"{r['churn_rate'] * 100:>7.2f}%{r['diff'] * 100:>+10.2f}"
                f"{ci:>18}{r['p_raw']:>10.4f}{r['p_holm']:>10.4f}  {r['decision']}"
            )
        lines.append("")
    return "\n".join(lines)


def plot_differences(rows, output_path):
    """One forest chart of group-vs-rest churn differences with 95% CIs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tested = [r for r in rows if not np.isnan(r["diff"])]
    labels = [f"{r['question']}: {r['group']}" for r in tested]
    diffs = np.array([r["diff"] for r in tested]) * 100
    lows = np.array([r["ci_low"] for r in tested]) * 100
    highs = np.array([r["ci_high"] for r in tested]) * 100
    errors = np.vstack([diffs - lows, highs - diffs])
    acts = np.array([r["decision"].startswith("Act") for r in tested])

    y = np.arange(len(tested))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(tested) + 1.8))
    ax.axvline(0, color="black", linewidth=1)
    ax.axvspan(-MIN_EFFECT * 100, MIN_EFFECT * 100, color="grey", alpha=0.15,
               label="±2 pp minimum effect")
    colors = np.where(acts, "#c0392b", "#2c3e50")
    for i in range(len(tested)):
        ax.errorbar(
            diffs[i], y[i], xerr=errors[:, i : i + 1], fmt="o",
            color=colors[i], capsize=3, markersize=5,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Churn rate difference vs rest (percentage points, 95% bootstrap CI)")
    ax.set_title("Churn differences by group (Holm-corrected, alpha = 0.05)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    from src.preprocessing.preprocess import preprocess_dataset

    clean, _ = preprocess_dataset()
    rows = analyse_churn(clean)
    print(format_report(rows))
    plot_differences(rows, os.path.join("figures", "churn_differences.png"))
    return rows


if __name__ == "__main__":
    main()
