"""Small NumPy-only statistical helpers for two-group churn comparisons."""

import numpy as np


def churn_rate(churn):
    churn = np.asarray(churn, dtype=np.float64)
    if churn.size == 0:
        raise ValueError("cannot compute churn rate of an empty sample")
    return float(churn.mean())


def observed_difference(group_churn, rest_churn):
    """Difference in churn rate: group minus rest."""
    return churn_rate(group_churn) - churn_rate(rest_churn)


def bootstrap_difference(
    group_churn,
    rest_churn,
    n_boot=10_000,
    alpha=0.05,
    rng=None,
):
    """Bootstrap percentile interval for the difference in churn rates.

    Resampling binary rows with replacement from a group of size n with
    observed rate p is exactly equivalent to drawing a Binomial(n, p)
    count of churned users, so the bootstrap is both exact and vectorized.
    """
    rng = np.random.default_rng() if rng is None else rng
    group_churn = np.asarray(group_churn, dtype=np.float64)
    rest_churn = np.asarray(rest_churn, dtype=np.float64)

    n_group, n_rest = group_churn.size, rest_churn.size
    p_group, p_rest = group_churn.mean(), rest_churn.mean()

    group_counts = rng.binomial(n_group, p_group, size=n_boot)
    rest_counts = rng.binomial(n_rest, p_rest, size=n_boot)
    diffs = group_counts / n_group - rest_counts / n_rest

    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def permutation_test_difference(
    group_churn,
    rest_churn,
    n_perm=10_000,
    rng=None,
):
    """Two-sided permutation test for a difference in churn rates.

    Shuffling group labels and recomputing the churn-rate gap is, for binary
    outcomes, exactly drawing the number of churned users assigned to the
    group from a hypergeometric distribution. That gives the same null
    distribution without materializing 10,000 full permutations.
    """
    rng = np.random.default_rng() if rng is None else rng
    group_churn = np.asarray(group_churn, dtype=np.float64)
    rest_churn = np.asarray(rest_churn, dtype=np.float64)

    n_group, n_rest = group_churn.size, rest_churn.size
    n_total = n_group + n_rest
    total_churned = int(group_churn.sum() + rest_churn.sum())

    observed = abs(churn_rate(group_churn) - churn_rate(rest_churn))

    group_churned = rng.hypergeometric(
        ngood=total_churned,
        nbad=n_total - total_churned,
        nsample=n_group,
        size=n_perm,
    )
    null_diff = np.abs(group_churned / n_group - (total_churned - group_churned) / n_rest)
    extreme = int(np.sum(null_diff >= observed - 1e-12))
    p_value = (extreme + 1) / (n_perm + 1)
    return float(p_value)


def holm_correction(p_values):
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    p_values = np.asarray(p_values, dtype=np.float64)
    m = p_values.size
    if m == 0:
        return np.array([], dtype=np.float64)

    order = np.argsort(p_values)
    sorted_p = p_values[order]
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, p in enumerate(sorted_p):
        value = min(1.0, (m - rank) * p)
        running_max = max(running_max, value)
        adjusted[rank] = running_max

    result = np.empty(m, dtype=np.float64)
    result[order] = adjusted
    return result
