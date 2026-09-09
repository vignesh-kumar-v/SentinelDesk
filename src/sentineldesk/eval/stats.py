"""Small statistics helpers, written out so the reported intervals are inspectable."""

from __future__ import annotations

import math
import random


def wilson_interval(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Not the normal approximation. With ~150 held-out tickets and a win-rate that may
    land near 0 or 1, the normal approximation produces intervals that run past the
    [0, 1] boundary and understates uncertainty exactly where this benchmark is most
    likely to sit. Wilson stays inside the boundary and is well behaved at small n.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_sided_binomial_p(successes: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial test against p0.

    Exact rather than a normal-approximation z-test: at n in the low hundreds with a
    proportion near the boundary, the approximation's p-value is not trustworthy, and
    this benchmark's whole value depends on the honesty of that number.
    """
    if n == 0:
        return 1.0

    def pmf(k: int) -> float:
        return math.comb(n, k) * p0**k * (1 - p0) ** (n - k)

    observed = pmf(successes)
    # Sum every outcome at least as extreme as the observed one, with a relative
    # tolerance so floating-point noise does not exclude the symmetric partner.
    total = sum(pmf(k) for k in range(n + 1) if pmf(k) <= observed * (1 + 1e-9))
    return min(1.0, total)


def _normal_sf(z: float) -> float:
    """Upper-tail probability of the standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _average_ranks(values: list[float]) -> list[float]:
    """Ranks starting at 1, with tied values sharing their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def wilcoxon_signed_rank(xs: list[float], ys: list[float]) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired samples.

    The arena's binomial test throws away almost everything it measures: it reduces
    each ticket to win/loss/tie and then discards the ties, so 149 paired rubric
    scores collapse to a coin-flip count over the decisive subset. This test keeps
    the per-ticket magnitude, and pairs each response with the *other arm's response
    to the same ticket*, which removes between-ticket difficulty as a source of
    variance. That pairing is why it is more powerful on the same data.

    Signed-rank rather than a paired t-test because rubric scores are ordinal points
    on a fixed scale, not measurements from a continuous distribution.

    Zero differences are dropped (Wilcoxon's original handling) and counted in
    `n_zero`. When most pairs are tied that exclusion is doing a lot of work, so the
    count is reported alongside the p-value rather than buried.
    """
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    nonzero = [d for d in diffs if d != 0.0]
    n_zero = len(diffs) - len(nonzero)
    n = len(nonzero)
    if n < 2:
        return {"n_pairs": len(diffs), "n_zero": n_zero, "n_used": n,
                "statistic": 0.0, "z": 0.0, "p_value": 1.0, "significant_at_05": False}

    ranks = _average_ranks([abs(d) for d in nonzero])
    w_plus = sum(r for d, r in zip(nonzero, ranks, strict=True) if d > 0)

    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    # Tie correction: groups of equal |d| share a rank, which shrinks the variance of
    # the statistic. Omitting it inflates z and reports significance that is not there.
    tie_groups: dict[float, int] = {}
    for d in nonzero:
        tie_groups[abs(d)] = tie_groups.get(abs(d), 0) + 1
    var_w -= sum(t**3 - t for t in tie_groups.values()) / 48.0

    if var_w <= 0:
        return {"n_pairs": len(diffs), "n_zero": n_zero, "n_used": n,
                "statistic": round(w_plus, 1), "z": 0.0, "p_value": 1.0,
                "significant_at_05": False}

    # Continuity correction, applied toward the mean.
    num = abs(w_plus - mean_w) - 0.5
    z = max(0.0, num) / math.sqrt(var_w)
    p = min(1.0, 2.0 * _normal_sf(z))
    return {
        "n_pairs": len(diffs),
        "n_zero": n_zero,
        "n_used": n,
        "statistic": round(w_plus, 1),
        "z": round(z, 4),
        "p_value": round(p, 5),
        "significant_at_05": bool(p < 0.05),
    }


def paired_bootstrap_mean(
    xs: list[float], ys: list[float], *, resamples: int = 10000, seed: int = 1337
) -> dict:
    """Percentile bootstrap CI for the mean paired difference (xs - ys).

    Reported next to the signed-rank p-value because a p-value alone says only that a
    difference exists, not whether it is large enough to matter. On a 0-2 rubric point
    an interval of [+0.01, +0.20] is a real but negligible effect, and that distinction
    is the whole question this benchmark is asked to answer.

    Resampling is over *tickets*, so both arms move together and the pairing is kept.
    """
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    n = len(diffs)
    if n == 0:
        return {"mean_difference": 0.0, "ci95": [0.0, 0.0], "resamples": 0}

    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return {
        "mean_difference": round(sum(diffs) / n, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "resamples": resamples,
    }


def _normal_ppf(p: float) -> float:
    """Inverse standard-normal CDF by bisection on the tail probability.

    Bisection rather than a rational approximation because this runs a handful of
    times per report and being obviously correct is worth more here than being fast.
    """
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1.0 - _normal_sf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def paired_power_analysis(
    xs: list[float],
    ys: list[float],
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    effect_of_interest: float = 0.25,
) -> dict:
    """How large the held-out set needed to be to detect an effect worth detecting.

    A non-significant result has two very different causes: the effect is absent, or
    the experiment could not have seen it. Those demand opposite follow-ups, and the
    p-value alone does not distinguish them.

    Three quantities are reported, and they are not equally trustworthy:

    * `minimum_detectable_effect` — the smallest effect this n could have resolved.
      A property of the design, independent of what the data turned out to be, and
      the soundest of the three.
    * `n_for_effect_of_interest` — the n needed to detect `effect_of_interest`, a
      threshold chosen on the rubric's own scale rather than read off the result.
      This is the number to plan the next run with.
    * `n_for_target_power` / `power_at_current_n` — computed at the *observed* effect.
      This is post-hoc power, which is a monotone transform of the p-value and
      inherits all the noise in the effect estimate; it is reported because it is the
      form people ask for, and `post_hoc_caveat` says plainly not to lean on it.

    `effect_of_interest` defaults to 0.25 of a rubric point. The correctness scale is
    integers 0-3, so a mean gap of 0.25 means roughly one ticket in four moves a full
    point — the smallest average difference that corresponds to a visible change in
    the answers a customer receives.

    Normal approximation to the paired t-test. At n in the hundreds the difference
    from the exact non-central t is well inside the uncertainty on the effect size.
    """
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    n = len(diffs)
    empty = {"n": n, "effect_size_dz": 0.0, "n_for_target_power": 0,
             "n_for_effect_of_interest": 0, "effect_of_interest": effect_of_interest,
             "minimum_detectable_effect": 0.0, "power_at_current_n": 0.0}
    if n < 2:
        return empty

    mean_d = sum(diffs) / n
    sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / (n - 1))
    if sd == 0:
        return empty | {"power_at_current_n": 1.0}

    dz = mean_d / sd
    z_alpha = _normal_ppf(1 - alpha / 2)
    z_power = _normal_ppf(power)

    needed = math.ceil(((z_alpha + z_power) / dz) ** 2) if dz else 0
    mde = (z_alpha + z_power) * sd / math.sqrt(n)
    # Achieved power at the observed effect: P(reject | true effect = observed).
    achieved = _normal_sf(z_alpha - abs(dz) * math.sqrt(n))
    # The prospective version: n to detect a threshold fixed in advance on the rubric
    # scale, using the observed sd as the variance estimate. Unlike post-hoc power,
    # this does not depend on how the effect happened to land.
    dz_interest = effect_of_interest / sd
    n_interest = math.ceil(((z_alpha + z_power) / dz_interest) ** 2) if dz_interest else 0
    power_for_interest = _normal_sf(z_alpha - dz_interest * math.sqrt(n))

    return {
        "n": n,
        "mean_difference": round(mean_d, 4),
        "sd_difference": round(sd, 4),
        "effect_size_dz": round(dz, 4),
        "target_power": power,
        "alpha": alpha,
        "n_for_target_power": needed,
        "shortfall_factor": round(needed / n, 2) if n else 0.0,
        "minimum_detectable_effect": round(mde, 4),
        "power_at_current_n": round(achieved, 4),
        "effect_of_interest": effect_of_interest,
        "n_for_effect_of_interest": n_interest,
        "power_for_effect_of_interest": round(power_for_interest, 4),
        "post_hoc_caveat": (
            "power_at_current_n and n_for_target_power are computed at the observed "
            "effect, which makes them post-hoc power: a monotone transform of the "
            "p-value carrying all the noise in the effect estimate. Plan with "
            "n_for_effect_of_interest and read the design off "
            "minimum_detectable_effect."
        ),
    }


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else 0.0
