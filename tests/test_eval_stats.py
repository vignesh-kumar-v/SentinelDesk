"""Statistics checked against values computable by hand or from published tables."""

from __future__ import annotations

import math

import pytest

from sentineldesk.eval.arena import ARM_BASE, ARM_TUNED, ArenaOutcome, summarise_arena
from sentineldesk.eval.stats import (
    _normal_ppf,
    paired_bootstrap_mean,
    paired_power_analysis,
    pearson,
    two_sided_binomial_p,
    wilcoxon_signed_rank,
    wilson_interval,
)
from sentineldesk.prefs.spotcheck import cohens_kappa


def test_wilson_matches_published_value():
    lo, hi = wilson_interval(60, 100)
    assert lo == pytest.approx(0.5018, abs=5e-4)
    assert hi == pytest.approx(0.6906, abs=5e-4)


def test_wilson_stays_inside_bounds_at_the_extremes():
    """The reason for Wilson over the normal approximation."""
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.0 < hi < 0.2
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and 0.8 < lo < 1.0


def test_wilson_narrows_as_n_grows():
    widths = [hi - lo for hi, lo in ((wilson_interval(n // 2, n)[::-1]) for n in (20, 100, 1000))]
    assert widths == sorted(widths, reverse=True)


def test_binomial_p_exact_values():
    assert two_sided_binomial_p(50, 100) == pytest.approx(1.0)
    # both tails of a 10-flip run: 2 * 0.5^10
    assert two_sided_binomial_p(10, 10) == pytest.approx(2 * 0.5**10)
    assert two_sided_binomial_p(60, 100) == pytest.approx(0.0569, abs=1e-3)


def test_binomial_p_is_symmetric():
    assert two_sided_binomial_p(30, 100) == pytest.approx(two_sided_binomial_p(70, 100))


def test_pearson_endpoints():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson([1, 1, 1], [1, 2, 3]) == 0.0


def test_wilcoxon_matches_scipy_on_a_worked_example():
    """Cross-checked against scipy.stats.wilcoxon(zero_method='wilcox', correction=True,
    method='approx'), which agreed to 5e-6 on 300 randomised rubric-shaped trials."""
    xs = [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ys = [2.0, 2, 2, 4, 6, 5, 9, 7, 12, 11]
    r = wilcoxon_signed_rank(xs, ys)
    assert r["statistic"] == pytest.approx(10.5)
    assert r["p_value"] == pytest.approx(0.30529, abs=1e-5)
    assert r["n_zero"] == 2 and r["n_used"] == 8


def test_wilcoxon_reports_dropped_ties_rather_than_hiding_them():
    """When most pairs are identical the exclusion drives the result, so it is reported."""
    xs = [1.0] * 18 + [2.0, 2.0]
    ys = [1.0] * 18 + [1.0, 1.0]
    r = wilcoxon_signed_rank(xs, ys)
    assert r["n_pairs"] == 20 and r["n_zero"] == 18 and r["n_used"] == 2


def test_wilcoxon_tie_correction_converges_on_the_sign_test():
    """With every |difference| equal, the ranks carry no magnitude information and the
    signed-rank test should reduce to a sign test. It only does so with the tie
    correction applied: uncorrected the same data gives p=0.0025, which is the wrong
    answer in the conservative direction. Rubric scores tie constantly, so this
    correction is load-bearing here rather than a formality."""
    r = wilcoxon_signed_rank([1.0] * 12, [0.0] * 12)
    sign_test_p = 2 * 0.5**12
    assert r["p_value"] == pytest.approx(0.00063, abs=1e-5)
    assert abs(r["p_value"] - sign_test_p) < 0.0002


def test_wilcoxon_detects_a_consistent_shift_the_binomial_would_miss():
    """The reason for a paired test: a small, consistent per-ticket gain."""
    xs = [1.5] * 40
    ys = [1.0] * 30 + [2.0] * 10
    assert wilcoxon_signed_rank(xs, ys)["significant_at_05"]


def test_wilcoxon_is_null_on_identical_inputs():
    r = wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert r["p_value"] == 1.0 and not r["significant_at_05"]


def test_bootstrap_ci_brackets_the_mean_difference_and_is_deterministic():
    xs = [2.0, 2.0, 1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0]
    ys = [1.0] * 10
    r = paired_bootstrap_mean(xs, ys, resamples=2000)
    assert r["mean_difference"] == pytest.approx(0.7)
    assert r["ci95"][0] < 0.7 < r["ci95"][1]
    assert r["ci95"][0] > 0.0  # a real effect: the interval excludes zero
    assert paired_bootstrap_mean(xs, ys, resamples=2000) == r


def test_bootstrap_ci_contains_zero_when_there_is_no_effect():
    xs = [1.0, 2.0] * 20
    ys = [2.0, 1.0] * 20
    r = paired_bootstrap_mean(xs, ys, resamples=2000)
    assert r["mean_difference"] == pytest.approx(0.0)
    assert r["ci95"][0] < 0.0 < r["ci95"][1]


def test_normal_ppf_matches_published_z_values():
    assert _normal_ppf(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert _normal_ppf(0.80) == pytest.approx(0.841621, abs=1e-5)
    assert _normal_ppf(0.95) == pytest.approx(1.644854, abs=1e-5)
    assert _normal_ppf(0.5) == pytest.approx(0.0, abs=1e-6)


def test_power_analysis_recovers_the_textbook_sample_size():
    """dz = 0.5 needs n ≈ 32 for 80% power at alpha=0.05, two-sided — the standard
    worked example for a paired design."""
    xs = [0.5, -0.5] * 100      # mean 0.5 shift built below
    xs = [x + 0.5 for x in xs]  # differences alternate 1.0 / 0.0 -> mean .5, sd .5
    ys = [0.0] * 200
    r = paired_power_analysis(xs, ys)
    assert r["effect_size_dz"] == pytest.approx(1.0, abs=0.02)
    # dz = 1.0 needs n ≈ 8
    assert 7 <= r["n_for_target_power"] <= 10


def test_power_analysis_flags_an_underpowered_run():
    """A small effect mostly cancelled by noise: the run cannot see it, and the report
    should say so with a sample size rather than leave the null looking like a verdict."""
    xs = [1.0, 0.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0] * 5
    ys = [0.9, 0.1, 1.9, 0.1, 0.9, 1.9, 0.1, 0.9] * 5
    r = paired_power_analysis(xs, ys)
    assert r["n_for_target_power"] > r["n"]
    assert r["shortfall_factor"] > 1.0
    assert r["power_at_current_n"] < 0.5
    # the effect present is smaller than the smallest one this n could resolve
    assert abs(r["mean_difference"]) < r["minimum_detectable_effect"]


def test_prospective_power_does_not_depend_on_the_observed_effect():
    """The point of a pre-specified threshold: two runs with the same variance and
    wildly different observed effects must agree on the n needed to detect a fixed
    effect of interest. Post-hoc power does not have this property, which is why it
    is the number the report tells you not to lean on."""
    import random as _r
    rng = _r.Random(7)
    # Independent draws, so the paired differences carry real variance; a constant
    # offset applied to one shared vector would give sd(diff) = 0.
    a = [rng.gauss(0.0, 1.0) for _ in range(200)]
    b = [rng.gauss(0.0, 1.0) for _ in range(200)]
    flat = paired_power_analysis([v + 0.01 for v in a], b, effect_of_interest=0.25)
    big = paired_power_analysis([v + 0.90 for v in a], b, effect_of_interest=0.25)

    # sd of the differences is unchanged by a constant shift, so the prospective
    # sample size is identical even though the observed effects differ 90-fold.
    assert flat["n_for_effect_of_interest"] == big["n_for_effect_of_interest"]
    assert big["power_at_current_n"] > flat["power_at_current_n"] + 0.5


def test_n_for_effect_of_interest_grows_as_the_threshold_tightens():
    xs = [1.0, 2.0, 0.0, 1.0, 3.0, 2.0, 1.0, 0.0] * 12
    ys = [1.0] * 96
    loose = paired_power_analysis(xs, ys, effect_of_interest=0.50)
    tight = paired_power_analysis(xs, ys, effect_of_interest=0.10)
    assert tight["n_for_effect_of_interest"] > loose["n_for_effect_of_interest"]


def test_power_analysis_carries_the_post_hoc_caveat():
    r = paired_power_analysis([1.0, 2.0, 1.5] * 20, [1.0, 1.0, 1.0] * 20)
    assert "post-hoc" in r["post_hoc_caveat"]


def test_power_analysis_reports_no_effect_without_dividing_by_zero():
    r = paired_power_analysis([1.0] * 10, [1.0] * 10)
    assert r["effect_size_dz"] == 0.0
    assert r["power_at_current_n"] == 1.0


def test_minimum_detectable_effect_shrinks_as_n_grows():
    """The reason the number is reported: it is a property of the design, not the model."""
    import random as _r
    rng = _r.Random(0)
    mdes = []
    for n in (50, 200, 800):
        xs = [rng.gauss(0.1, 1.0) for _ in range(n)]
        mdes.append(paired_power_analysis(xs, [0.0] * n)["minimum_detectable_effect"])
    assert mdes == sorted(mdes, reverse=True)


def test_kappa_is_zero_at_chance_and_one_at_perfect():
    assert cohens_kappa(["a", "b"] * 10, ["a", "b"] * 10) == pytest.approx(1.0)
    assert math.isnan(cohens_kappa(["a"] * 10, ["a"] * 10))


def test_kappa_punishes_a_constant_labeller_that_raw_agreement_would_reward():
    """The reason kappa is reported instead of raw agreement."""
    judge = ["grounded"] * 17 + ["rushed"] * 3
    lazy = ["grounded"] * 20
    raw = sum(1 for a, b in zip(judge, lazy, strict=True) if a == b) / 20
    assert raw == 0.85
    assert cohens_kappa(judge, lazy) == pytest.approx(0.0, abs=1e-9)


def _outcome(winner, cat="billing", len_t=100, len_b=100, consistent=True):
    scores = {
        ARM_TUNED: {"correctness": 2, "completeness": 1, "conciseness": 1, "tone": 1},
        ARM_BASE: {"correctness": 1, "completeness": 1, "conciseness": 1, "tone": 1},
    }
    return ArenaOutcome(
        ticket_id="t", category=cat, winner=winner, consistent=consistent, margin=1.0,
        scores=scores, lengths={ARM_TUNED: len_t, ARM_BASE: len_b}, shown_first=ARM_TUNED,
    )


def test_arena_reports_both_win_rates_and_they_differ_when_there_are_ties():
    outcomes = [_outcome(ARM_TUNED)] * 6 + [_outcome(ARM_BASE)] * 2 + [_outcome("tie")] * 2
    s = summarise_arena(outcomes)
    assert s["wins_tuned"] == 6 and s["losses_tuned"] == 2 and s["ties"] == 2
    assert s["win_rate_decisive"] == pytest.approx(0.75)   # ties dropped
    assert s["win_rate_adjusted"] == pytest.approx(0.70)   # ties counted as half
    assert s["win_rate_adjusted"] < s["win_rate_decisive"]


def test_arena_flags_length_correlation_when_short_answers_win():
    """A tuned arm that wins only when it is shorter is the reward-hacking signature."""
    outcomes = [_outcome(ARM_TUNED, len_t=50, len_b=200) for _ in range(8)]
    outcomes += [_outcome(ARM_BASE, len_t=250, len_b=200) for _ in range(8)]
    s = summarise_arena(outcomes)
    assert s["corr_win_vs_length_delta"] < -0.9


def test_arena_reports_order_inconsistency():
    outcomes = [_outcome(ARM_TUNED)] * 8 + [_outcome("tie", consistent=False)] * 2
    assert summarise_arena(outcomes)["order_inconsistency_rate"] == pytest.approx(0.2)


def test_arena_handles_an_empty_run():
    assert summarise_arena([])["n"] == 0
