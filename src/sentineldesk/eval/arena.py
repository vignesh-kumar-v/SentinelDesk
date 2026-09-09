"""Phase 5: blind head-to-head between the DPO-tuned agent and the base-prompted one.

Fairness rules this implements, each of which is a way the number could otherwise be
quietly inflated:

* Both arms get the identical system prompt and the identical retrieved policies.
  The only difference between them is the weights. A baseline handicapped by a worse
  prompt would turn a prompt-engineering win into a claimed fine-tuning win.
* Held-out tickets only. These were split off before any preference pair was built,
  so nothing here was seen during Phase 1 or Phase 2.
* Every comparison is judged in both display orders, and a decision only counts as a
  win if the judge agrees with itself across the swap. Order-flips are reported as
  ties, not silently resolved.
* The judge is never told which arm is which, and the arm-to-slot assignment is
  randomised per ticket.
* Same rubric as Phase 1. Scoring the benchmark with a revised rubric would measure
  the rubric change rather than the fine-tune.
"""

from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..data.schema import Candidate, Ticket
from ..logging_utils import get_logger
from ..prefs.judge import Judge
from .stats import (
    paired_bootstrap_mean,
    paired_power_analysis,
    pearson,
    two_sided_binomial_p,
    wilcoxon_signed_rank,
    wilson_interval,
)

log = get_logger(__name__)

ARM_TUNED = "dpo_tuned"
ARM_BASE = "base_prompted"


@dataclass
class ArenaOutcome:
    ticket_id: str
    category: str
    winner: str  # ARM_TUNED | ARM_BASE | "tie"
    consistent: bool
    margin: float
    scores: dict[str, dict[str, float]]
    lengths: dict[str, int]
    shown_first: str


@dataclass
class ArenaResult:
    outcomes: list[ArenaOutcome] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def run_arena(
    tickets: list[Ticket],
    tuned: dict[str, str],
    base: dict[str, str],
    judge: Judge,
    *,
    seed: int = 1337,
    concurrency: int = 4,
) -> ArenaResult:
    """tuned/base map ticket_id -> response text."""
    rng = random.Random(seed)
    items, order = [], []
    for t in tickets:
        if t.id not in tuned or t.id not in base:
            continue
        # Randomise which arm occupies the first slot, on top of the judge's own
        # both-orders swap. The swap removes the judge's position bias; this removes
        # any systematic pairing between arm and slot in the aggregate.
        first = ARM_TUNED if rng.random() < 0.5 else ARM_BASE
        x_arm, y_arm = (first, ARM_BASE if first == ARM_TUNED else ARM_TUNED)
        texts = {ARM_TUNED: tuned[t.id], ARM_BASE: base[t.id]}
        items.append(
            (
                t,
                Candidate(ticket_id=t.id, strategy=x_arm, text=texts[x_arm], n_chars=len(texts[x_arm])),
                Candidate(ticket_id=t.id, strategy=y_arm, text=texts[y_arm], n_chars=len(texts[y_arm])),
            )
        )
        order.append((t, first))

    log.info("arena: %d held-out tickets x 2 orders = %d judge calls", len(items), 2 * len(items))
    judgements = judge.judge_many(items, concurrency=concurrency)
    attempted = len(items)

    outcomes = []
    for (t, first), j in zip(order, judgements, strict=True):
        if j is None:
            continue
        outcomes.append(
            ArenaOutcome(
                ticket_id=t.id,
                category=t.category,
                winner=j.winner,
                consistent=j.consistent,
                margin=j.margin,
                scores=j.scores,
                lengths={ARM_TUNED: len(tuned[t.id]), ARM_BASE: len(base[t.id])},
                shown_first=first,
            )
        )
    return ArenaResult(outcomes=outcomes, summary=summarise_arena(outcomes, attempted=attempted))


def summarise_arena(outcomes: list[ArenaOutcome], *, attempted: int | None = None) -> dict:
    n = len(outcomes)
    if n == 0:
        return {"n": 0, "attempted": attempted or 0, "judge_failures": attempted or 0}

    wins = sum(1 for o in outcomes if o.winner == ARM_TUNED)
    losses = sum(1 for o in outcomes if o.winner == ARM_BASE)
    ties = n - wins - losses

    decisive = wins + losses
    # Two win-rates, because they answer different questions and quoting only the
    # flattering one is the standard way this metric gets abused. The decisive rate
    # ignores ties; the tie-adjusted rate counts each tie as half a win and is the
    # one to lead with, since a fine-tune that produces more ties has not improved
    # anything.
    wr_decisive = wins / decisive if decisive else 0.0
    wr_adjusted = (wins + 0.5 * ties) / n

    lo_d, hi_d = wilson_interval(wins, decisive)
    lo_a, hi_a = wilson_interval(wins + 0.5 * ties, n)

    by_cat: dict[str, dict] = {}
    grouped: dict[str, list[ArenaOutcome]] = defaultdict(list)
    for o in outcomes:
        grouped[o.category].append(o)
    for cat, group in sorted(grouped.items()):
        w = sum(1 for o in group if o.winner == ARM_TUNED)
        t_ = sum(1 for o in group if o.winner == "tie")
        by_cat[cat] = {
            "n": len(group),
            "wins": w,
            "ties": t_,
            "losses": len(group) - w - t_,
            "win_rate_adjusted": round((w + 0.5 * t_) / len(group), 4),
        }

    dims = ("correctness", "completeness", "conciseness", "tone")
    # Outcomes recorded before per-dimension scores were persisted carry none, and
    # those runs are still in the repo under reports/v1/. Summarising one should
    # report no scores rather than raise.
    scored = [o for o in outcomes if o.scores]
    mean_scores = {
        arm: {
            d: round(statistics.mean(o.scores[arm][d] for o in scored if arm in o.scores), 3)
            for d in dims
        }
        for arm in (ARM_TUNED, ARM_BASE)
        if any(arm in o.scores for o in scored)
    }
    for arm in mean_scores:
        mean_scores[arm]["total"] = round(sum(mean_scores[arm][d] for d in dims), 3)

    # Per-dimension paired tests. The win/loss/tie binomial above reduces each ticket
    # to a single trit and then drops the ties, which on this data discards most of
    # what was measured. These compare the two arms' scores on the *same* ticket, so
    # ticket difficulty cancels instead of becoming noise.
    paired = [o for o in outcomes if ARM_TUNED in o.scores and ARM_BASE in o.scores]
    paired_tests: dict[str, dict] = {}
    for d in (*dims, "total"):
        if d == "total":
            tuned_d = [sum(o.scores[ARM_TUNED][x] for x in dims) for o in paired]
            base_d = [sum(o.scores[ARM_BASE][x] for x in dims) for o in paired]
        else:
            tuned_d = [o.scores[ARM_TUNED][d] for o in paired]
            base_d = [o.scores[ARM_BASE][d] for o in paired]
        paired_tests[d] = wilcoxon_signed_rank(tuned_d, base_d) | {
            "effect": paired_bootstrap_mean(tuned_d, base_d),
            # A null result is only interpretable next to the sample size it would
            # have taken to see the effect. Without this, "not significant" and
            # "no effect" read identically.
            "power": paired_power_analysis(tuned_d, base_d),
        }

    # Did the tuned model get better, or just terser to the point of saying nothing?
    # A brevity gain and a collapse look identical in a win-rate, so the floor is
    # counted explicitly rather than assumed away.
    degeneracy = {
        "tuned_under_60_chars": sum(1 for o in outcomes if o.lengths[ARM_TUNED] < 60),
        "base_under_60_chars": sum(1 for o in outcomes if o.lengths[ARM_BASE] < 60),
        "tuned_empty": sum(1 for o in outcomes if o.lengths[ARM_TUNED] == 0),
        "n": n,
    }

    # Where the judge flips when the display order is swapped. If flips cluster on the
    # near-equivalent comparisons the judge is behaving correctly and the flips are
    # noise being recorded as ties; if they are spread evenly the judge is unreliable
    # and no win-rate computed from it means anything.
    consistent = [o for o in outcomes if o.consistent]
    flipped = [o for o in outcomes if not o.consistent]

    def _mean(vals: list[float]) -> float:
        return statistics.mean(vals) if vals else 0.0

    inconsistency = {
        "consistent_n": len(consistent),
        "inconsistent_n": len(flipped),
        "mean_score_gap_consistent": round(_mean([abs(o.margin) for o in consistent]), 3),
        "mean_score_gap_inconsistent": round(_mean([abs(o.margin) for o in flipped]), 3),
        "mean_abs_length_delta_consistent": round(
            _mean([abs(o.lengths[ARM_TUNED] - o.lengths[ARM_BASE]) for o in consistent])
        ),
        "mean_abs_length_delta_inconsistent": round(
            _mean([abs(o.lengths[ARM_TUNED] - o.lengths[ARM_BASE]) for o in flipped])
        ),
    }

    len_tuned = [o.lengths[ARM_TUNED] for o in outcomes]
    len_base = [o.lengths[ARM_BASE] for o in outcomes]
    # The reward-hacking check the blueprint calls out by name: if the tuned model
    # wins mainly by being shorter, this correlation is where it shows up.
    length_delta = [t_ - b for t_, b in zip(len_tuned, len_base, strict=True)]
    won = [1.0 if o.winner == ARM_TUNED else 0.0 for o in outcomes]

    return {
        "n": n,
        # Completeness travels with the result rather than being inferred from it. A
        # win-rate quoted without the number of comparisons it silently dropped is not
        # interpretable, and judge failures are skipped by design so nothing else in
        # the payload records that they happened.
        "attempted": attempted if attempted is not None else n,
        "judge_failures": (attempted - n) if attempted is not None else 0,
        "wins_tuned": wins,
        "losses_tuned": losses,
        "ties": ties,
        "win_rate_adjusted": round(wr_adjusted, 4),
        "win_rate_adjusted_ci95": [round(lo_a, 4), round(hi_a, 4)],
        "win_rate_decisive": round(wr_decisive, 4),
        "win_rate_decisive_ci95": [round(lo_d, 4), round(hi_d, 4)],
        "binomial_p_vs_50pct": round(two_sided_binomial_p(wins, decisive), 5) if decisive else 1.0,
        "significant_at_05": bool(decisive and two_sided_binomial_p(wins, decisive) < 0.05),
        "order_inconsistency_rate": round(sum(1 for o in outcomes if not o.consistent) / n, 4),
        "by_category": by_cat,
        "mean_scores": mean_scores,
        "paired_tests": paired_tests,
        "degeneracy_check": degeneracy,
        "inconsistency_diagnosis": inconsistency,
        "mean_chars": {
            ARM_TUNED: round(statistics.mean(len_tuned), 1),
            ARM_BASE: round(statistics.mean(len_base), 1),
        },
        "length_ratio_tuned_over_base": round(
            statistics.mean(len_tuned) / statistics.mean(len_base), 3
        )
        if statistics.mean(len_base)
        else 0.0,
        "corr_win_vs_length_delta": round(pearson(length_delta, won), 4),
        "shown_first_distribution": dict(Counter(o.shown_first for o in outcomes)),
    }
