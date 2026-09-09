"""Does DPO here want more preference data, or a bigger model?

The arena answers whether the fine-tune beat its base. It does not say why the effect
is the size it is, and with a null result that is the question that decides what to do
next: collect more pairs, or stop and accept that a 0.5B policy is the ceiling.

This trains the same configuration on increasing subsets of the preference data and
scores every run on **one fixed eval set**. A rising curve means the data is the
binding constraint. A flat curve means it is not, and more pairs would be wasted
effort — which is a finding worth as much as a win-rate.

Held-out *tickets* are never touched: the eval set here is a slice of preference pairs
carved out of the training split before any subset is drawn.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from ..data.schema import PreferencePair, read_jsonl, write_jsonl
from ..logging_utils import get_logger
from .train import DPOConfig, train

log = get_logger(__name__)


def run_scaling(
    pairs_path: Path,
    base: DPOConfig,
    sizes: list[int],
    out_root: Path,
    *,
    eval_fraction: float = 0.15,
) -> dict:
    """Train on subsets of increasing size, all scored on the same eval pairs."""
    pairs = read_jsonl(pairs_path, PreferencePair)
    rng = torch.Generator().manual_seed(base.seed)
    perm = torch.randperm(len(pairs), generator=rng).tolist()

    n_eval = max(1, int(len(pairs) * eval_fraction))
    eval_pairs = [pairs[i] for i in perm[:n_eval]]
    pool = [pairs[i] for i in perm[n_eval:]]

    out_root.mkdir(parents=True, exist_ok=True)
    eval_path = out_root / "eval_pairs.jsonl"
    write_jsonl(eval_path, eval_pairs)

    # Sizes larger than the pool are clamped and de-duplicated, so asking for more
    # data than exists yields one run at the maximum rather than several identical
    # ones reported as distinct points.
    usable = sorted({min(n, len(pool)) for n in sizes if n > 0})
    log.info(
        "scaling: %d eval pairs held fixed, pool of %d, sizes %s",
        len(eval_pairs), len(pool), usable,
    )

    runs = []
    for i, n in enumerate(usable):
        # Nested subsets — each size is a prefix of the same permutation — so a
        # change between two points is added data, not a different sample of it.
        subset = pool[:n]
        run_dir = out_root / f"n{n}"
        run_dir.mkdir(parents=True, exist_ok=True)
        subset_path = run_dir / "pairs.jsonl"
        write_jsonl(subset_path, subset)

        log.info("[scaling %d/%d] training on %d pairs", i + 1, len(usable), n)
        cfg = replace(base, output_dir=str(run_dir), eval_fraction=0.0)
        summary = train(cfg, subset_path, eval_pairs_path=eval_path)

        final = (summary.get("last_eval") or {})
        runs.append({
            "train_pairs": n,
            "eval_pairs": len(eval_pairs),
            "eval_accuracy": round(float(final.get("reward/accuracy", 0.0)), 4),
            "eval_margin": round(float(final.get("reward/margin", 0.0)), 4),
            "eval_loss": round(float(final.get("loss", 0.0)), 4),
            "train_loss_last": round(float(summary["last_step"]["loss"]), 4),
            "optimiser_steps": summary.get("optimiser_steps"),
            "wall_clock_s": summary.get("wall_clock_s"),
        })

    accs = [r["eval_accuracy"] for r in runs]
    report = {
        "pairs": str(pairs_path),
        "eval_pairs": len(eval_pairs),
        "eval_pairs_path": str(eval_path),
        "sizes": usable,
        "runs": runs,
        # Standard error of a proportion at p=0.5 on the fixed eval set. Two points
        # closer together than about twice this are not distinguishable, which is the
        # difference between a real trend and a line drawn through noise.
        "accuracy_se": round((0.25 / len(eval_pairs)) ** 0.5, 4) if eval_pairs else 0.0,
        "accuracy_range": round(max(accs) - min(accs), 4) if accs else 0.0,
        "base_model": base.base_model,
        "learning_rate": base.learning_rate,
        "beta": base.beta,
    }
    se = report["accuracy_se"]
    report["trend_exceeds_noise"] = bool(accs and (max(accs) - min(accs)) > 2 * se)
    log.info(
        "scaling done: accuracy %.3f -> %.3f across %d..%d pairs (2*SE = %.3f)",
        accs[0] if accs else 0.0, accs[-1] if accs else 0.0,
        usable[0] if usable else 0, usable[-1] if usable else 0, 2 * se,
    )
    (out_root / "scaling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
