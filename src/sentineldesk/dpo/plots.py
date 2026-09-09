"""Training curves for the DPO run.

Three panels rather than a single loss plot, because the loss curve alone cannot
distinguish the run you want from the run that has gone wrong. A collapsing policy
and a learning one both show falling loss and a growing margin; the split of the two
implicit rewards and the KL-to-reference are what tell them apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_scaling(report_path: Path, out_path: Path) -> Path:
    """Eval preference accuracy against training-set size, with the noise band drawn.

    The band is the point that matters: a curve that rises less than the eval set's
    own sampling error is a line through noise, and drawing it without the band
    invites reading a trend that is not there.
    """
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    runs = rep.get("runs") or []
    if not runs:
        raise ValueError(f"no runs in {report_path}")

    xs = [r["train_pairs"] for r in runs]
    accs = [r["eval_accuracy"] for r in runs]
    margins = [r["eval_margin"] for r in runs]
    se = rep.get("accuracy_se", 0.0)

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
    c_acc, c_margin = "#2a78d6", "#eb6834"

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), facecolor=surface)
    for ax in axes:
        ax.set_facecolor(surface)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=9)
        ax.set_xlabel("preference pairs trained on", fontsize=9.5, color=muted)
        ax.grid(True, color=grid, lw=0.7)
        ax.set_axisbelow(True)

    ax = axes[0]
    ax.errorbar(xs, accs, yerr=se, fmt="-o", lw=2.0, ms=7, color=c_acc,
                ecolor=muted, elinewidth=1.0, capsize=4, zorder=3)
    ax.axhline(0.5, color=muted, lw=1.2, ls="--", zorder=2)
    ax.text(xs[0], 0.505, "chance", fontsize=8.5, color=muted, va="bottom")
    # Labels go beside the markers, not above: the error bars occupy the vertical
    # space and a label on top of a cap is unreadable.
    for x, v in zip(xs, accs, strict=True):
        ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(10, -3),
                    ha="left", fontsize=8.5, color=ink)
    ax.set_ylabel("eval preference accuracy", fontsize=9.5, color=muted)
    ax.set_title(f"Accuracy on {rep.get('eval_pairs', '?')} fixed eval pairs (±1 SE)",
                 fontsize=11.5, color=ink, loc="left", pad=10)
    ax.margins(x=0.14, y=0.16)

    ax = axes[1]
    ax.plot(xs, margins, "-o", lw=2.0, ms=7, color=c_margin, zorder=3)
    ax.axhline(0.0, color=muted, lw=1.2, ls="--", zorder=2)
    for x, v in zip(xs, margins, strict=True):
        ax.annotate(f"{v:+.3f}", (x, v), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=8.5, color=ink)
    ax.set_ylabel("eval reward margin (chosen − rejected)", fontsize=9.5, color=muted)
    ax.set_title("Separation on the same eval pairs", fontsize=11.5, color=ink,
                 loc="left", pad=10)
    ax.margins(x=0.12, y=0.20)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=surface)
    plt.close(fig)
    return out_path


def plot_history(history_path: Path, out_path: Path) -> Path:
    hist = json.loads(history_path.read_text(encoding="utf-8"))
    steps = hist["steps"]
    evals = hist.get("evals", [])
    if not steps:
        raise ValueError(f"no steps in {history_path}")

    x = [s["step"] for s in steps]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))

    ax = axes[0]
    ax.plot(x, [s["loss"] for s in steps], label="train", lw=1.4)
    if evals:
        ax.plot([e["step"] for e in evals], [e["loss"] for e in evals], "o-", label="eval", lw=1.4)
    ax.axhline(0.6931, ls=":", c="grey", lw=1)
    ax.annotate("ln 2 (policy = reference)", (x[0], 0.6931), fontsize=7, c="grey",
                xytext=(2, 4), textcoords="offset points")
    ax.set_title("DPO loss")
    ax.set_xlabel("optimiser step")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(x, [s["reward/chosen"] for s in steps], label="chosen", lw=1.4)
    ax.plot(x, [s["reward/rejected"] for s in steps], label="rejected", lw=1.4)
    ax.axhline(0, ls=":", c="grey", lw=1)
    ax.set_title("implicit rewards  β·log(π/π_ref)")
    ax.set_xlabel("optimiser step")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(x, [s["reward/margin"] for s in steps], lw=1.4, c="tab:green", label="train")
    if evals:
        ax.plot([e["step"] for e in evals], [e["reward/margin"] for e in evals], "o-",
                lw=1.4, c="tab:olive", label="eval")
    ax.axhline(0, ls=":", c="grey", lw=1)
    ax.set_title("reward margin  (chosen − rejected)")
    ax.set_xlabel("optimiser step")
    ax.legend(fontsize=8)

    ax = axes[3]
    ax.plot(x, [s["kl/chosen"] for s in steps], label="on chosen", lw=1.4)
    ax.plot(x, [s["kl/rejected"] for s in steps], label="on rejected", lw=1.4)
    ax.set_title("log π − log π_ref  (drift from reference)")
    ax.set_xlabel("optimiser step")
    ax.legend(fontsize=8)

    for a in axes:
        a.grid(alpha=0.25, lw=0.5)
    fig.suptitle("SentinelDesk — DPO training", y=1.02, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path
