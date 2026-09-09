"""The confound chart: what changed between two versions of the preference data.

One picture for the finding the project is really about. The left panel shows where
the tuned model's score advantage came from in each version; the right shows the
length ratios that explain it. A table can carry these numbers, but the shape of the
correction — conciseness collapsing while correctness rises, both length ratios moving
to parity — is what a reader takes away, and that is a job for a chart.

Palette slots 1 and 2 from the project's categorical order, validated for colour-vision
deficiency separation (worst adjacent pair ΔE 24.7 protan, against a floor of 8).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIMS = ("correctness", "completeness", "conciseness", "tone")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#d9d8d4"
BASELINE_C = "#2a78d6"  # categorical slot 1
CURRENT_C = "#eb6834"  # categorical slot 2


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _gaps(arena: dict) -> list[float]:
    scores = arena.get("mean_scores") or {}
    tuned, base = scores.get("dpo_tuned", {}), scores.get("base_prompted", {})
    return [round(tuned.get(d, 0.0) - base.get(d, 0.0), 4) for d in DIMS]


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def plot_confound(
    baseline_dir: Path,
    current_dir: Path,
    out_path: Path,
    *,
    baseline_label: str = "v1",
    current_label: str = "v2",
) -> Path:
    b_arena = _load(baseline_dir / "phase5_arena.json")
    c_arena = _load(current_dir / "phase5_arena.json")
    b_pairs = _load(baseline_dir / "phase1_pairs.json")
    c_pairs = _load(current_dir / "phase1_pairs.json")
    if not b_arena or not c_arena:
        raise ValueError("need a phase5_arena.json in both directories")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), facecolor=SURFACE)
    h = 0.36

    # ---- left: where the score advantage came from, per dimension
    ax = axes[0]
    _style(ax)
    ys = list(range(len(DIMS)))
    b_gaps, c_gaps = _gaps(b_arena), _gaps(c_arena)
    ax.barh([y + h / 2 for y in ys], b_gaps, height=h, color=BASELINE_C,
            label=baseline_label, zorder=3)
    ax.barh([y - h / 2 for y in ys], c_gaps, height=h, color=CURRENT_C,
            label=current_label, zorder=3)
    ax.axvline(0, color=INK_MUTED, lw=1.0, zorder=4)

    span = max(max(map(abs, b_gaps + c_gaps)), 0.01)
    for y, v in zip([y + h / 2 for y in ys], b_gaps, strict=True):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    for y, v in zip([y - h / 2 for y in ys], c_gaps, strict=True):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), y, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)

    ax.set_yticks(ys)
    ax.set_yticklabels(DIMS, fontsize=9.5, color=INK)
    # Correctness is the dimension the rubric exists to make decisive, so it reads
    # first. barh puts index 0 at the bottom, hence the inversion.
    ax.invert_yaxis()
    ax.set_xlim(min(0, min(b_gaps + c_gaps)) - 0.30 * span, max(b_gaps + c_gaps) + 0.30 * span)
    ax.set_xlabel("mean rubric score, tuned − base", fontsize=9.5, color=INK_MUTED)
    ax.set_title("Where the tuned model's advantage came from",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="lower right")

    # ---- right: the length ratios that explain it
    ax = axes[1]
    _style(ax)
    labels = ["training pairs\nchosen / rejected", "arena responses\ntuned / base"]
    b_vals = [b_pairs.get("length_ratio_chosen_over_rejected", 0.0),
              b_arena.get("length_ratio_tuned_over_base", 0.0)]
    c_vals = [c_pairs.get("length_ratio_chosen_over_rejected", 0.0),
              c_arena.get("length_ratio_tuned_over_base", 0.0)]
    xs = list(range(len(labels)))
    ax.bar([x - h / 2 for x in xs], b_vals, width=h, color=BASELINE_C,
           label=baseline_label, zorder=3)
    ax.bar([x + h / 2 for x in xs], c_vals, width=h, color=CURRENT_C,
           label=current_label, zorder=3)
    # Parity is the whole point of the panel: a ratio at 1.0 means length carries no
    # preference signal, so the distance from this line is the size of the confound.
    ax.axhline(1.0, color=INK_MUTED, lw=1.2, ls="--", zorder=4)
    ax.text(-0.42, 1.015, "parity — no length skew", fontsize=8.5,
            color=INK_MUTED, ha="left", va="bottom")

    for x, v in zip([x - h / 2 for x in xs], b_vals, strict=True):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    for x, v in zip([x + h / 2 for x in xs], c_vals, strict=True):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_ylim(0, max(1.0, max(b_vals + c_vals)) * 1.26)
    ax.set_ylabel("length ratio", fontsize=9.5, color=INK_MUTED)
    ax.set_title("The length confound, and its removal",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    # Bars run to the top of this panel, so the legend goes above them rather than
    # over the data.
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper right",
              ncol=2, bbox_to_anchor=(1.0, 1.0))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out_path
