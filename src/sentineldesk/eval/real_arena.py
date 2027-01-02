"""Blind both-orders LLM-as-a-judge arena for real multi-turn held-out responses.

Evaluates two model arms (e.g., SFT vs. Base, or SFT+DPO vs. SFT) on identical
multi-turn customer support tickets and identical retrieved policies:
- Randomised arm-to-slot assignment per ticket
- Both display orders judged; order flips are recorded as ties (never silently resolved)
- Resumable JSONL cache so interrupted runs never repay completed judge calls
- Reuses SentinelDesk's exact rubric (`RUBRIC_VERSION = 'v1'`) and exact statistical
  helpers (`wilson_interval`, `two_sided_binomial_p`, `wilcoxon_signed_rank`,
  `paired_bootstrap_mean`, `paired_power_analysis`)
- Extracts concrete failure cases (candidate losses & correctness==0) to guide DPO
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..config import get_settings
from ..data.kb import load_real_policies, render_real_policies
from ..llm import ChatClient, LLMError
from ..logging_utils import get_logger
from ..prefs.rubric import (
    DIMENSIONS,
    JUDGE_SYSTEM,
    MAX_SCORES,
    RUBRIC,
    RUBRIC_VERSION,
    rubric_fingerprint,
    total_score,
)
from ..prompts import format_conversation_history
from .stats import (
    paired_bootstrap_mean,
    paired_power_analysis,
    two_sided_binomial_p,
    wilcoxon_signed_rank,
    wilson_interval,
)

log = get_logger(__name__)

REAL_JUDGE_TEMPLATE = """{rubric}

POLICY EXCERPTS (the ground truth; the customer has not seen these)
{policies}

CONVERSATION CONTEXT
{context}

RESPONSE A
{response_a}

RESPONSE B
{response_b}

Score both, then decide. Return only this JSON and nothing else:
{{"a": {{"correctness": 0, "completeness": 0, "conciseness": 0, "tone": 0}},
  "b": {{"correctness": 0, "completeness": 0, "conciseness": 0, "tone": 0}},
  "winner": "A" | "B" | "tie",
  "reason": "one sentence, naming the deciding policy point"}}"""


def _clip_scores(raw: dict, key: str) -> dict[str, float]:
    block = raw.get(key) or {}
    return {d: max(0.0, min(float(block.get(d, 0) or 0), MAX_SCORES[d])) for d in DIMENSIONS}


def _format_context(row: dict[str, Any]) -> str:
    parts: list[str] = []
    hist = format_conversation_history(row.get("conversation_history") or [])
    if hist:
        parts.append(f"Prior turns:\n{hist}")
    parts.append(f"Latest customer message:\n{row['customer_query'].strip()}")
    return "\n\n".join(parts)


def _judge_one_order(
    client: ChatClient,
    model: str,
    *,
    policies_text: str,
    context_text: str,
    first_name: str,
    first_text: str,
    second_name: str,
    second_text: str,
    temperature: float = 0.0,
    max_tokens: int = 12000,
) -> dict[str, Any]:
    prompt = REAL_JUDGE_TEMPLATE.format(
        rubric=RUBRIC,
        policies=policies_text,
        context=context_text,
        response_a=first_text.strip() or "(empty response)",
        response_b=second_text.strip() or "(empty response)",
    )
    obj, _ = client.chat_json(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        required_keys=("winner",),
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    w_raw = str(obj.get("winner", "tie")).strip().upper()
    if w_raw == "A":
        winner_arm = first_name
    elif w_raw == "B":
        winner_arm = second_name
    else:
        winner_arm = "tie"
    return {
        "first_shown": first_name,
        "winner_slot": w_raw if w_raw in ("A", "B") else "tie",
        "winner_arm": winner_arm,
        "scores": {
            first_name: _clip_scores(obj, "a"),
            second_name: _clip_scores(obj, "b"),
        },
        "reason": str(obj.get("reason", "")).strip(),
    }


def judge_both_orders_row(
    client: ChatClient,
    model: str,
    row: dict[str, Any],
    *,
    policies_by_id: dict[str, Any],
    cand_name: str,
    cand_field: str,
    base_name: str,
    base_field: str,
    swap_first: bool,
    temperature: float = 0.0,
    max_tokens: int = 12000,
) -> dict[str, Any]:
    """Judge one held-out ticket in both display orders and aggregate."""
    pids = row.get("retrieved_policy_ids") or row.get("ground_truth_policy_ids") or []
    if policies_by_id and all(pid in policies_by_id for pid in pids):
        policies_text = render_real_policies(pids, policies_by_id=policies_by_id)
    else:
        policies_text = row.get("gt_policy_text") or "(no policy excerpts available)"

    context_text = _format_context(row)
    arms = (
        [(cand_name, row[cand_field]), (base_name, row[base_field])]
        if not swap_first
        else [(base_name, row[base_field]), (cand_name, row[cand_field])]
    )
    (n1, t1), (n2, t2) = arms

    v1 = _judge_one_order(
        client,
        model,
        policies_text=policies_text,
        context_text=context_text,
        first_name=n1,
        first_text=t1,
        second_name=n2,
        second_text=t2,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    v2 = _judge_one_order(
        client,
        model,
        policies_text=policies_text,
        context_text=context_text,
        first_name=n2,
        first_text=t2,
        second_name=n1,
        second_text=t1,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    consistent = v1["winner_arm"] == v2["winner_arm"]
    winner = v1["winner_arm"] if consistent else "tie"

    mean_scores: dict[str, dict[str, float]] = {}
    for arm in (cand_name, base_name):
        mean_scores[arm] = {
            d: round(0.5 * (v1["scores"][arm][d] + v2["scores"][arm][d]), 4) for d in DIMENSIONS
        }
        mean_scores[arm]["total"] = round(total_score(mean_scores[arm]), 4)

    return {
        "id": row["id"],
        "source": row["source"],
        "domain": row["domain"],
        "winner": winner,
        "consistent": consistent,
        "scores": mean_scores,
        "reasons": [v1["reason"], v2["reason"]],
        "lengths": {
            cand_name: len(row[cand_field]),
            base_name: len(row[base_field]),
        },
        "verdicts": [v1, v2],
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def _win_block(rows: list[dict[str, Any]], cand_name: str, base_name: str) -> dict[str, Any]:
    n = len(rows)
    w = sum(1 for r in rows if r["winner"] == cand_name)
    l_cnt = sum(1 for r in rows if r["winner"] == base_name)
    t = sum(1 for r in rows if r["winner"] == "tie")
    decisive = w + l_cnt
    wr_adj = (w + 0.5 * t) / n if n else 0.0
    wr_drop = w / decisive if decisive else 0.0
    ci_adj = wilson_interval(w + 0.5 * t, n)
    ci_drop = wilson_interval(w, decisive)
    p_binom = two_sided_binomial_p(w, decisive, 0.5)
    return {
        "n": n,
        "wins": w,
        "losses": l_cnt,
        "ties": t,
        "decisive": decisive,
        "win_rate_ties_half": round(wr_adj, 4),
        "ci95_ties_half": [round(ci_adj[0], 4), round(ci_adj[1], 4)],
        "win_rate_ties_dropped": round(wr_drop, 4),
        "ci95_ties_dropped": [round(ci_drop[0], 4), round(ci_drop[1], 4)],
        "exact_binomial_p": round(p_binom, 6),
        "significant_at_05_ties_half": bool(ci_adj[0] > 0.5 or ci_adj[1] < 0.5),
        "significant_at_05_ties_dropped": bool(p_binom < 0.05),
    }


def summarize_judgements(
    judgements: list[dict[str, Any]],
    *,
    cand_name: str,
    base_name: str,
    judge_model: str,
    seed: int = 1337,
) -> dict[str, Any]:
    """Compute SentinelDesk's full statistical report over both-orders judgements."""
    n = len(judgements)
    inconsistent = sum(1 for j in judgements if not j["consistent"])
    inconsistency_rate = inconsistent / n if n else 0.0

    # Paired per-dimension Wilcoxon signed-rank + bootstrap CIs
    paired_tests: dict[str, Any] = {}
    mean_arm_scores: dict[str, dict[str, float]] = {cand_name: {}, base_name: {}}
    for dim in (*DIMENSIONS, "total"):
        xs = [float(j["scores"][cand_name][dim]) for j in judgements]
        ys = [float(j["scores"][base_name][dim]) for j in judgements]
        mean_arm_scores[cand_name][dim] = round(sum(xs) / n, 4) if n else 0.0
        mean_arm_scores[base_name][dim] = round(sum(ys) / n, 4) if n else 0.0
        w_res = wilcoxon_signed_rank(xs, ys)
        b_res = paired_bootstrap_mean(xs, ys, resamples=5000, seed=seed)
        paired_tests[dim] = {
            "mean_diff": b_res["mean_difference"],
            "ci95": b_res["ci95"],
            "p_value": w_res["p_value"],
            "significant_at_05": w_res["significant_at_05"],
            "n_used": w_res["n_used"],
            "n_zero": w_res["n_zero"],
        }

    # Power analysis on correctness (0-3 scale, 0.25 effect of interest)
    corr_cand = [float(j["scores"][cand_name]["correctness"]) for j in judgements]
    corr_base = [float(j["scores"][base_name]["correctness"]) for j in judgements]
    power = paired_power_analysis(corr_cand, corr_base, effect_of_interest=0.25)

    # Length-confound / reward-hacking diagnostic
    cand_lens = [float(j["lengths"][cand_name]) for j in judgements]
    base_lens = [float(j["lengths"][base_name]) for j in judgements]
    mean_cand_len = sum(cand_lens) / n if n else 0.0
    mean_base_len = sum(base_lens) / n if n else 0.0
    outcomes = [
        1.0 if j["winner"] == cand_name else (-1.0 if j["winner"] == base_name else 0.0)
        for j in judgements
    ]
    len_deltas = [c - b for c, b in zip(cand_lens, base_lens, strict=True)]
    corr_win_len = _pearson(outcomes, len_deltas)

    # By source & by domain
    by_source = {
        src: _win_block([j for j in judgements if j["source"] == src], cand_name, base_name)
        for src in sorted({j["source"] for j in judgements})
    }
    by_domain: dict[str, Any] = {}
    dom_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for j in judgements:
        dom_groups[f"{j['source']}:{j['domain']}"].append(j)
    for dom in sorted(dom_groups):
        by_domain[dom] = _win_block(dom_groups[dom], cand_name, base_name)

    # Failure diagnostics for candidate arm (why DPO is needed!)
    cand_zero_corr = sum(1 for j in judgements if j["scores"][cand_name]["correctness"] == 0.0)
    base_zero_corr = sum(1 for j in judgements if j["scores"][base_name]["correctness"] == 0.0)
    cand_low_corr = sum(1 for j in judgements if j["scores"][cand_name]["correctness"] <= 1.0)
    base_low_corr = sum(1 for j in judgements if j["scores"][base_name]["correctness"] <= 1.0)

    losses_list = [j for j in judgements if j["winner"] == base_name]
    zero_corr_list = [j for j in judgements if j["scores"][cand_name]["correctness"] == 0.0]

    return {
        "judge_model": judge_model,
        "rubric_version": RUBRIC_VERSION,
        "rubric_fingerprint": rubric_fingerprint(),
        "cand_arm": cand_name,
        "base_arm": base_name,
        "overall": _win_block(judgements, cand_name, base_name),
        "order_inconsistency_rate": round(inconsistency_rate, 4),
        "order_inconsistent_count": inconsistent,
        "mean_scores": mean_arm_scores,
        "paired_dimension_tests": paired_tests,
        "correctness_power_analysis": power,
        "length_diagnostics": {
            f"mean_chars_{cand_name}": round(mean_cand_len, 1),
            f"mean_chars_{base_name}": round(mean_base_len, 1),
            "length_ratio_cand_over_base": round(mean_cand_len / max(mean_base_len, 1.0), 4),
            "win_vs_length_delta_r": round(corr_win_len, 4),
        },
        "by_source": by_source,
        "by_domain": by_domain,
        "failure_diagnostics": {
            f"{cand_name}_correctness_0_count": cand_zero_corr,
            f"{base_name}_correctness_0_count": base_zero_corr,
            f"{cand_name}_correctness_le1_count": cand_low_corr,
            f"{base_name}_correctness_le1_count": base_low_corr,
            f"{cand_name}_loss_ids": [j["id"] for j in losses_list],
            f"{cand_name}_correctness_0_ids": [j["id"] for j in zero_corr_list],
        },
    }


def run_real_arena(
    responses_path: Path,
    *,
    policies_path: Path,
    out_dir: Path,
    cand_name: str = "sft",
    cand_field: str = "sft_response",
    base_name: str = "base",
    base_field: str = "base_response",
    limit: int = 0,
    concurrency: int = 8,
    seed: int = 1337,
    judge_model: str = "",
) -> dict[str, Any]:
    """Run resumable blind both-orders LLM judging over saved real-arena responses."""
    settings = get_settings()
    model = judge_model or settings.judge_model
    client = ChatClient(
        base_url=settings.judge_base_url,
        api_key=settings.judge_api_key,
        model=model,
        max_retries=settings.judge_max_retries,
    )

    rows: list[dict[str, Any]] = json.loads(responses_path.read_text(encoding="utf-8"))
    if limit > 0:
        # Take balanced slice across sources preserving order
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_src[r["source"]].append(r)
        picked: list[dict[str, Any]] = []
        per_src = limit // max(len(by_src), 1)
        rem = limit - per_src * len(by_src)
        for idx, src in enumerate(sorted(by_src)):
            picked.extend(by_src[src][: per_src + (1 if idx < rem else 0)])
        rows = picked

    policies_by_id = (
        {p.id: p for p in load_real_policies(policies_path)} if policies_path.exists() else {}
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "judgements.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["id"]] = rec
        log.info("Loaded %d cached judgements from %s", len(cached), cache_path)

    rng = random.Random(seed)
    swap_map = {r["id"]: bool(rng.getrandbits(1)) for r in rows}
    todo = [r for r in rows if r["id"] not in cached]
    log.info(
        "Judging %d/%d held-out tickets in both orders (%d cached) via %s",
        len(todo),
        len(rows),
        len(cached),
        model,
    )

    errors = 0
    if todo:
        with (
            cache_path.open("a", encoding="utf-8") as fh,
            ThreadPoolExecutor(max_workers=concurrency) as pool,
        ):
                futs = {
                    pool.submit(
                        judge_both_orders_row,
                        client,
                        model,
                        r,
                        policies_by_id=policies_by_id,
                        cand_name=cand_name,
                        cand_field=cand_field,
                        base_name=base_name,
                        base_field=base_field,
                        swap_first=swap_map[r["id"]],
                        temperature=settings.judge_temperature,
                        max_tokens=settings.judge_max_tokens,
                    ): r["id"]
                    for r in todo
                }
                for fut in tqdm(as_completed(futs), total=len(futs), desc="both-orders judge"):
                    tid = futs[fut]
                    try:
                        rec = fut.result()
                        cached[tid] = rec
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                    except (LLMError, Exception) as exc:  # noqa: BLE001
                        errors += 1
                        log.warning("Judge failed on %s: %s", tid, exc)

    ordered = [cached[r["id"]] for r in rows if r["id"] in cached]
    summary = summarize_judgements(
        ordered,
        cand_name=cand_name,
        base_name=base_name,
        judge_model=model,
        seed=seed,
    )
    summary["judge_errors"] = errors
    summary["requested_n"] = len(rows)
    (out_dir / "arena_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
