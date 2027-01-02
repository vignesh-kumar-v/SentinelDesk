"""Build length-checked, both-orders-verified DPO preference pairs from real candidates."""

from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..config import get_settings
from ..data.kb import load_real_policies
from ..data.schema import PreferencePair, write_jsonl
from ..llm import ChatClient, LLMError
from ..logging_utils import get_logger
from ..prefs.rubric import RUBRIC_VERSION
from .real_arena import judge_both_orders_row

log = get_logger(__name__)


def build_real_dpo_pairs(
    candidates_path: Path,
    *,
    policies_path: Path,
    out_dir: Path,
    limit: int = 0,
    concurrency: int = 8,
    min_margin: float = 0.5,
    seed: int = 1337,
    judge_model: str = "",
) -> dict[str, Any]:
    """Judge (grounded vs contrast) candidates in both orders and emit clean DPO pairs."""
    settings = get_settings()
    model = judge_model or settings.judge_model
    client = ChatClient(
        base_url=settings.judge_base_url,
        api_key=settings.judge_api_key,
        model=model,
        max_retries=settings.judge_max_retries,
    )

    rows: list[dict[str, Any]] = [
        json.loads(line)
        for line in candidates_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        rows = rows[:limit]

    policies_by_id = (
        {p.id: p for p in load_real_policies(policies_path)} if policies_path.exists() else {}
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "pair_judgements.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["id"]] = rec
        log.info("Loaded %d cached pair judgements from %s", len(cached), cache_path)

    rng = random.Random(seed)
    swap_map = {r["id"]: bool(rng.getrandbits(1)) for r in rows}
    todo = [r for r in rows if r["id"] not in cached]
    log.info("Judging %d/%d candidate pairs in both orders via %s", len(todo), len(rows), model)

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
                    cand_name="grounded",
                    cand_field="grounded",
                    base_name="contrast",
                    base_field="contrast",
                    swap_first=swap_map[r["id"]],
                    temperature=settings.judge_temperature,
                    max_tokens=settings.judge_max_tokens,
                ): r["id"]
                for r in todo
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc="judge DPO pairs"):
                tid = futs[fut]
                try:
                    rec = fut.result()
                    cached[tid] = rec
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                except (LLMError, Exception) as exc:  # noqa: BLE001
                    errors += 1
                    log.warning("Pair judge failed on %s: %s", tid, exc)

    rows_by_id = {r["id"]: r for r in rows}
    pairs: list[PreferencePair] = []
    inconsistent = 0
    ties = 0
    low_margin = 0
    chosen_strat_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    for r in rows:
        j = cached.get(r["id"])
        if not j:
            continue
        if not j["consistent"]:
            inconsistent += 1
            continue
        winner = j["winner"]
        if winner == "tie":
            ties += 1
            continue
        loser = "contrast" if winner == "grounded" else "grounded"
        margin = float(j["scores"][winner]["total"]) - float(j["scores"][loser]["total"])
        if margin < min_margin:
            low_margin += 1
            continue

        chosen_text = rows_by_id[r["id"]][winner].strip()
        rejected_text = rows_by_id[r["id"]][loser].strip()
        if not chosen_text or not rejected_text or chosen_text == rejected_text:
            continue

        chosen_strat_counts[winner] += 1
        source_counts[r["source"]] += 1
        pairs.append(
            PreferencePair(
                ticket_id=r["id"],
                prompt=r["prompt"],
                chosen=chosen_text,
                rejected=rejected_text,
                chosen_strategy=winner,
                rejected_strategy=loser,
                margin=round(margin, 4),
                agreement="both_orders",
                rubric_version=RUBRIC_VERSION,
                judge_model=model,
            )
        )

    pairs_path = out_dir / "pairs.jsonl"
    write_jsonl(pairs_path, pairs)

    mean_c = sum(len(p.chosen) for p in pairs) / max(len(pairs), 1)
    mean_r = sum(len(p.rejected) for p in pairs) / max(len(pairs), 1)
    summary = {
        "candidates_total": len(rows),
        "judged_total": sum(1 for r in rows if r["id"] in cached),
        "pairs_kept": len(pairs),
        "yield_rate": round(len(pairs) / max(len(rows), 1), 4),
        "order_inconsistent": inconsistent,
        "consistent_ties": ties,
        "dropped_low_margin": low_margin,
        "judge_errors": errors,
        "by_source": dict(source_counts),
        "chosen_strategy": dict(chosen_strat_counts),
        "mean_chosen_chars": round(mean_c, 1),
        "mean_rejected_chars": round(mean_r, 1),
        "length_ratio_chosen_over_rejected": round(mean_c / max(mean_r, 1.0), 4),
        "pairs_path": str(pairs_path),
    }
    (out_dir / "pairs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
