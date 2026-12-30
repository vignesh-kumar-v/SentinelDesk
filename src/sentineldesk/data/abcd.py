"""Download and normalize the Action-Based Conversations Dataset (ABCD, ASAPP)."""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from ..logging_utils import get_logger
from .filters import MAX_POLICY_WORDS, chunk_policy_text, word_count
from .real_schema import RealPolicy, RealSplit, RealSupportExample

log = get_logger(__name__)

ABCD_BASE_URL = "https://raw.githubusercontent.com/asappresearch/abcd/master/data"
ABCD_FILES: tuple[str, ...] = (
    "abcd_v1.1.json.gz",
    "guidelines.json",
    "kb.json",
    "ontology.json",
)
_SPLIT_MAP: dict[str, RealSplit] = {
    "train": "train",
    "dev": "val",
    "test": "heldout",
}


def download_abcd(raw_dir: Path, *, force: bool = False) -> Path:
    """Idempotently download ABCD raw files into `raw_dir / 'abcd'`."""
    out_dir = raw_dir / "abcd"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ABCD_FILES:
        dest = out_dir / fname
        if not force and dest.exists() and dest.stat().st_size > 0:
            continue
        url = f"{ABCD_BASE_URL}/{fname}"
        log.info("Downloading ABCD file %s", url)
        resp = httpx.get(url, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        if not resp.content:
            raise ValueError(f"Downloaded empty ABCD file from {url}")
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(resp.content)
        tmp.replace(dest)
    return out_dir


def _extract_guideline_texts(raw: Any) -> list[str]:
    """Flatten ABCD guidelines entries (strings, lists, or {text, subtext} dicts)."""
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            out.extend(_extract_guideline_texts(item))
        return out
    if isinstance(raw, dict):
        parts: list[str] = []
        text = raw.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
        subtext = raw.get("subtext")
        if isinstance(subtext, list):
            for s in subtext:
                if isinstance(s, str) and s.strip():
                    parts.append(s.strip())
        elif isinstance(subtext, str) and subtext.strip():
            parts.append(subtext.strip())
        if parts:
            return [" ".join(parts)]
        out = []
        for val in raw.values():
            out.extend(_extract_guideline_texts(val))
        return out
    return []


def _build_subflow_to_flow(ontology: dict[str, Any], convos: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """Map every ABCD subflow to its parent flow from ontology.json + conversations."""
    mapping: dict[str, str] = {}
    flows = ontology.get("flows")
    if isinstance(flows, dict):
        for flow, subflows in flows.items():
            if isinstance(subflows, list):
                for sf in subflows:
                    mapping[str(sf)] = str(flow)
    # Also inspect conversations so any subflow not listed under ontology["flows"] is still mapped.
    for split_rows in convos.values():
        if not isinstance(split_rows, list):
            continue
        for row in split_rows:
            scen = row.get("scenario") or {}
            flow = scen.get("flow")
            subflow = scen.get("subflow")
            if flow and subflow and str(subflow) not in mapping:
                mapping[str(subflow)] = str(flow)
    return mapping


def _build_abcd_policies(
    guidelines_raw: Any,
    kb_raw: dict[str, Any],
    subflow_to_flow: dict[str, str],
) -> tuple[list[RealPolicy], dict[str, list[str]], dict[str, list[str]]]:
    """Construct chunked RealPolicy records per ABCD subflow."""
    all_subflows = sorted(set(subflow_to_flow.keys()) | set(kb_raw.keys()))
    if isinstance(guidelines_raw, dict):
        all_subflows = sorted(set(all_subflows) | set(guidelines_raw.keys()))

    global_guidelines: list[str] = []
    if isinstance(guidelines_raw, list):
        global_guidelines = _extract_guideline_texts(guidelines_raw)

    policies: list[RealPolicy] = []
    subflow_to_pids: dict[str, list[str]] = {}
    flow_to_pids: dict[str, list[str]] = defaultdict(list)

    for subflow in all_subflows:
        flow = subflow_to_flow.get(subflow, "general")
        parts: list[str] = []

        if isinstance(guidelines_raw, dict) and subflow in guidelines_raw:
            parts.extend(_extract_guideline_texts(guidelines_raw[subflow]))

        actions = kb_raw.get(subflow)
        if isinstance(actions, list) and actions:
            action_str = " -> ".join(str(a) for a in actions)
            parts.append(f"Required workflow steps for {subflow.replace('_', ' ')}: {action_str}.")

        if not parts and global_guidelines:
            parts.append(
                f"Support policy for {flow.replace('_', ' ')} / {subflow.replace('_', ' ')}: "
                + " ".join(global_guidelines[:3])
            )

        body = " ".join(parts).strip()
        if not body:
            continue

        chunks = chunk_policy_text(body, max_words=MAX_POLICY_WORDS)
        pids: list[str] = []
        for idx, chunk in enumerate(chunks):
            pid = f"abcd:{subflow}" if len(chunks) == 1 else f"abcd:{subflow}#c{idx}"
            title = subflow.replace("_", " ").title()
            policies.append(
                RealPolicy(
                    id=pid,
                    source="abcd",
                    domain=flow,
                    category=flow,
                    title=title,
                    body=chunk,
                    metadata={
                        "subflow": subflow,
                        "workflow_actions": actions if isinstance(actions, list) else [],
                    },
                )
            )
            pids.append(pid)
            flow_to_pids[flow].append(pid)
        subflow_to_pids[subflow] = pids

    return policies, subflow_to_pids, dict(flow_to_pids)


def _merge_turns(raw_turns: list[Any]) -> list[tuple[str, str]]:
    """Keep customer/agent utterances only, merging consecutive same-speaker messages."""
    merged: list[tuple[str, str]] = []
    for item in raw_turns:
        if not isinstance(item, list | tuple) or len(item) < 2:
            continue
        speaker = str(item[0]).strip().lower()
        text = str(item[1]).strip()
        if speaker not in ("customer", "agent") or not text:
            continue
        if merged and merged[-1][0] == speaker:
            merged[-1] = (speaker, f"{merged[-1][1]} {text}")
        else:
            merged.append((speaker, text))
    return merged


def load_abcd(
    abcd_dir: Path,
    *,
    seed: int = 1337,
    max_distractors: int = 4,
) -> tuple[list[RealPolicy], list[RealSupportExample]]:
    """Parse ABCD raw files into unified RealPolicy and RealSupportExample lists."""
    with gzip.open(abcd_dir / "abcd_v1.1.json.gz", "rt", encoding="utf-8") as fh:
        convos = json.load(fh)
    guidelines_raw = json.loads((abcd_dir / "guidelines.json").read_text(encoding="utf-8"))
    kb_raw = json.loads((abcd_dir / "kb.json").read_text(encoding="utf-8"))
    ontology = json.loads((abcd_dir / "ontology.json").read_text(encoding="utf-8"))

    subflow_to_flow = _build_subflow_to_flow(ontology, convos)
    policies, subflow_to_pids, flow_to_pids = _build_abcd_policies(
        guidelines_raw, kb_raw, subflow_to_flow
    )

    rng = random.Random(seed)
    examples: list[RealSupportExample] = []

    for raw_split, split in _SPLIT_MAP.items():
        rows = convos.get(raw_split) or []
        for convo in rows:
            convo_id = convo.get("convo_id")
            scenario = convo.get("scenario") or {}
            subflow = str(scenario.get("subflow", "")).strip()
            flow = str(scenario.get("flow") or subflow_to_flow.get(subflow, "general")).strip()

            gt_pids = subflow_to_pids.get(subflow, [])
            if not gt_pids:
                continue

            siblings = [pid for pid in flow_to_pids.get(flow, []) if pid not in gt_pids]
            if len(siblings) > max_distractors:
                distractors = rng.sample(siblings, max_distractors)
            else:
                distractors = list(siblings)

            raw_turns = convo.get("original") or convo.get("delexicalized") or []
            merged = _merge_turns(raw_turns)

            history: list[dict[str, str]] = []
            turn_pair_idx = 0
            i = 0
            while i < len(merged):
                speaker, text = merged[i]
                if speaker == "customer" and i + 1 < len(merged) and merged[i + 1][0] == "agent":
                    agent_text = merged[i + 1][1]
                    turn_pair_idx += 1
                    examples.append(
                        RealSupportExample(
                            id=f"abcd:{convo_id}:t{turn_pair_idx}",
                            source="abcd",
                            dialogue_id=f"abcd:{convo_id}",
                            domain=flow,
                            category=flow,
                            conversation_history=list(history),
                            customer_query=text,
                            gold_response=agent_text,
                            ground_truth_policy_ids=list(gt_pids),
                            distractor_policy_ids=list(distractors),
                            split=split,
                            metadata={
                                "subflow": subflow,
                                "turn_index": turn_pair_idx,
                                "query_words": word_count(text),
                                "response_words": word_count(agent_text),
                            },
                        )
                    )
                    history.append({"role": "customer", "content": text})
                    history.append({"role": "agent", "content": agent_text})
                    i += 2
                else:
                    history.append({"role": speaker, "content": text})
                    i += 1

    return policies, examples
