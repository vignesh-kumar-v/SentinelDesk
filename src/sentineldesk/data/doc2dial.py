"""Download and normalize Doc2Dial v1.0.1 (IBM Research, EMNLP 2020)."""

from __future__ import annotations

import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from ..logging_utils import get_logger
from .filters import (
    MAX_POLICY_WORDS,
    chunk_policy_text,
    clean_utterance,
    stratified_dialogue_split,
    word_count,
)
from .real_schema import RealPolicy, RealSplit, RealSupportExample

log = get_logger(__name__)

DOC2DIAL_ZIP_URL = "https://doc2dial.github.io/file/doc2dial_v1.0.1.zip"
DOC2DIAL_FILES: tuple[str, ...] = (
    "doc2dial_doc.json",
    "doc2dial_dial_train.json",
    "doc2dial_dial_validation.json",
)


def download_doc2dial(raw_dir: Path, *, force: bool = False) -> Path:
    """Idempotently download and extract Doc2Dial v1.0.1 JSONs into `raw_dir / 'doc2dial'`."""
    out_dir = raw_dir / "doc2dial"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((out_dir / f).exists() and (out_dir / f).stat().st_size > 0 for f in DOC2DIAL_FILES):
        return out_dir

    log.info("Downloading Doc2Dial archive from %s", DOC2DIAL_ZIP_URL)
    resp = httpx.get(DOC2DIAL_ZIP_URL, follow_redirects=True, timeout=120.0)
    resp.raise_for_status()
    if not resp.content:
        raise ValueError(f"Downloaded empty Doc2Dial archive from {DOC2DIAL_ZIP_URL}")

    target_set = set(DOC2DIAL_FILES)
    extracted: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in target_set:
                data = zf.read(member)
                if not data:
                    raise ValueError(f"Empty file {name} in Doc2Dial archive")
                dest = out_dir / name
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                extracted.add(name)

    missing = target_set - extracted
    if missing:
        raise ValueError(f"Doc2Dial archive missing expected files: {sorted(missing)}")
    return out_dir


def _build_doc2dial_policies(
    doc_payload: dict[str, Any],
) -> tuple[list[RealPolicy], dict[tuple[str, str], list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """Build <=400-word chunked RealPolicy records and exact (doc_id, sp_id) -> policy_id maps."""
    policies: list[RealPolicy] = []
    span_to_pids: dict[tuple[str, str], list[str]] = defaultdict(list)
    doc_to_pids: dict[str, list[str]] = defaultdict(list)
    domain_to_pids: dict[str, list[str]] = defaultdict(list)

    doc_data = doc_payload.get("doc_data") or {}
    for domain, docs in doc_data.items():
        for doc_id, doc in docs.items():
            title = str(doc.get("title") or doc_id).strip()
            spans = doc.get("spans") or {}

            # Group spans by section preserving span order.
            by_sec: dict[str, list[tuple[str, str]]] = defaultdict(list)
            for sp_key, sp in spans.items():
                sp_id = str(sp.get("id_sp") or sp_key)
                sec_id = str(sp.get("id_sec") or "sec_0")
                text = str(sp.get("text_sp") or "").strip()
                if text:
                    by_sec[sec_id].append((sp_id, text))

            for sec_id, sec_spans in by_sec.items():
                # Pack spans into <= MAX_POLICY_WORDS chunks while tracking which spans
                # live in each chunk so ground-truth span references map accurately.
                chunk_texts: list[str] = []
                chunk_sp_ids: list[list[str]] = []
                buf_texts: list[str] = []
                buf_sps: list[str] = []
                buf_words = 0

                for sp_id, text in sec_spans:
                    w = word_count(text)
                    if w > MAX_POLICY_WORDS:
                        if buf_texts:
                            chunk_texts.append(" ".join(buf_texts))
                            chunk_sp_ids.append(list(buf_sps))
                            buf_texts, buf_sps, buf_words = [], [], 0
                        for sub in chunk_policy_text(text, max_words=MAX_POLICY_WORDS):
                            chunk_texts.append(sub)
                            chunk_sp_ids.append([sp_id])
                        continue
                    if buf_words + w > MAX_POLICY_WORDS and buf_texts:
                        chunk_texts.append(" ".join(buf_texts))
                        chunk_sp_ids.append(list(buf_sps))
                        buf_texts, buf_sps, buf_words = [], [], 0
                    buf_texts.append(text)
                    buf_sps.append(sp_id)
                    buf_words += w

                if buf_texts:
                    chunk_texts.append(" ".join(buf_texts))
                    chunk_sp_ids.append(list(buf_sps))

                for idx, (body, sp_ids) in enumerate(zip(chunk_texts, chunk_sp_ids, strict=True)):
                    pid = (
                        f"doc2dial:{doc_id}#{sec_id}"
                        if len(chunk_texts) == 1
                        else f"doc2dial:{doc_id}#{sec_id}#c{idx}"
                    )
                    policies.append(
                        RealPolicy(
                            id=pid,
                            source="doc2dial",
                            domain=domain,
                            category=domain,
                            title=title,
                            body=body,
                            metadata={"doc_id": doc_id, "sec_id": sec_id, "span_ids": sp_ids},
                        )
                    )
                    doc_to_pids[doc_id].append(pid)
                    domain_to_pids[domain].append(pid)
                    for sp_id in sp_ids:
                        if pid not in span_to_pids[(doc_id, sp_id)]:
                            span_to_pids[(doc_id, sp_id)].append(pid)

    return policies, dict(span_to_pids), dict(doc_to_pids), dict(domain_to_pids)


def _iter_dialogues(payload: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    rows: list[tuple[str, str, dict[str, Any]]] = []
    dial_data = payload.get("dial_data") or {}
    for domain, by_doc in dial_data.items():
        for doc_id, dialogues in by_doc.items():
            for dial in dialogues:
                rows.append((domain, doc_id, dial))
    return rows


def _merge_doc2dial_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean utterances and merge consecutive same-role turns while preserving span references."""
    merged: list[dict[str, Any]] = []
    for turn in turns:
        role = str(turn.get("role", "")).strip().lower()
        if role not in ("user", "agent"):
            continue
        text = clean_utterance(str(turn.get("utterance", "")))
        if not text:
            continue
        refs = list(turn.get("references") or [])
        da = str(turn.get("da") or "")
        if merged and merged[-1]["role"] == role:
            merged[-1]["utterance"] = f"{merged[-1]['utterance']} {text}"
            merged[-1]["references"].extend(refs)
            if da and not merged[-1]["da"]:
                merged[-1]["da"] = da
        else:
            merged.append({"role": role, "utterance": text, "references": refs, "da": da})
    return merged


def load_doc2dial(
    doc2dial_dir: Path,
    *,
    seed: int = 1337,
    val_frac: float = 0.1,
    max_distractors: int = 4,
) -> tuple[list[RealPolicy], list[RealSupportExample]]:
    """Parse Doc2Dial raw JSONs into unified RealPolicy and RealSupportExample lists."""
    doc_payload = json.loads((doc2dial_dir / "doc2dial_doc.json").read_text(encoding="utf-8"))
    train_payload = json.loads((doc2dial_dir / "doc2dial_dial_train.json").read_text(encoding="utf-8"))
    val_payload = json.loads(
        (doc2dial_dir / "doc2dial_dial_validation.json").read_text(encoding="utf-8")
    )

    policies, span_to_pids, doc_to_pids, domain_to_pids = _build_doc2dial_policies(doc_payload)

    train_dials = _iter_dialogues(train_payload)
    val_dials = _iter_dialogues(val_payload)

    train_dial_domains = {
        str(dial["dial_id"]): domain for domain, _, dial in train_dials
    }
    split_map = stratified_dialogue_split(train_dial_domains, val_frac=val_frac, seed=seed)

    rng = random.Random(seed)
    examples: list[RealSupportExample] = []

    def _process(
        rows: list[tuple[str, str, dict[str, Any]]],
        fixed_split: RealSplit | None,
    ) -> None:
        for domain, doc_id, dial in rows:
            dial_id = str(dial["dial_id"])
            split: RealSplit = fixed_split if fixed_split is not None else split_map[dial_id]
            turns = _merge_doc2dial_turns(dial.get("turns") or [])

            history: list[dict[str, str]] = []
            pair_idx = 0
            i = 0
            while i < len(turns):
                cur = turns[i]
                role = cur["role"]
                text = cur["utterance"]
                if role == "user" and i + 1 < len(turns) and turns[i + 1]["role"] == "agent":
                    agent_turn = turns[i + 1]
                    agent_text = agent_turn["utterance"]
                    refs = agent_turn["references"]
                    gt_pids: list[str] = []
                    for ref in refs:
                        sp_id = str(ref.get("sp_id") or "")
                        for pid in span_to_pids.get((doc_id, sp_id), []):
                            if pid not in gt_pids:
                                gt_pids.append(pid)

                    if agent_text and gt_pids:
                        siblings = [pid for pid in doc_to_pids.get(doc_id, []) if pid not in gt_pids]
                        if not siblings:
                            siblings = [
                                pid for pid in domain_to_pids.get(domain, []) if pid not in gt_pids
                            ]
                        distractors = (
                            rng.sample(siblings, max_distractors)
                            if len(siblings) > max_distractors
                            else list(siblings)
                        )
                        pair_idx += 1
                        examples.append(
                            RealSupportExample(
                                id=f"doc2dial:{dial_id}:t{pair_idx}",
                                source="doc2dial",
                                dialogue_id=f"doc2dial:{dial_id}",
                                domain=domain,
                                category=domain,
                                conversation_history=list(history),
                                customer_query=text,
                                gold_response=agent_text,
                                ground_truth_policy_ids=gt_pids,
                                distractor_policy_ids=distractors,
                                split=split,
                                metadata={
                                    "doc_id": doc_id,
                                    "turn_index": pair_idx,
                                    "da": agent_turn["da"],
                                    "query_words": word_count(text),
                                    "response_words": word_count(agent_text),
                                },
                            )
                        )
                    history.append({"role": "customer", "content": text})
                    if agent_text:
                        history.append({"role": "agent", "content": agent_text})
                    i += 2
                else:
                    mapped_role = "customer" if role == "user" else "agent"
                    history.append({"role": mapped_role, "content": text})
                    i += 1

    _process(train_dials, fixed_split=None)
    _process(val_dials, fixed_split="heldout")
    return policies, examples
