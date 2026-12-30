"""Quality filtering, policy chunking, deduplication, and leakage checks for real support data."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any, Literal

from .real_schema import RealPolicy, RealSupportExample

MIN_QUERY_WORDS = 4
MIN_RESPONSE_WORDS = 8
MAX_INPUT_WORDS = 800
MAX_RESPONSE_WORDS = 400
MAX_POLICY_WORDS = 400

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_FOOTNOTE_RE = re.compile(r"\[\s*\d+\s*\]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!])")
_META_ARTIFACT_RE = re.compile(r"\[(?:ignore|end\s+conversation)\]", re.IGNORECASE)

# Bounded boilerplate greeting/closing/acknowledgment/stall phrases stripped when testing
# whether a reply carries any substantive content beyond polite filler. Every pattern
# is bounded to the boilerplate phrase itself (never greedy `[^.!?]*`) so comma-joined
# openings or mid-sentence phrases like "take care" / "no problem" never erase real
# answers or verification requests.
_FILLER_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"(?:^|[.!?]\s+)(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))(?:\s+there)?(?:\s+[a-z]{1,20})?\s*[,!.?]?",
        r"\b(?:(?:you(?:'re|\s+are)|your)\s+(?:very\s+|most\s+)?welcome|(?:it\s+was\s+)?(?:a\s+|my\s+)?pleasure(?:\s+to\s+(?:help|assist)(?:\s+you)?)?|glad\s+i\s+could\s+help|happy\s+to\s+help)\s*[,!.?]?",
        r"(?:^|[,!.?]\s+)(?:o\.?k\.?\s+)?no\s+problem(?:\s+at\s+all)?\s*[,!.?]?",
        r"\b(?:is\s+there\s+)?anything\s+else(?:\s+that)?\s+i\s+can\s+(?:(?:help|assist)\s+(?:you\s+)?with|do\s+for\s+you)(?:\s+today)?\s*[.!?]?",
        r"\b(?:can\s+i\s+(?:help|assist)\s+you\s+with\s+anything\s+else|is\s+that\s+all\s+i\s+can\s+do\s+for\s+you)(?:\s+today)?\s*[.!?]?",
        r"\b(?:thank\s+you|thanks)(?:\s+so\s+much)?(?:\s+for\s+(?:contacting|reaching\s+out(?:\s+to)?|chatting(?:\s+with)?|shopping(?:\s+with)?|your\s+patience|waiting))(?:\s+(?:us|acmecorp|support|customer\s+support|customer\s+service|today))*\s*[,!.?]?",
        r"\b(?:i\s+hope\s+you\s+)?have\s+a\s+(?:great|good|wonderful|nice|lovely)\s+(?:day|evening|weekend|rest\s+of\s+your\s+day)\s*[,!.?]?",
        r"\b(?:please\s+)?(?:be\s+safe(?:\s+and\s+stay\s+well)?|stay\s+(?:safe|well))\s*[,!.?]?",
        r"(?:^|[,!.?]\s+)(?:goodbye|bye|take\s+care|cheers|best\s+regards)\s*[,!.?]?(?=$|\s*[,!.?])",
        # Bounded live-chat stall/hold phrases ("sure! let me check that. one moment please").
        r"(?:^|[.!?]\s+)(?:sure|ok|okay|great|awesome|certainly|of\s+course|alright|all\s+right|got\s+it|understood|oh(?:\s+no)?|ah(?:\s+ok)?)(?:\s+thing)?\s*[,!.?]?",
        r"\b(?:please\s+)?(?:hold\s+on|hang\s+on|bear\s+with\s+me|give\s+me|just)\s+(?:a\s+|one\s+)?(?:moment|second|sec|minute|min)(?:\s+please)?(?:\s+(?:while\s+i\s+|to\s+)(?:check|look\s+into|pull\s+up|verify|find)\s+(?:that|this|it|the\s+information)(?:\s+for\s+you)?)?\s*[,!.?]?",
        r"\b(?:one|just\s+a)\s+(?:moment|second|sec|minute|min)(?:\s+please)?\s*[,!.?]?",
        r"\b(?:let\s+me|i(?:'ll|\s+will|\s+can))\s+(?:check|look\s+into|look\s+that\s+up|pull\s+(?:that|it)\s+up|fix\s+that|see\s+(?:what\s+i\s+can\s+do|how\s+i\s+can\s+help\s+you))(?:\s+(?:on\s+)?(?:that|this|it))?(?:\s+for\s+you)?(?:\s+(?:right\s+now|right\s+away))?\s*[,!.?—-]?",
        r"\bi\s+am\s+glad\s+to\s+hear(?:\s+(?:you(?:'re|\s+are)\s+)?all\s+set(?:\s+then)?)?\s*[,!.?]?",
    )
)


def clean_utterance(text: str) -> str:
    """Strip footnote citations, fix detokenized space-before-punctuation, and normalize spaces."""
    cleaned = _FOOTNOTE_RE.sub("", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def has_meta_artifact(ex: RealSupportExample) -> bool:
    """Return True if customer_query or gold_response contains crowdworker annotation meta-text."""
    return bool(
        _META_ARTIFACT_RE.search(ex.customer_query)
        or _META_ARTIFACT_RE.search(ex.gold_response)
    )


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for deduplication."""
    cleaned = _NON_ALNUM_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def word_count(text: str) -> int:
    return len(text.split())


def chunk_policy_text(text: str, max_words: int = MAX_POLICY_WORDS) -> list[str]:
    """Split policy text into chunks of at most `max_words` words without dropping words."""
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    # Prefer sentence boundaries when sentences fit inside max_words.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(words)) if s.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for sent in sentences:
        s_words = sent.split()
        if len(s_words) > max_words:
            if buf:
                chunks.append(" ".join(buf))
                buf, buf_len = [], 0
            for i in range(0, len(s_words), max_words):
                chunks.append(" ".join(s_words[i : i + max_words]))
            continue
        if buf_len + len(s_words) > max_words and buf:
            chunks.append(" ".join(buf))
            buf, buf_len = [], 0
        buf.extend(s_words)
        buf_len += len(s_words)

    if buf:
        chunks.append(" ".join(buf))
    return chunks


def is_filler_response(text: str) -> bool:
    """Return True if the response is pure greeting/closing/acknowledgment filler."""
    residual = text.strip()
    for pat in _FILLER_CLAUSE_PATTERNS:
        residual = pat.sub(" ", residual)
    residual_words = normalize_text(residual).split()
    return len(residual_words) < 4


def _dedup_key(ex: RealSupportExample) -> tuple[str, tuple[str, ...]]:
    return (normalize_text(ex.customer_query), tuple(sorted(ex.ground_truth_policy_ids)))


def _dialogue_input_words(ex: RealSupportExample) -> int:
    hist_words = sum(word_count(turn.get("content", "")) for turn in ex.conversation_history)
    return hist_words + word_count(ex.customer_query)


def filter_and_deduplicate(
    examples: list[RealSupportExample],
    policies_by_id: dict[str, RealPolicy],
) -> tuple[list[RealSupportExample], dict[str, int]]:
    """Apply quality filters and within/cross-split deduplication with auditable drop counts."""
    drops: dict[str, int] = {
        "missing_grounding": 0,
        "meta_artifact": 0,
        "short_query": 0,
        "short_response": 0,
        "filler_response": 0,
        "excessive_input_length": 0,
        "excessive_response_length": 0,
        "within_split_duplicate": 0,
        "cross_split_duplicate": 0,
    }

    passed: list[RealSupportExample] = []
    for ex in examples:
        if not ex.ground_truth_policy_ids or any(
            pid not in policies_by_id or not policies_by_id[pid].body.strip()
            for pid in ex.ground_truth_policy_ids
        ):
            drops["missing_grounding"] += 1
            continue
        if has_meta_artifact(ex):
            drops["meta_artifact"] += 1
            continue
        if word_count(ex.customer_query) < MIN_QUERY_WORDS:
            drops["short_query"] += 1
            continue
        if word_count(ex.gold_response) < MIN_RESPONSE_WORDS:
            drops["short_response"] += 1
            continue
        if is_filler_response(ex.gold_response):
            drops["filler_response"] += 1
            continue
        if _dialogue_input_words(ex) > MAX_INPUT_WORDS:
            drops["excessive_input_length"] += 1
            continue
        if word_count(ex.gold_response) > MAX_RESPONSE_WORDS:
            drops["excessive_response_length"] += 1
            continue
        passed.append(ex)

    # First deduplicate within each split (keeping eval splits intact first).
    seen_by_split: dict[str, set[tuple[str, tuple[str, ...]]]] = {
        "heldout": set(),
        "val": set(),
        "train": set(),
    }
    within_kept: list[RealSupportExample] = []
    for ex in passed:
        key = _dedup_key(ex)
        if key in seen_by_split[ex.split]:
            drops["within_split_duplicate"] += 1
            continue
        seen_by_split[ex.split].add(key)
        within_kept.append(ex)

    # Remove any train example whose normalized query+grounding appears in val or heldout.
    eval_keys = seen_by_split["val"] | seen_by_split["heldout"]
    final_kept: list[RealSupportExample] = []
    for ex in within_kept:
        if ex.split == "train" and _dedup_key(ex) in eval_keys:
            drops["cross_split_duplicate"] += 1
            continue
        final_kept.append(ex)

    return final_kept, drops


def stratified_dialogue_split(
    dialogue_domains: dict[str, str],
    val_frac: float,
    seed: int,
) -> dict[str, Literal["train", "val"]]:
    """Deterministically split dialogue IDs into train/val stratified by domain."""
    by_domain: dict[str, list[str]] = defaultdict(list)
    for dial_id, domain in sorted(dialogue_domains.items()):
        by_domain[domain].append(dial_id)

    rng = random.Random(seed)
    assignment: dict[str, Literal["train", "val"]] = {}
    for domain in sorted(by_domain):
        ids = list(by_domain[domain])
        rng.shuffle(ids)
        n_val = round(len(ids) * val_frac)
        if val_frac > 0 and len(ids) >= 2:
            n_val = max(1, min(n_val, len(ids) - 1))
        for i, dial_id in enumerate(ids):
            assignment[dial_id] = "val" if i < n_val else "train"
    return assignment


def verify_no_leakage(examples: list[RealSupportExample]) -> dict[str, Any]:
    """Verify zero dialogue_id sharing across splits and zero train/eval key overlap."""
    dials_by_split: dict[str, set[str]] = defaultdict(set)
    keys_by_split: dict[str, set[tuple[str, tuple[str, ...]]]] = defaultdict(set)
    for ex in examples:
        dials_by_split[ex.split].add(ex.dialogue_id)
        keys_by_split[ex.split].add(_dedup_key(ex))

    shared_dialogues: set[str] = set()
    splits = list(dials_by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            shared_dialogues |= dials_by_split[splits[i]] & dials_by_split[splits[j]]

    train_eval_overlap = keys_by_split["train"] & (keys_by_split["val"] | keys_by_split["heldout"])
    return {
        "ok": len(shared_dialogues) == 0 and len(train_eval_overlap) == 0,
        "shared_dialogue_ids": len(shared_dialogues),
        "train_eval_key_overlaps": len(train_eval_overlap),
    }
