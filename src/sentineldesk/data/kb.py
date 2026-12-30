"""The support knowledge base: ground-truth policies from data/real/policies.jsonl (and legacy YAML)."""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import Paths
from .real_schema import RealPolicy, RealSupportExample
from .schema import CATEGORIES, Category, Policy, read_jsonl

KB_PATH = Paths.configs / "policies.yaml"
REAL_KB_PATH = Paths.real / "policies.jsonl"


# ------------------------------------------------------------------ real KB
@lru_cache(maxsize=8)
def _load_real_cached(resolved_path: Path) -> tuple[RealPolicy, ...]:
    policies = read_jsonl(resolved_path, RealPolicy)
    ids = [p.id for p in policies]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate policy ids in {resolved_path}")
    return tuple(policies)


@lru_cache(maxsize=8)
def _real_by_id(resolved_path: Path) -> dict[str, RealPolicy]:
    return {p.id: p for p in _load_real_cached(resolved_path)}


def load_real_policies(path: Path | None = None) -> list[RealPolicy]:
    """Load all real policies from data/real/policies.jsonl (or a custom path)."""
    target = (path or REAL_KB_PATH).resolve()
    return list(_load_real_cached(target))


def get_real_policy(policy_id: str, path: Path | None = None) -> RealPolicy:
    target = (path or REAL_KB_PATH).resolve()
    try:
        return _real_by_id(target)[policy_id]
    except KeyError as exc:
        raise KeyError(f"unknown real policy id {policy_id!r}") from exc


def real_policies_for_category(
    category: str,
    *,
    source: str | None = None,
    path: Path | None = None,
) -> list[RealPolicy]:
    return [
        p
        for p in load_real_policies(path)
        if p.category == category and (source is None or p.source == source)
    ]


def render_real_policies(
    policy_ids: list[str],
    *,
    policies_by_id: dict[str, RealPolicy] | None = None,
    path: Path | None = None,
) -> str:
    """Format real policies as the context block an agent or judge sees."""
    if not policy_ids:
        return "(no policy excerpts available)"
    lookup = policies_by_id if policies_by_id is not None else _real_by_id((path or REAL_KB_PATH).resolve())
    parts = []
    for pid in policy_ids:
        if pid not in lookup:
            raise KeyError(f"unknown real policy id {pid!r}")
        p = lookup[pid]
        parts.append(f"[{p.id}] {p.title}\n{' '.join(p.body.split())}")
    return "\n\n".join(parts)


def retrieve_for_real_example(
    example: RealSupportExample,
    *,
    include_distractors: bool = True,
    shuffle_seed: int | None = None,
) -> list[str]:
    """Return deduplicated ground-truth (+ optional distractor) policy IDs for a real turn."""
    ordered: list[str] = []
    for pid in example.ground_truth_policy_ids:
        if pid not in ordered:
            ordered.append(pid)
    if include_distractors:
        for pid in example.distractor_policy_ids:
            if pid not in ordered:
                ordered.append(pid)
    if shuffle_seed is not None and len(ordered) > 1:
        rng = random.Random(shuffle_seed)
        rng.shuffle(ordered)
    return ordered


# ------------------------------------------------------------------ legacy KB (configs/policies.yaml)
@lru_cache(maxsize=1)
def load_policies() -> list[Policy]:
    rows = yaml.safe_load(KB_PATH.read_text(encoding="utf-8"))
    policies = [Policy.model_validate(r) for r in rows]
    ids = [p.id for p in policies]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate policy ids in configs/policies.yaml")
    missing = set(CATEGORIES) - {p.category for p in policies}
    if missing:
        raise ValueError(f"no policies for categories: {sorted(missing)}")
    return policies


@lru_cache(maxsize=1)
def _by_id() -> dict[str, Policy]:
    return {p.id: p for p in load_policies()}


def get_policy(policy_id: str) -> Policy:
    try:
        return _by_id()[policy_id]
    except KeyError as exc:
        raise KeyError(f"unknown policy id {policy_id!r}") from exc


def policies_for_category(category: Category) -> list[Policy]:
    return [p for p in load_policies() if p.category == category]


def render_policies(policy_ids: list[str]) -> str:
    """Format policies as the context block an agent or judge sees."""
    if not policy_ids:
        return "(no policy excerpts available)"
    parts = []
    for pid in policy_ids:
        p = get_policy(pid)
        parts.append(f"[{p.id}] {p.title}\n{' '.join(p.body.split())}")
    return "\n\n".join(parts)


def retrieve_for_ticket(category: Category, policy_ids: list[str] | None = None) -> list[str]:
    """Context the resolution agent gets at inference time.

    Deliberately category-level rather than the exact policy the ticket was written
    from: handing the agent precisely the one right policy would make the task
    trivial and the preference signal meaningless. It has to pick the relevant one
    out of the category, which is where responses actually differ in correctness.
    """
    cat_ids = [p.id for p in policies_for_category(category)]
    if policy_ids:
        # keep the ticket's own policies first, then the rest of the category
        ordered = [pid for pid in policy_ids if pid in cat_ids]
        ordered += [pid for pid in cat_ids if pid not in ordered]
        return ordered
    return cat_ids
