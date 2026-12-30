"""Typed records for the 100% real policy-grounded support dataset (ABCD + Doc2Dial)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RealSource = Literal["abcd", "doc2dial"]
RealSplit = Literal["train", "val", "heldout"]


class RealPolicy(BaseModel):
    """One real ground-truth policy/guideline or chunked document section."""

    id: str
    source: RealSource
    domain: str
    category: str
    title: str
    body: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RealSupportExample(BaseModel):
    """One substantive customer-support turn grounded in real policy excerpts."""

    id: str
    source: RealSource
    dialogue_id: str
    domain: str
    category: str
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    customer_query: str
    gold_response: str
    ground_truth_policy_ids: list[str] = Field(default_factory=list)
    distractor_policy_ids: list[str] = Field(default_factory=list)
    split: RealSplit
    metadata: dict[str, Any] = Field(default_factory=dict)


class RealDatasetReport(BaseModel):
    """Auditable quality, distribution, and leakage report for data/real/."""

    total_raw: int
    total_kept: int
    total_policies: int
    by_source: dict[str, int] = Field(default_factory=dict)
    by_split: dict[str, int] = Field(default_factory=dict)
    by_source_and_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_domain: dict[str, int] = Field(default_factory=dict)
    by_domain_and_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    drop_counts: dict[str, int] = Field(default_factory=dict)
    length_stats: dict[str, dict[str, float]] = Field(default_factory=dict)
    leakage_check: dict[str, Any] = Field(default_factory=dict)
