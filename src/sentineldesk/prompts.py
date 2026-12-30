"""Canonical prompts.

The resolution agent's system prompt and user-prompt layout live here and nowhere
else. Candidate generation (Phase 1), DPO/SFT tokenisation (Phase 2) and the served
agent (Phase 3/4) all build their prompts from this module, so the token positions
the model trains on are the ones it later sees at inference. A drift between those
two is invisible in the loss curve and only shows up as a tuned model that
underperforms its own training metrics.
"""

from __future__ import annotations

from pathlib import Path

from .data.kb import render_policies, render_real_policies
from .data.real_schema import RealPolicy

RESOLUTION_SYSTEM = (
    "You are a customer support agent. Answer the customer's message using only the "
    "policy excerpts provided. Be direct and concise: lead with the answer, then the "
    "concrete next step. Do not invent policy, do not promise anything the excerpts do "
    "not support, and if the excerpts do not cover the question, say so and offer to "
    "escalate. Address the customer directly and keep it under 120 words."
)


def format_conversation_history(
    history: list[dict[str, str]],
    *,
    max_turns: int = 10,
) -> str:
    """Render prior conversation turns into a compact multi-turn transcript."""
    if not history:
        return ""
    window = history[-max_turns:]
    lines: list[str] = []
    for turn in window:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        label = "Customer" if role in ("customer", "user") else "Agent"
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def real_resolution_user_prompt(
    customer_query: str,
    policy_ids: list[str],
    *,
    conversation_history: list[dict[str, str]] | None = None,
    policies_by_id: dict[str, RealPolicy] | None = None,
    kb_path: Path | None = None,
) -> str:
    """The user turn for a real multi-turn support example. Shared by training and serving."""
    sections = [
        f"POLICY EXCERPTS\n{render_real_policies(policy_ids, policies_by_id=policies_by_id, path=kb_path)}"
    ]
    hist_block = format_conversation_history(conversation_history or [])
    if hist_block:
        sections.append(f"CONVERSATION HISTORY\n{hist_block}")
    sections.append(f"CUSTOMER MESSAGE\n{customer_query.strip()}")
    sections.append("Write the reply to send to this customer.")
    return "\n\n".join(sections)


def real_resolution_messages(
    customer_query: str,
    policy_ids: list[str],
    *,
    conversation_history: list[dict[str, str]] | None = None,
    policies_by_id: dict[str, RealPolicy] | None = None,
    kb_path: Path | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": RESOLUTION_SYSTEM},
        {
            "role": "user",
            "content": real_resolution_user_prompt(
                customer_query,
                policy_ids,
                conversation_history=conversation_history,
                policies_by_id=policies_by_id,
                kb_path=kb_path,
            ),
        },
    ]


def resolution_user_prompt(subject: str, body: str, policy_ids: list[str]) -> str:
    """Legacy single-turn ticket prompt (used by existing agent/guardrail tests)."""
    return (
        f"POLICY EXCERPTS\n{render_policies(policy_ids)}\n\n"
        f"CUSTOMER TICKET\nSubject: {subject}\n{body.strip()}\n\n"
        "Write the reply to send to this customer."
    )


def resolution_messages(subject: str, body: str, policy_ids: list[str]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": RESOLUTION_SYSTEM},
        {"role": "user", "content": resolution_user_prompt(subject, body, policy_ids)},
    ]
