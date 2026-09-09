"""The held-out split is what the Phase 5 win-rate is measured on, so the properties
that keep it honest are tested rather than assumed."""

from __future__ import annotations

from sentineldesk.data.generate import split_tickets
from sentineldesk.data.schema import Ticket


def _tickets(n: int, start: int = 0) -> list[Ticket]:
    cats = ("billing", "technical", "shipping")
    twists = ("plain", "vague", "wrong_assumption")
    return [
        Ticket(
            id=f"T{start + i:04d}",
            category=cats[i % len(cats)],
            urgency="low",
            subject="s",
            body=f"body {start + i}",
            policy_ids=["BIL-01"],
            source=f"synthetic:{twists[(i // len(cats)) % len(twists)]}:m",
        )
        for i in range(n)
    ]


def test_split_is_stratified_and_hits_the_target_fraction():
    out = split_tickets(_tickets(300), 0.25, seed=1337)
    held = [t for t in out if t.split == "heldout"]
    assert 0.2 < len(held) / len(out) < 0.3
    # every (category, twist) stratum is represented in the held-out half
    strata = {(t.category, t.source.split(":")[1]) for t in held}
    assert len(strata) == 9


def test_extending_never_moves_a_training_ticket_into_the_heldout_set():
    """The leak this guards: tickets that trained a checkpoint must not end up in the
    set that checkpoint is scored on."""
    first = split_tickets(_tickets(300), 0.25, seed=1337)
    before = {t.id: t.split for t in first}
    frozen = set(before)

    grown = split_tickets(first + _tickets(300, start=300), 0.25, seed=1337, frozen=frozen)

    for t in grown:
        if t.id in frozen:
            assert t.split == before[t.id], f"{t.id} moved from {before[t.id]} to {t.split}"


def test_extending_still_converges_on_the_target_fraction():
    first = split_tickets(_tickets(200), 0.25, seed=1337)
    frozen = {t.id for t in first}
    grown = split_tickets(first + _tickets(600, start=200), 0.25, seed=1337, frozen=frozen)
    held = sum(1 for t in grown if t.split == "heldout")
    assert 0.22 < held / len(grown) < 0.28


def test_raising_the_fraction_on_an_extend_assigns_new_tickets_to_heldout():
    """Growing the held-out set for statistical power must come from new tickets."""
    first = split_tickets(_tickets(200), 0.25, seed=1337)
    frozen = {t.id for t in first}
    held_before = sum(1 for t in first if t.split == "heldout")

    grown = split_tickets(first + _tickets(600, start=200), 0.5, seed=1337, frozen=frozen)
    held_after = sum(1 for t in grown if t.split == "heldout")

    assert held_after > held_before
    new_held = sum(1 for t in grown if t.id not in frozen and t.split == "heldout")
    assert new_held == held_after - held_before
