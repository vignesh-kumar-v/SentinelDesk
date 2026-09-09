"""The human gate only means something if the reviewer cannot see the judge's answer."""

from __future__ import annotations

import json

import pytest

from sentineldesk.data.schema import Candidate, Ticket
from sentineldesk.prefs.judge import PairJudgement
from sentineldesk.prefs.spotcheck import (
    answer_key_path,
    make_human_worksheet,
    score_human_worksheet,
)

STRATS = ("grounded", "rushed")


def _fixture(n: int = 12):
    judgements, tickets, candidates = [], {}, {}
    for i in range(n):
        tid = f"T{i:04d}"
        winner = STRATS[i % 2] if i % 3 else "tie"
        judgements.append(
            PairJudgement(
                ticket_id=tid,
                winner=winner,
                consistent=winner != "tie",
                margin=1.0,
                verdicts=[],
                scores={s: {"correctness": 1.0} for s in STRATS},
            )
        )
        tickets[tid] = Ticket(
            id=tid, category="billing", urgency="low", subject=f"subject {i}",
            body="body", policy_ids=["BIL-01"], source="synthetic:plain:m",
        )
        for s in STRATS:
            candidates[(s, tid)] = Candidate(
                ticket_id=tid, strategy=s, text=f"{s} response {i}", n_chars=10
            )
    return judgements, tickets, candidates


def test_worksheet_carries_no_answer_fields(tmp_path):
    """The bug this guards: the key used to sit inline in the sheet being filled in."""
    ws = tmp_path / "sheet.json"
    make_human_worksheet(*_fixture(), ws, n=8)
    rows = json.loads(ws.read_text())

    assert rows, "worksheet is empty"
    for row in rows:
        assert "your_label" in row
        for field in row:
            assert "judge" not in field.lower()
            assert not field.startswith("_")
        # the strategy names must not be recoverable from the sheet at all
        assert "grounded" not in json.dumps(row).replace("grounded response", "")


def test_answer_key_is_written_beside_the_worksheet(tmp_path):
    ws = tmp_path / "sheet.json"
    make_human_worksheet(*_fixture(), ws, n=8)
    key = json.loads(answer_key_path(ws).read_text())
    assert len(key) == len(json.loads(ws.read_text()))
    entry = key[next(iter(key))]
    assert set(entry["key"]) == {"X", "Y"}
    assert set(entry["key"].values()) == set(STRATS)


def test_scoring_round_trips_a_reviewer_who_always_agrees(tmp_path):
    ws = tmp_path / "sheet.json"
    make_human_worksheet(*_fixture(), ws, n=9)
    rows = json.loads(ws.read_text())
    key = json.loads(answer_key_path(ws).read_text())

    for row in rows:
        entry = key[row["ticket_id"]]
        winner = entry["judge_winner"]
        if winner == "tie":
            row["your_label"] = "tie"
        else:
            row["your_label"] = "X" if entry["key"]["X"] == winner else "Y"
    ws.write_text(json.dumps(rows))

    res = score_human_worksheet(ws)
    assert res.raw_agreement == pytest.approx(1.0)


def test_scoring_refuses_without_the_answer_key(tmp_path):
    ws = tmp_path / "sheet.json"
    make_human_worksheet(*_fixture(), ws, n=6)
    rows = json.loads(ws.read_text())
    for row in rows:
        row["your_label"] = "X"
    ws.write_text(json.dumps(rows))
    answer_key_path(ws).unlink()

    with pytest.raises(ValueError, match="answer key"):
        score_human_worksheet(ws)


def test_scoring_refuses_an_unlabelled_worksheet(tmp_path):
    ws = tmp_path / "sheet.json"
    make_human_worksheet(*_fixture(), ws, n=6)
    with pytest.raises(ValueError, match="your_label"):
        score_human_worksheet(ws)
