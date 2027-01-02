from sentineldesk.eval.real_arena import summarize_judgements


def _row(tid: str, src: str, dom: str, winner: str, sft_c: float, base_c: float, consistent: bool = True):
    return {
        "id": tid,
        "source": src,
        "domain": dom,
        "winner": winner,
        "consistent": consistent,
        "scores": {
            "sft": {"correctness": sft_c, "completeness": 2.0, "conciseness": 2.0, "tone": 2.0, "total": sft_c + 6.0},
            "base": {"correctness": base_c, "completeness": 1.0, "conciseness": 1.0, "tone": 1.0, "total": base_c + 3.0},
        },
        "reasons": ["r1", "r2"],
        "lengths": {"sft": 80, "base": 250},
    }


def test_summarize_judgements_computes_win_rates_wilcoxon_and_failures():
    rows = [
        _row("t1", "abcd", "order_issue", "sft", 3.0, 1.0),
        _row("t2", "abcd", "order_issue", "sft", 3.0, 2.0),
        _row("t3", "abcd", "order_issue", "base", 0.0, 3.0),
        _row("t4", "doc2dial", "dmv", "sft", 3.0, 1.0),
        _row("t5", "doc2dial", "dmv", "tie", 2.0, 2.0, consistent=False),
        _row("t6", "doc2dial", "ssa", "sft", 3.0, 0.0),
    ]
    rep = summarize_judgements(rows, cand_name="sft", base_name="base", judge_model="test-judge")
    assert rep["overall"]["wins"] == 4
    assert rep["overall"]["losses"] == 1
    assert rep["overall"]["ties"] == 1
    assert rep["order_inconsistent_count"] == 1
    assert rep["failure_diagnostics"]["sft_correctness_0_count"] == 1
    assert rep["failure_diagnostics"]["sft_loss_ids"] == ["t3"]
    assert "correctness" in rep["paired_dimension_tests"]
    assert "abcd" in rep["by_source"] and "doc2dial" in rep["by_source"]
