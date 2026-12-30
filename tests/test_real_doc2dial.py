import json
from pathlib import Path

from sentineldesk.data.doc2dial import load_doc2dial


def _write_doc2dial_fixture(d2d_dir: Path) -> None:
    d2d_dir.mkdir(parents=True, exist_ok=True)
    long_span_text = " ".join(f"benefit{i}" for i in range(450))
    docs = {
        "doc_data": {
            "ssa": {
                "doc_ssa_1": {
                    "doc_id": "doc_ssa_1",
                    "title": "Retirement Benefits",
                    "domain": "ssa",
                    "spans": {
                        "1": {
                            "id_sp": "1",
                            "id_sec": "sec_a",
                            "text_sp": "You can apply for retirement benefits online at age 62.",
                        },
                        "2": {"id_sp": "2", "id_sec": "sec_b", "text_sp": long_span_text},
                        "3": {
                            "id_sp": "3",
                            "id_sec": "sec_c",
                            "text_sp": "Spousal benefits may cover up to half of the primary earner's amount.",
                        },
                    },
                }
            }
        }
    }
    train_dials = {
        "dial_data": {
            "ssa": {
                "doc_ssa_1": [
                    {
                        "dial_id": f"dial_tr_{i}",
                        "doc_id": "doc_ssa_1",
                        "domain": "ssa",
                        "turns": [
                            {
                                "turn_id": 1,
                                "role": "user",
                                "da": "query_condition",
                                "references": [{"sp_id": "1", "label": "precondition"}],
                                "utterance": f"At what age can I start applying for retirement benefits? (case {i})",
                            },
                            {
                                "turn_id": 2,
                                "role": "agent",
                                "da": "respond_solution",
                                "references": [{"sp_id": "1", "label": "solution"}],
                                "utterance": "You can apply for retirement benefits online starting at age 62.",
                            },
                            {
                                "turn_id": 3,
                                "role": "user",
                                "da": "query_condition",
                                "references": [{"sp_id": "2", "label": "precondition"}],
                                "utterance": "What are the long policy details for special cases?",
                            },
                            {
                                "turn_id": 4,
                                "role": "agent",
                                "da": "respond_solution",
                                "references": [{"sp_id": "2", "label": "solution"}],
                                "utterance": "The detailed policy outlines all benefit eligibility rules and documentation requirements.",
                            },
                        ],
                    }
                    for i in range(10)
                ]
            }
        }
    }
    val_dials = {
        "dial_data": {
            "ssa": {
                "doc_ssa_1": [
                    {
                        "dial_id": "dial_ho_1",
                        "doc_id": "doc_ssa_1",
                        "domain": "ssa",
                        "turns": [
                            {
                                "turn_id": 1,
                                "role": "user",
                                "da": "query_condition",
                                "references": [{"sp_id": "3", "label": "precondition"}],
                                "utterance": "How much can spousal retirement benefits cover?",
                            },
                            {
                                "turn_id": 2,
                                "role": "agent",
                                "da": "respond_solution",
                                "references": [{"sp_id": "3", "label": "solution"}],
                                "utterance": "Spousal benefits may cover up to half of the primary earner's retirement amount.",
                            },
                        ],
                    }
                ]
            }
        }
    }
    (d2d_dir / "doc2dial_doc.json").write_text(json.dumps(docs), encoding="utf-8")
    (d2d_dir / "doc2dial_dial_train.json").write_text(json.dumps(train_dials), encoding="utf-8")
    (d2d_dir / "doc2dial_dial_validation.json").write_text(json.dumps(val_dials), encoding="utf-8")


def test_load_doc2dial_chunks_long_sections_remaps_spans_and_splits_by_dialogue(tmp_path: Path):
    d2d_dir = tmp_path / "doc2dial"
    _write_doc2dial_fixture(d2d_dir)
    policies, examples = load_doc2dial(d2d_dir, seed=1337, val_frac=0.1, max_distractors=4)

    policy_by_id = {p.id: p for p in policies}
    assert all(len(p.body.split()) <= 400 for p in policies)
    assert all(p.category == "ssa" for p in policies)

    # Every example's ground_truth_policy_ids must resolve to an actual chunked policy
    for ex in examples:
        assert ex.ground_truth_policy_ids
        assert all(pid in policy_by_id for pid in ex.ground_truth_policy_ids)
        assert ex.distractor_policy_ids  # sibling sections in doc_ssa_1 exist

    # Official validation -> heldout
    ho = [e for e in examples if e.dialogue_id == "doc2dial:dial_ho_1"]
    assert len(ho) == 1 and ho[0].split == "heldout"

    # Official train -> 90/10 dialogue-level split (10 dialogues -> 1 val dialogue, 9 train dialogues)
    tr_dials = {e.dialogue_id for e in examples if e.split == "train"}
    va_dials = {e.dialogue_id for e in examples if e.split == "val"}
    assert len(va_dials) == 1 and len(tr_dials) == 9
    assert tr_dials.isdisjoint(va_dials)


def test_load_doc2dial_merges_consecutive_turns_and_cleans_citations_and_punctuation(tmp_path: Path):
    d2d_dir = tmp_path / "doc2dial"
    d2d_dir.mkdir(parents=True, exist_ok=True)
    docs = {
        "doc_data": {
            "ssa": {
                "doc_1": {
                    "doc_id": "doc_1",
                    "title": "Medicare",
                    "domain": "ssa",
                    "spans": {
                        "1": {
                            "id_sp": "1",
                            "id_sec": "sec_1",
                            "text_sp": "You can enroll in Medicare during your initial enrollment period.",
                        }
                    },
                }
            }
        }
    }
    train_dials = {
        "dial_data": {
            "ssa": {
                "doc_1": [
                    {
                        "dial_id": "d_merge",
                        "doc_id": "doc_1",
                        "domain": "ssa",
                        "turns": [
                            {
                                "turn_id": 1,
                                "role": "user",
                                "da": "query_condition",
                                "references": [{"sp_id": "1", "label": "precondition"}],
                                "utterance": "Hi , I have a question .",
                            },
                            {
                                "turn_id": 2,
                                "role": "user",
                                "da": "query_condition",
                                "references": [{"sp_id": "1", "label": "precondition"}],
                                "utterance": "When can I enroll in Medicare ?",
                            },
                            {
                                "turn_id": 3,
                                "role": "agent",
                                "da": "respond_solution",
                                "references": [{"sp_id": "1", "label": "solution"}],
                                "utterance": "You can enroll during your initial enrollment period , [13] as listed online .",
                            },
                        ],
                    }
                ]
            }
        }
    }
    (d2d_dir / "doc2dial_doc.json").write_text(json.dumps(docs), encoding="utf-8")
    (d2d_dir / "doc2dial_dial_train.json").write_text(json.dumps(train_dials), encoding="utf-8")
    (d2d_dir / "doc2dial_dial_validation.json").write_text(
        json.dumps({"dial_data": {}}), encoding="utf-8"
    )

    _, examples = load_doc2dial(d2d_dir, seed=1337)
    assert len(examples) == 1
    ex = examples[0]
    assert ex.conversation_history == []
    assert ex.customer_query == "Hi, I have a question. When can I enroll in Medicare?"
    assert ex.gold_response == "You can enroll during your initial enrollment period, as listed online."
