import gzip
import json
from pathlib import Path

from typer.testing import CliRunner

from sentineldesk.cli import app
from sentineldesk.data.ingest_real import ingest_real_data
from sentineldesk.data.real_schema import RealPolicy, RealSupportExample
from sentineldesk.data.schema import read_jsonl


def _write_abcd_fixture(abcd_dir: Path) -> None:
    abcd_dir.mkdir(parents=True, exist_ok=True)
    ontology = {"flows": {"order_issue": ["refund_request", "wrong_item"]}}
    kb = {
        "refund_request": ["pull-up-account", "verify-identity", "issue-refund"],
        "wrong_item": ["pull-up-account", "verify-identity", "ship-replacement"],
    }
    guidelines = {
        "refund_request": [
            "Verify customer email and order ID before issuing a refund within 30 days."
        ],
        "wrong_item": ["Verify order ID and ship a replacement item at no extra charge."],
    }
    convos = {
        "train": [
            {
                "convo_id": 101,
                "scenario": {"flow": "order_issue", "subflow": "refund_request"},
                "original": [
                    ["customer", "Hi, my order arrived broken. Can I get a refund please?"],
                    [
                        "agent",
                        "I can help with that refund. Could you share your email address and order ID first?",
                    ],
                ],
            }
        ],
        "dev": [
            {
                "convo_id": 202,
                "scenario": {"flow": "order_issue", "subflow": "wrong_item"},
                "original": [
                    ["customer", "I received the wrong color jacket in my package."],
                    [
                        "agent",
                        "Sorry about that! Please share your order ID so I can ship the correct replacement right away.",
                    ],
                ],
            }
        ],
        "test": [],
    }
    with gzip.open(abcd_dir / "abcd_v1.1.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(convos, fh)
    (abcd_dir / "guidelines.json").write_text(json.dumps(guidelines), encoding="utf-8")
    (abcd_dir / "kb.json").write_text(json.dumps(kb), encoding="utf-8")
    (abcd_dir / "ontology.json").write_text(json.dumps(ontology), encoding="utf-8")


def _write_doc2dial_fixture(d2d_dir: Path) -> None:
    d2d_dir.mkdir(parents=True, exist_ok=True)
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
                        "2": {
                            "id_sp": "2",
                            "id_sec": "sec_b",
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
                        ],
                    }
                    for i in range(4)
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
                                "references": [{"sp_id": "2", "label": "precondition"}],
                                "utterance": "How much can spousal retirement benefits cover?",
                            },
                            {
                                "turn_id": 2,
                                "role": "agent",
                                "da": "respond_solution",
                                "references": [{"sp_id": "2", "label": "solution"}],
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


def test_ingest_real_data_end_to_end_offline(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "real"
    report_path = tmp_path / "reports" / "real_dataset_report.json"

    _write_abcd_fixture(raw_dir / "abcd")
    _write_doc2dial_fixture(raw_dir / "doc2dial")

    report = ingest_real_data(
        ["abcd", "doc2dial"],
        raw_dir=raw_dir,
        out_dir=out_dir,
        report_path=report_path,
        seed=1337,
        skip_download=True,
    )

    assert report.total_kept > 0
    assert report.leakage_check["ok"] is True
    assert set(report.by_source.keys()) == {"abcd", "doc2dial"}
    assert "abcd:order_issue" in report.by_domain_and_split
    assert "doc2dial:ssa" in report.by_domain_and_split
    assert (out_dir / "policies.jsonl").exists()
    assert (out_dir / "tickets.jsonl").exists()
    assert report_path.exists()

    policies = read_jsonl(out_dir / "policies.jsonl", RealPolicy)
    tickets = read_jsonl(out_dir / "tickets.jsonl", RealSupportExample)
    policy_ids = {p.id for p in policies}
    assert len(tickets) == report.total_kept
    assert all(pid in policy_ids for t in tickets for pid in t.ground_truth_policy_ids)

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["leakage_check"]["ok"] is True


def test_cli_ingest_real_data_smoke(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "real"
    report_path = tmp_path / "report.json"
    _write_abcd_fixture(raw_dir / "abcd")

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "ingest-real-data",
            "--sources",
            "abcd",
            "--raw-dir",
            str(raw_dir),
            "--out-dir",
            str(out_dir),
            "--report-path",
            str(report_path),
            "--skip-download",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "tickets.jsonl").exists()
    assert report_path.exists()


def test_resolve_gdrive_data_dir_detects_colab_and_mac_mounts(tmp_path: Path, monkeypatch):
    from sentineldesk.data.ingest_real import resolve_gdrive_data_dir

    monkeypatch.delenv("SD_GDRIVE_DATA_DIR", raising=False)
    missing = tmp_path / "missing"
    assert resolve_gdrive_data_dir(colab_root=missing, mac_cloud_root=missing) is None

    colab = tmp_path / "colab_drive"
    colab.mkdir()
    assert resolve_gdrive_data_dir(colab_root=colab, mac_cloud_root=missing) == (
        colab / "SentinelDesk" / "data" / "real"
    )

    mac_cloud = tmp_path / "cloud"
    my_drive = mac_cloud / "GoogleDrive-me@example.com" / "My Drive"
    my_drive.mkdir(parents=True)
    assert resolve_gdrive_data_dir(colab_root=missing, mac_cloud_root=mac_cloud) == (
        my_drive / "SentinelDesk" / "data" / "real"
    )

    monkeypatch.setenv("SD_GDRIVE_DATA_DIR", str(tmp_path / "custom_drive"))
    assert resolve_gdrive_data_dir(colab_root=missing, mac_cloud_root=missing) == (
        tmp_path / "custom_drive"
    )
