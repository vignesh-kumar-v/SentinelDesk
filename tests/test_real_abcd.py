import gzip
import json
from pathlib import Path

from sentineldesk.data.abcd import download_abcd, load_abcd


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
                    ["customer", "Hi, my order arrived broken."],
                    ["customer", "Can I get a refund please?"],
                    ["action", "pull-up-account"],
                    [
                        "agent",
                        "I can help with that refund. Could you share your email address and order ID first?",
                    ],
                    ["customer", "Sure, it is alex@example.com and order 5541."],
                    [
                        "agent",
                        "Thanks! I verified your order 5541 and issued a full refund to your original card.",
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


def test_load_abcd_merges_consecutive_turns_skips_actions_and_links_distractors(tmp_path: Path):
    abcd_dir = tmp_path / "abcd"
    _write_abcd_fixture(abcd_dir)
    policies, examples = load_abcd(abcd_dir, seed=1337, max_distractors=4)

    policy_ids = {p.id for p in policies}
    assert {"abcd:refund_request", "abcd:wrong_item"} <= policy_ids
    assert all(p.category == "order_issue" for p in policies)

    # Dialogue 101 has 2 customer->agent pairs (consecutive customer turns merged, action skipped)
    d101 = [e for e in examples if e.dialogue_id == "abcd:101"]
    assert len(d101) == 2
    assert "arrived broken" in d101[0].customer_query and "refund please" in d101[0].customer_query
    assert d101[0].conversation_history == []
    assert len(d101[1].conversation_history) == 2
    assert d101[0].ground_truth_policy_ids == ["abcd:refund_request"]
    assert "abcd:wrong_item" in d101[0].distractor_policy_ids
    assert d101[0].split == "train"

    # Official dev -> val
    d202 = [e for e in examples if e.dialogue_id == "abcd:202"]
    assert len(d202) == 1
    assert d202[0].split == "val"


def test_download_abcd_redownloads_zero_byte_cache(tmp_path: Path, monkeypatch):
    abcd_dir = tmp_path / "abcd"
    abcd_dir.mkdir(parents=True)
    # Create a 0-byte corrupted cached file
    (abcd_dir / "kb.json").write_bytes(b"")

    downloaded = []

    class FakeResp:
        def __init__(self, content: bytes):
            self.content = content

        def raise_for_status(self):
            pass

    def fake_get(url, **kwargs):
        downloaded.append(url.rsplit("/", 1)[-1])
        return FakeResp(b"{}")

    monkeypatch.setattr("sentineldesk.data.abcd.httpx.get", fake_get)
    download_abcd(tmp_path, force=False)
    assert "kb.json" in downloaded
    assert (abcd_dir / "kb.json").stat().st_size > 0
