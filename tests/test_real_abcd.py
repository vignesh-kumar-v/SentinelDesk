import gzip
import json
from pathlib import Path

from sentineldesk.data.abcd import download_abcd, load_abcd
from sentineldesk.data.filters import filter_and_deduplicate


def _write_abcd_fixture(abcd_dir: Path) -> None:
    """Mirror the real asappresearch/abcd JSON schemas."""
    abcd_dir.mkdir(parents=True, exist_ok=True)
    ontology = {
        "intents": {
            "flows": ["product_defect", "storewide_query"],
            "subflows": {
                "product_defect": ["refund_initiate", "return_size"],
                "storewide_query": ["pricing", "membership"],
            },
        }
    }
    kb = {
        "refund_initiate": ["pull-up-account", "verify-identity", "issue-refund"],
        "return_size": ["pull-up-account", "validate-purchase", "update-order"],
        "pricing": ["faq-lookup"],
        "membership": ["faq-lookup"],
    }
    guidelines = {
        "Product Defect": {
            "description": "refunds and returns",
            "subflows": {
                "Initiate Refund": {
                    "actions": [
                        {
                            "type": "interaction",
                            "button": "Pull up Account",
                            "text": "Verify customer email and order ID before issuing a refund within 30 days.",
                            "subtext": ["Always confirm original payment method."],
                        }
                    ]
                },
                "Return Due to Size": {
                    "actions": [
                        {
                            "type": "interaction",
                            "button": "Update Order",
                            "text": "Allow size exchanges within 30 days for unworn items.",
                            "subtext": [],
                        }
                    ]
                },
            },
        },
        "Storewide Query": {
            "description": "general storewide questions",
            "subflows": {
                "Pricing FAQ": {
                    "actions": [
                        {
                            "type": "faq/policy",
                            "button": "Select Answer",
                            "text": "Standard shipping is free on orders over $50.",
                            "subtext": [],
                        }
                    ]
                },
                "Membership FAQ": {
                    "actions": [
                        {
                            "type": "faq/policy",
                            "button": "Select Answer",
                            "text": "Bronze, Silver, and Gold tiers earn reward points.",
                            "subtext": [],
                        }
                    ]
                },
            },
        },
    }
    convos = {
        "train": [
            {
                "convo_id": 101,
                "scenario": {"flow": "product_defect", "subflow": "refund_initiate"},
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
            },
            {
                "convo_id": 102,
                "scenario": {"flow": "storewide_query", "subflow": "pricing_1"},
                "original": [
                    ["customer", "Do I qualify for free standard shipping on my order?"],
                    [
                        "agent",
                        "Yes, standard shipping is completely free on all orders over fifty dollars.",
                    ],
                ],
            },
            {
                "convo_id": 103,
                "scenario": {"flow": "product_defect", "subflow": "completely_unknown_subflow"},
                "original": [
                    ["customer", "I have a strange unmapped policy question about my order."],
                    [
                        "agent",
                        "Let me check on that unmapped policy question for your account right away.",
                    ],
                ],
            },
        ],
        "dev": [
            {
                "convo_id": 202,
                "scenario": {"flow": "product_defect", "subflow": "return_size"},
                "original": [
                    ["customer", "I received the wrong size jacket in my package."],
                    [
                        "agent",
                        "Sorry about that! Please share your order ID so I can exchange the size right away.",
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


def test_load_abcd_uses_real_guidelines_schema_maps_faq_subflows_and_audits_missing(tmp_path: Path):
    abcd_dir = tmp_path / "abcd"
    _write_abcd_fixture(abcd_dir)
    policies, examples = load_abcd(abcd_dir, seed=1337, max_distractors=4)

    policy_by_id = {p.id: p for p in policies}
    assert {"abcd:refund_initiate", "abcd:return_size", "abcd:pricing", "abcd:membership"} == set(
        policy_by_id.keys()
    )
    # Zero orphaned "general" policies
    assert all(p.domain != "general" for p in policies)
    # Real guideline text is attached to subflow policies (not just workflow action names)
    assert "Verify customer email and order ID" in policy_by_id["abcd:refund_initiate"].body
    assert "size exchanges within 30 days" in policy_by_id["abcd:return_size"].body
    assert "free on orders over $50" in policy_by_id["abcd:pricing"].body

    # Dialogue 101: 2 customer->agent pairs (consecutive customer turns merged, action skipped)
    d101 = [e for e in examples if e.dialogue_id == "abcd:101"]
    assert len(d101) == 2
    assert "arrived broken" in d101[0].customer_query and "refund please" in d101[0].customer_query
    assert d101[0].conversation_history == []
    assert len(d101[1].conversation_history) == 2
    assert d101[0].ground_truth_policy_ids == ["abcd:refund_initiate"]
    assert "abcd:return_size" in d101[0].distractor_policy_ids
    assert d101[0].split == "train"

    # Numbered FAQ subflow pricing_1 maps to abcd:pricing
    d102 = [e for e in examples if e.dialogue_id == "abcd:102"]
    assert len(d102) == 1
    assert d102[0].ground_truth_policy_ids == ["abcd:pricing"]
    assert "abcd:membership" in d102[0].distractor_policy_ids

    # Unmapped subflow is emitted with empty ground_truth_policy_ids so filter audits missing_grounding
    d103 = [e for e in examples if e.dialogue_id == "abcd:103"]
    assert len(d103) == 1
    assert d103[0].ground_truth_policy_ids == []
    _, drops = filter_and_deduplicate(examples, policy_by_id)
    assert drops["missing_grounding"] == 1

    # Official dev -> val
    d202 = [e for e in examples if e.dialogue_id == "abcd:202"]
    assert len(d202) == 1
    assert d202[0].split == "val"


def test_download_abcd_redownloads_zero_byte_cache(tmp_path: Path, monkeypatch):
    abcd_dir = tmp_path / "abcd"
    abcd_dir.mkdir(parents=True)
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
