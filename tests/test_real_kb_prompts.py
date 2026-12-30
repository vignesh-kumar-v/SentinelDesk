from pathlib import Path

from sentineldesk.data.kb import (
    get_real_policy,
    load_real_policies,
    real_policies_for_category,
    render_real_policies,
    retrieve_for_real_example,
)
from sentineldesk.data.real_schema import RealPolicy, RealSupportExample
from sentineldesk.data.schema import write_jsonl
from sentineldesk.prompts import (
    RESOLUTION_SYSTEM,
    format_conversation_history,
    real_resolution_messages,
    real_resolution_user_prompt,
)


def _write_policies_fixture(path: Path) -> list[RealPolicy]:
    policies = [
        RealPolicy(
            id="abcd:refund_initiate",
            source="abcd",
            domain="product_defect",
            category="product_defect",
            title="Refund Initiate",
            body="Verify customer email and order ID before issuing a refund within 30 days.",
        ),
        RealPolicy(
            id="abcd:return_size",
            source="abcd",
            domain="product_defect",
            category="product_defect",
            title="Return Size",
            body="Size exchanges are free within 30 days for unworn items.",
        ),
        RealPolicy(
            id="doc2dial:dmv_1#sec_0",
            source="doc2dial",
            domain="dmv",
            category="dmv",
            title="Address Change",
            body="Report any address change to DMV within 10 days of moving.",
        ),
    ]
    write_jsonl(path, policies)
    return policies


def test_real_kb_load_get_category_and_render(tmp_path: Path):
    kb_path = tmp_path / "policies.jsonl"
    _write_policies_fixture(kb_path)

    loaded = load_real_policies(kb_path)
    assert len(loaded) == 3
    assert get_real_policy("abcd:refund_initiate", path=kb_path).title == "Refund Initiate"

    pd_policies = real_policies_for_category("product_defect", source="abcd", path=kb_path)
    assert {p.id for p in pd_policies} == {"abcd:refund_initiate", "abcd:return_size"}

    rendered = render_real_policies(["abcd:refund_initiate", "doc2dial:dmv_1#sec_0"], path=kb_path)
    assert "[abcd:refund_initiate] Refund Initiate" in rendered
    assert "within 30 days" in rendered
    assert "[doc2dial:dmv_1#sec_0] Address Change" in rendered


def test_retrieve_for_real_example_combines_gt_and_distractors_deterministically():
    ex = RealSupportExample(
        id="abcd:1:t1",
        source="abcd",
        dialogue_id="abcd:1",
        domain="product_defect",
        category="product_defect",
        conversation_history=[],
        customer_query="Can I get a refund for my damaged order?",
        gold_response="Please share your email and order ID so I can verify your purchase.",
        ground_truth_policy_ids=["abcd:refund_initiate"],
        distractor_policy_ids=["abcd:return_size", "abcd:refund_initiate"],
        split="train",
    )
    unshuffled = retrieve_for_real_example(ex, include_distractors=True)
    assert unshuffled == ["abcd:refund_initiate", "abcd:return_size"]

    gt_only = retrieve_for_real_example(ex, include_distractors=False)
    assert gt_only == ["abcd:refund_initiate"]

    s1 = retrieve_for_real_example(ex, include_distractors=True, shuffle_seed=1337)
    s2 = retrieve_for_real_example(ex, include_distractors=True, shuffle_seed=1337)
    assert s1 == s2 and set(s1) == {"abcd:refund_initiate", "abcd:return_size"}


def test_prompts_company_agnostic_and_renders_multiturn_history(tmp_path: Path):
    assert "nimbus" not in RESOLUTION_SYSTEM.lower()

    kb_path = tmp_path / "policies.jsonl"
    _write_policies_fixture(kb_path)

    history = [
        {"role": "customer", "content": "Hello, I moved last week."},
        {"role": "agent", "content": "You must report address changes within 10 days."},
    ]
    formatted_hist = format_conversation_history(history)
    assert "Customer: Hello, I moved last week." in formatted_hist
    assert "Agent: You must report address changes within 10 days." in formatted_hist

    user_prompt = real_resolution_user_prompt(
        "Can I submit my address change online?",
        ["doc2dial:dmv_1#sec_0"],
        conversation_history=history,
        kb_path=kb_path,
    )
    assert "POLICY EXCERPTS" in user_prompt
    assert "CONVERSATION HISTORY" in user_prompt
    assert "CUSTOMER MESSAGE" in user_prompt
    assert "Report any address change to DMV within 10 days" in user_prompt
    assert "Can I submit my address change online?" in user_prompt

    msgs = real_resolution_messages(
        "Can I submit my address change online?",
        ["doc2dial:dmv_1#sec_0"],
        conversation_history=history,
        kb_path=kb_path,
    )
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": RESOLUTION_SYSTEM}
    assert msgs[1]["role"] == "user" and msgs[1]["content"] == user_prompt
