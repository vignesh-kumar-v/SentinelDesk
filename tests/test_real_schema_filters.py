from sentineldesk.data.filters import (
    chunk_policy_text,
    filter_and_deduplicate,
    is_filler_response,
    stratified_dialogue_split,
    verify_no_leakage,
)
from sentineldesk.data.real_schema import RealPolicy, RealSupportExample


def _policy(pid: str = "abcd:refund", body: str = "Refunds are allowed within 30 days.") -> RealPolicy:
    return RealPolicy(
        id=pid,
        source="abcd",
        domain="order_issue",
        category="order_issue",
        title="Refund",
        body=body,
    )


def _example(**overrides) -> RealSupportExample:
    base = {
        "id": "abcd:d1:t1",
        "source": "abcd",
        "dialogue_id": "d1",
        "domain": "order_issue",
        "category": "order_issue",
        "conversation_history": [],
        "customer_query": "I want a refund for my broken headphones order",
        "gold_response": "I can process your refund right away since your order is within the 30-day return window.",
        "ground_truth_policy_ids": ["abcd:refund"],
        "distractor_policy_ids": [],
        "split": "train",
    }
    base.update(overrides)
    return RealSupportExample(**base)


def test_chunk_policy_text_respects_max_words():
    long_text = " ".join(f"word{i}" for i in range(950))
    chunks = chunk_policy_text(long_text, max_words=400)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 400 for c in chunks)
    assert " ".join(chunks).split() == long_text.split()


def test_is_filler_response_distinguishes_pure_filler_from_substantive():
    assert (
        is_filler_response("You're welcome! Is there anything else I can help you with today?")
        is True
    )
    assert is_filler_response("Thank you for contacting support, have a wonderful day!") is True
    assert (
        is_filler_response(
            "Thank you for contacting us. Refunds are processed within 5 business days to your original card. Is there anything else I can help with?"
        )
        is False
    )


def test_is_filler_response_keeps_comma_openings_verification_and_mid_sentence_phrases():
    assert (
        is_filler_response(
            "Thank you for contacting us, your refund will be processed in 5 business days."
        )
        is False
    )
    assert (
        is_filler_response(
            "Hi there, please share your order ID and email address so I can look up your account."
        )
        is False
    )
    assert (
        is_filler_response(
            "No problem, can you confirm your shipping address so I can send a replacement?"
        )
        is False
    )
    assert (
        is_filler_response(
            "You need to take care when entering your name and Social Security number exactly as they appear on your Social Security Card."
        )
        is False
    )


def test_is_filler_response_drops_live_chat_stalls_but_keeps_substantive_replies():
    assert is_filler_response("sure!  let me check that. one moment please") is True
    assert is_filler_response("Please hold on a moment while I look into that for you.") is True
    assert is_filler_response("One second please, let me pull that up right now.") is True
    assert (
        is_filler_response(
            "Let me check — refunds are processed within 5 business days back to your original payment method."
        )
        is False
    )


def test_filter_and_deduplicate_drop_reasons_and_cross_split_dedup():
    policies = {"abcd:refund": _policy()}
    examples = [
        _example(id="e_missing", ground_truth_policy_ids=["abcd:nonexistent"]),
        _example(id="e_short_q", customer_query="help me"),
        _example(id="e_short_a", gold_response="Sure thing, done."),
        _example(
            id="e_filler",
            gold_response="You are very welcome! Is there anything else I can help with today?",
        ),
        _example(id="e_long_ctx", customer_query=" ".join(["word"] * 805)),
        _example(id="e_long_resp", gold_response=" ".join(["word"] * 405)),
        _example(id="e_keep_heldout", dialogue_id="d_ho", split="heldout"),
        _example(id="e_dup_cross_split", dialogue_id="d_tr", split="train"),
        _example(
            id="e_keep_train",
            dialogue_id="d_tr2",
            customer_query="Can I return my damaged laptop charger today?",
            split="train",
        ),
    ]
    kept, drops = filter_and_deduplicate(examples, policies)
    kept_ids = {e.id for e in kept}
    assert kept_ids == {"e_keep_heldout", "e_keep_train"}
    assert drops["missing_grounding"] == 1
    assert drops["short_query"] == 1
    assert drops["short_response"] == 1
    assert drops["filler_response"] == 1
    assert drops["excessive_input_length"] == 1
    assert drops["excessive_response_length"] == 1
    assert drops["cross_split_duplicate"] == 1


def test_stratified_dialogue_split_and_leakage_check():
    d_doms = {f"d{i}": ("ssa" if i < 20 else "dmv") for i in range(40)}
    split_map = stratified_dialogue_split(d_doms, val_frac=0.1, seed=1337)
    assert split_map == stratified_dialogue_split(d_doms, val_frac=0.1, seed=1337)
    val_ssa = sum(1 for d, s in split_map.items() if s == "val" and d_doms[d] == "ssa")
    val_dmv = sum(1 for d, s in split_map.items() if s == "val" and d_doms[d] == "dmv")
    assert val_ssa == 2 and val_dmv == 2

    clean = [
        _example(id="a", dialogue_id="d1", split="train"),
        _example(
            id="b",
            dialogue_id="d2",
            split="heldout",
            customer_query="Different question about shipping times",
        ),
    ]
    assert verify_no_leakage(clean)["ok"] is True

    leaky = [
        _example(id="a", dialogue_id="d1", split="train"),
        _example(
            id="b",
            dialogue_id="d1",
            split="heldout",
            customer_query="Different question about shipping times",
        ),
    ]
    assert verify_no_leakage(leaky)["ok"] is False
    assert verify_no_leakage(leaky)["shared_dialogue_ids"] == 1
