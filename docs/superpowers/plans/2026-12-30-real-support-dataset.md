# Real Policy-Grounded Support Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible, 100% real, policy-grounded customer-support dataset pipeline combining ABCD and Doc2Dial into validated JSONL files (`data/real/policies.jsonl`, `data/real/tickets.jsonl`) and an auditable quality report (`reports/real_dataset_report.json`).

**Architecture:** Modular ingestion under `src/sentineldesk/data/` with a shared Pydantic schema (`real_schema.py`), reusable quality filtering/chunking/deduplication/leakage checks (`filters.py`), source-specific idempotent downloaders and normalizers (`abcd.py`, `doc2dial.py`), a central orchestrator + report builder (`ingest_real.py`), and a single Typer CLI entry point (`sentineldesk ingest-real-data`). Existing synthetic data (`data/processed/tickets.jsonl`, `configs/policies.yaml`, `gen-tickets`) remains untouched.

**Tech Stack:** Python 3.11, Pydantic v2, `httpx`, `huggingface-hub`, `typer`, `rich`, `pytest`, `ruff` (zero new third-party dependencies required).

**Spec:** [docs/superpowers/specs/2026-12-30-real-support-dataset-design.md](../specs/2026-12-30-real-support-dataset-design.md)

## Global Constraints

- Python `>=3.11,<3.12`; use only dependencies already in `pyproject.toml` (`httpx`, `huggingface-hub`, `pydantic`, `typer`, `rich`, stdlib `gzip`/`zipfile`/`json`/`re`/`hashlib`).
- All unit tests under `tests/` must run completely offline using synthetic in-memory/tmp_path fixtures (zero network calls).
- Existing synthetic pipeline (`configs/policies.yaml`, `data/processed/tickets.jsonl`, `gen-tickets`, existing tests) must remain 100% unbroken.
- Zero split leakage: `dialogue_id` is the atomic split unit; zero `dialogue_id`s may appear in more than one split, and zero `(normalized_customer_query, ground_truth_policy_ids)` pairs may overlap between `train` and `val`/`heldout`.
- Deterministic outputs given `seed` (default `1337` from `get_settings().seed`).
- Exact length bounds from spec: `customer_query >= 4` words, `gold_response >= 8` words, dialogue input (`conversation_history + customer_query`) `<= 800` words, `gold_response <= 400` words, each `RealPolicy.body <= 400` words, up to `4` `distractor_policy_ids` per example.

## Review Focus

1. **Consecutive same-speaker messages & action-only turns in ABCD** — merging adjacent customer or agent utterances and dropping non-utterance `action` turns without losing turn ordering or corrupting `conversation_history`.
2. **Long Doc2Dial sections exceeding 400 words** — chunking policy bodies into `<= 400`-word chunks while remapping each turn's `ground_truth_policy_ids` to the specific chunk(s) containing its referenced `sp_id` spans so grounding never points to a missing or wrong chunk.
3. **Cross-split duplicate leakage** — a customer asking the exact same question under the same policy in both `train` and `heldout` (different `dialogue_id`s) must be stripped from `train` while keeping `heldout` intact.
4. **Partial or corrupted cached downloads** — an empty/0-byte file in `data/raw/` must be detected as invalid and re-downloaded (or fail clearly), not silently treated as a valid cache hit.
5. **Greeting/closing false positives** — substantive agent replies that merely *start* with `"Thank you for contacting us, ..."` or *end* with `"Is there anything else I can help with?"` must be **kept**, while pure filler replies containing *only* greeting/closing text must be **dropped**.

---

## File Structure

- Modify: `src/sentineldesk/config.py` — add `Paths.real = ROOT / "data" / "real"` and include it in `Paths.ensure()`.
- Create: `src/sentineldesk/data/real_schema.py` — `RealPolicy`, `RealSupportExample`, `RealDatasetReport`, and `RealSource` literal.
- Create: `src/sentineldesk/data/filters.py` — text normalization, `chunk_policy_text`, filler detector, `filter_and_deduplicate`, `stratified_dialogue_split`, and `verify_no_leakage`.
- Create: `src/sentineldesk/data/abcd.py` — `download_abcd` (idempotent `httpx` fetcher to `data/raw/abcd/`) and `load_abcd` parser/normalizer.
- Create: `src/sentineldesk/data/doc2dial.py` — `download_doc2dial` (idempotent `httpx`/`huggingface_hub` fetcher to `data/raw/doc2dial/`) and `load_doc2dial` parser/normalizer.
- Create: `src/sentineldesk/data/ingest_real.py` — `ingest_real_data` orchestrator, `build_report`, and JSONL/JSON persistence.
- Modify: `src/sentineldesk/cli.py` — add `sentineldesk ingest-real-data` Typer command.
- Create: `tests/test_real_schema_filters.py`, `tests/test_real_abcd.py`, `tests/test_real_doc2dial.py`, `tests/test_real_ingest.py`.

---

### Task 1: Schema, Paths, and Core Quality/Leakage Filters

**Files:**
- Modify: `src/sentineldesk/config.py:16-30`
- Create: `src/sentineldesk/data/real_schema.py`
- Create: `src/sentineldesk/data/filters.py`
- Test: `tests/test_real_schema_filters.py`

**Interfaces:**
- Consumes: `src/sentineldesk/data/schema.py` (`write_jsonl`, `read_jsonl`, `dump_json`), `src/sentineldesk/config.py` (`Paths`)
- Produces:
  - `RealSource = Literal["abcd", "doc2dial"]`
  - `RealSplit = Literal["train", "val", "heldout"]`
  - `RealPolicy(id, source, domain, category, title, body, metadata)`
  - `RealSupportExample(id, source, dialogue_id, domain, category, conversation_history, customer_query, gold_response, ground_truth_policy_ids, distractor_policy_ids, split, metadata)`
  - `RealDatasetReport(BaseModel)`
  - `chunk_policy_text(text: str, max_words: int = 400) -> list[str]`
  - `is_filler_response(text: str) -> bool`
  - `filter_and_deduplicate(examples: list[RealSupportExample], policies_by_id: dict[str, RealPolicy]) -> tuple[list[RealSupportExample], dict[str, int]]`
  - `stratified_dialogue_split(dialogue_domains: dict[str, str], val_frac: float, seed: int) -> dict[str, Literal["train", "val"]]`
  - `verify_no_leakage(examples: list[RealSupportExample]) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_real_schema_filters.py`**

```python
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
        id=pid, source="abcd", domain="order_issue", category="order_issue", title="Refund", body=body
    )


def _example(**overrides) -> RealSupportExample:
    base = dict(
        id="abcd:d1:t1",
        source="abcd",
        dialogue_id="d1",
        domain="order_issue",
        category="order_issue",
        conversation_history=[],
        customer_query="I want a refund for my broken headphones order",
        gold_response="I can process your refund right away since your order is within the 30-day return window.",
        ground_truth_policy_ids=["abcd:refund"],
        distractor_policy_ids=[],
        split="train",
    )
    base.update(overrides)
    return RealSupportExample(**base)


def test_chunk_policy_text_respects_max_words():
    long_text = " ".join(f"word{i}" for i in range(950))
    chunks = chunk_policy_text(long_text, max_words=400)
    assert len(chunks) == 3
    assert all(len(c.split()) <= 400 for c in chunks)
    assert " ".join(chunks).split() == long_text.split()


def test_is_filler_response_distinguishes_pure_filler_from_substantive():
    assert is_filler_response("You're welcome! Is there anything else I can help you with today?") is True
    assert is_filler_response("Thank you for contacting support, have a wonderful day!") is True
    assert (
        is_filler_response(
            "Thank you for contacting us. Refunds are processed within 5 business days to your original card. Is there anything else I can help with?"
        )
        is False
    )


def test_filter_and_deduplicate_drop_reasons_and_cross_split_dedup():
    policies = {"abcd:refund": _policy()}
    examples = [
        _example(id="e_missing", ground_truth_policy_ids=["abcd:nonexistent"]),
        _example(id="e_short_q", customer_query="help me"),
        _example(id="e_short_a", gold_response="Sure thing, done."),
        _example(id="e_filler", gold_response="You are very welcome! Is there anything else I can help with today?"),
        _example(id="e_long_ctx", customer_query=" ".join(["word"] * 805)),
        _example(id="e_long_resp", gold_response=" ".join(["word"] * 405)),
        _example(id="e_keep_heldout", dialogue_id="d_ho", split="heldout"),
        _example(id="e_dup_cross_split", dialogue_id="d_tr", split="train"),
        _example(id="e_keep_train", dialogue_id="d_tr2", customer_query="Can I return my damaged laptop charger today?", split="train"),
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
        _example(id="b", dialogue_id="d2", split="heldout", customer_query="Different question about shipping times"),
    ]
    assert verify_no_leakage(clean)["ok"] is True

    leaky = [
        _example(id="a", dialogue_id="d1", split="train"),
        _example(id="b", dialogue_id="d1", split="heldout", customer_query="Different question about shipping times"),
    ]
    assert verify_no_leakage(leaky)["ok"] is False
    assert verify_no_leakage(leaky)["shared_dialogue_ids"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_real_schema_filters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sentineldesk.data.filters'`

- [ ] **Step 3: Implement `Paths.real`, `real_schema.py`, and `filters.py`**

- In `src/sentineldesk/config.py`: add `real = ROOT / "data" / "real"` to `Paths` and add `cls.real` to `Paths.ensure()`.
- In `src/sentineldesk/data/real_schema.py`: define `RealSource`, `RealSplit`, `RealPolicy`, `RealSupportExample`, and `RealDatasetReport` matching Section 5 & Section 7 of the spec.
- In `src/sentineldesk/data/filters.py`:
  - `chunk_policy_text(text: str, max_words: int = 400) -> list[str]` splits on whitespace/sentence boundaries keeping each chunk `<= max_words` without dropping words.
  - `is_filler_response(text: str) -> bool` strips common greeting/closing/acknowledgment boilerplate clauses; returns `True` only when fewer than 4 substantive words remain after stripping boilerplate (so substantive responses wrapped in polite greetings/closings return `False`).
  - `filter_and_deduplicate` applies filters in order: `missing_grounding`, `short_query` (`< 4` words), `short_response` (`< 8` words), `filler_response`, `excessive_input_length` (`conversation_history + customer_query > 800` words), `excessive_response_length` (`> 400` words), `within_split_duplicate`, and `cross_split_duplicate` (removing `train` examples whose `(normalized_query, tuple(sorted(ground_truth_policy_ids)))` appears in `val` or `heldout`).
  - `stratified_dialogue_split` assigns `dialogue_id`s deterministically per domain using `random.Random(seed)` so each domain gets `round(len(ids) * val_frac)` (at least 1 if `len(ids) >= 2` and `val_frac > 0`) in `"val"`.
  - `verify_no_leakage` checks both shared `dialogue_id`s across splits and shared `(normalized_query, ground_truth_policy_ids)` between `train` and `val`/`heldout`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_real_schema_filters.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sentineldesk/config.py src/sentineldesk/data/real_schema.py src/sentineldesk/data/filters.py tests/test_real_schema_filters.py
git commit -m "feat(data): add real dataset schema, quality filters, and leakage checks"
```

---

### Task 2: ABCD Downloader and Normalizer

**Files:**
- Create: `src/sentineldesk/data/abcd.py`
- Test: `tests/test_real_abcd.py`

**Interfaces:**
- Consumes: `RealPolicy`, `RealSupportExample` from `real_schema.py`; `chunk_policy_text` from `filters.py`
- Produces:
  - `download_abcd(raw_dir: Path, *, force: bool = False) -> Path` (downloads `abcd_v1.1.json.gz`, `guidelines.json`, `kb.json`, `ontology.json` from `https://raw.githubusercontent.com/asappresearch/abcd/master/data/` into `raw_dir / "abcd"`, re-downloading if missing, `force=True`, or 0 bytes)
  - `load_abcd(abcd_dir: Path, *, seed: int = 1337, max_distractors: int = 4) -> tuple[list[RealPolicy], list[RealSupportExample]]`

- [ ] **Step 1: Write failing tests in `tests/test_real_abcd.py`**

```python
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
        "refund_request": ["Verify customer email and order ID before issuing a refund within 30 days."],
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
                    ["agent", "I can help with that refund. Could you share your email address and order ID first?"],
                    ["customer", "Sure, it is alex@example.com and order 5541."],
                    ["agent", "Thanks! I verified your order 5541 and issued a full refund to your original card."],
                ],
            }
        ],
        "dev": [
            {
                "convo_id": 202,
                "scenario": {"flow": "order_issue", "subflow": "wrong_item"},
                "original": [
                    ["customer", "I received the wrong color jacket in my package."],
                    ["agent", "Sorry about that! Please share your order ID so I can ship the correct replacement right away."],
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_real_abcd.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sentineldesk.data.abcd'`

- [ ] **Step 3: Implement `src/sentineldesk/data/abcd.py`**

- `download_abcd(raw_dir: Path, *, force: bool = False) -> Path`: fetches the 4 files (`abcd_v1.1.json.gz`, `guidelines.json`, `kb.json`, `ontology.json`) with `httpx.get(..., follow_redirects=True, timeout=60.0)` into `raw_dir / "abcd"`. Treats missing or 0-byte files as needing download; writes atomically via `.tmp` rename.
- `load_abcd`:
  - Supports both the real `asappresearch/abcd` `guidelines.json` schema (dict or list of guideline objects) and `kb.json` workflow action lists; builds one `RealPolicy` per subflow (chunked via `chunk_policy_text` if > 400 words) with `category = flow` (falling back to `"general"` if unmapped in `ontology.json`).
  - Maps official splits: `train -> "train"`, `dev -> "val"`, `test -> "heldout"`.
  - Extracts utterances from each conversation's `original` (or `delexicalized` fallback) turn list: ignores `action` / non-speaker rows, merges consecutive same-speaker utterances with a single space, and emits one `RealSupportExample` per `(customer -> agent)` pair with cumulative `conversation_history`, `ground_truth_policy_ids`, and up to `max_distractors` sibling subflow policy IDs from the same `flow` sampled deterministically with `seed`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_real_abcd.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sentineldesk/data/abcd.py tests/test_real_abcd.py
git commit -m "feat(data): add ABCD downloader and normalizer"
```

---

### Task 3: Doc2Dial Downloader and Normalizer

**Files:**
- Create: `src/sentineldesk/data/doc2dial.py`
- Test: `tests/test_real_doc2dial.py`

**Interfaces:**
- Consumes: `RealPolicy`, `RealSupportExample` from `real_schema.py`; `chunk_policy_text`, `stratified_dialogue_split` from `filters.py`
- Produces:
  - `download_doc2dial(raw_dir: Path, *, force: bool = False) -> Path` (downloads `doc2dial_doc.json`, `doc2dial_dial_train.json`, `doc2dial_dial_validation.json` into `raw_dir / "doc2dial"`, verifying non-empty files)
  - `load_doc2dial(doc2dial_dir: Path, *, seed: int = 1337, val_frac: float = 0.1, max_distractors: int = 4) -> tuple[list[RealPolicy], list[RealSupportExample]]`

- [ ] **Step 1: Write failing tests in `tests/test_real_doc2dial.py`**

```python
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
                        "1": {"id_sp": "1", "id_sec": "sec_a", "text_sp": "You can apply for retirement benefits online at age 62."},
                        "2": {"id_sp": "2", "id_sec": "sec_b", "text_sp": long_span_text},
                        "3": {"id_sp": "3", "id_sec": "sec_c", "text_sp": "Spousal benefits may cover up to half of the primary earner's amount."},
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
                            {"turn_id": 1, "role": "user", "da": "query_condition", "references": [{"sp_id": "1", "label": "precondition"}], "utterance": f"At what age can I start applying for retirement benefits? (case {i})"},
                            {"turn_id": 2, "role": "agent", "da": "respond_solution", "references": [{"sp_id": "1", "label": "solution"}], "utterance": "You can apply for retirement benefits online starting at age 62."},
                            {"turn_id": 3, "role": "user", "da": "query_condition", "references": [{"sp_id": "2", "label": "precondition"}], "utterance": "What are the long policy details for special cases?"},
                            {"turn_id": 4, "role": "agent", "da": "respond_solution", "references": [{"sp_id": "2", "label": "solution"}], "utterance": "The detailed policy outlines all benefit eligibility rules and documentation requirements."},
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
                            {"turn_id": 1, "role": "user", "da": "query_condition", "references": [{"sp_id": "3", "label": "precondition"}], "utterance": "How much can spousal retirement benefits cover?"},
                            {"turn_id": 2, "role": "agent", "da": "respond_solution", "references": [{"sp_id": "3", "label": "solution"}], "utterance": "Spousal benefits may cover up to half of the primary earner's retirement amount."},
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_real_doc2dial.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sentineldesk.data.doc2dial'`

- [ ] **Step 3: Implement `src/sentineldesk/data/doc2dial.py`**

- `download_doc2dial(raw_dir: Path, *, force: bool = False) -> Path`: downloads the official Doc2Dial v1.0.1 archive (`https://doc2dial.github.io/file/doc2dial_v1.0.1.zip` or Hugging Face `IBM/doc2dial` raw archive) via `httpx.get(..., follow_redirects=True, timeout=120.0)` and extracts `doc2dial_doc.json`, `doc2dial_dial_train.json`, and `doc2dial_dial_validation.json` into `raw_dir / "doc2dial"`. Skips if all 3 files exist and are > 0 bytes unless `force=True`.
- `load_doc2dial`:
  - Groups each document's spans by `id_sec`, chunks any section > 400 words via `chunk_policy_text` while recording a `span_to_policy_ids[(doc_id, sp_id)] -> list[str]` map so every referenced `sp_id` resolves to the exact chunk `RealPolicy.id`(s) that contain it.
  - Uses `stratified_dialogue_split` on official `train` dialogues (`val_frac=0.1`, `seed=seed`) to assign `"train"` / `"val"`, and maps official `validation` dialogues to `"heldout"`.
  - Extracts each `(user -> agent)` turn pair where the agent turn has `references`, mapping `sp_id`s through `span_to_policy_ids` into `ground_truth_policy_ids`, and sampling up to `max_distractors` sibling policy IDs from the same document (falling back to same `domain` if single-section).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_real_doc2dial.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/sentineldesk/data/doc2dial.py tests/test_real_doc2dial.py
git commit -m "feat(data): add Doc2Dial downloader and normalizer"
```

---

### Task 4: Ingestion Orchestrator, Quality Report, and CLI Command

**Files:**
- Create: `src/sentineldesk/data/ingest_real.py`
- Modify: `src/sentineldesk/cli.py` (add `ingest-real-data` command alongside Phase 1 commands)
- Test: `tests/test_real_ingest.py`

**Interfaces:**
- Consumes: `download_abcd`, `load_abcd` (`abcd.py`); `download_doc2dial`, `load_doc2dial` (`doc2dial.py`); `filter_and_deduplicate`, `verify_no_leakage` (`filters.py`); `RealPolicy`, `RealSupportExample`, `RealDatasetReport` (`real_schema.py`); `write_jsonl`, `dump_json` (`schema.py`)
- Produces:
  - `build_report(raw_count: int, kept: list[RealSupportExample], policies: list[RealPolicy], drops: dict[str, int], leakage: dict[str, Any]) -> RealDatasetReport`
  - `ingest_real_data(sources: list[str], *, raw_dir: Path, out_dir: Path, report_path: Path, seed: int = 1337, force_download: bool = False, skip_download: bool = False) -> RealDatasetReport`
  - CLI command `sentineldesk ingest-real-data`

- [ ] **Step 1: Write failing tests in `tests/test_real_ingest.py`**

```python
import json
from pathlib import Path

from typer.testing import CliRunner

from sentineldesk.cli import app
from sentineldesk.data.ingest_real import ingest_real_data
from sentineldesk.data.real_schema import RealPolicy, RealSupportExample
from sentineldesk.data.schema import read_jsonl
from tests.test_real_abcd import _write_abcd_fixture
from tests.test_real_doc2dial import _write_doc2dial_fixture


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
            "--sources", "abcd",
            "--raw-dir", str(raw_dir),
            "--out-dir", str(out_dir),
            "--report-path", str(report_path),
            "--skip-download",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "tickets.jsonl").exists()
    assert report_path.exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_real_ingest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'sentineldesk.data.ingest_real'`

- [ ] **Step 3: Implement `src/sentineldesk/data/ingest_real.py` and CLI wiring in `src/sentineldesk/cli.py`**

- In `src/sentineldesk/data/ingest_real.py`:
  - `ingest_real_data` validates `sources` (subset of `{"abcd", "doc2dial"}`), runs downloaders unless `skip_download=True`, loads policies and raw examples from each requested source, runs `filter_and_deduplicate`, runs `verify_no_leakage` (raising `RuntimeError` if `not leakage["ok"]`), prunes unreferenced policies only if desired (keep all loaded policies so distractor/category retrieval has the full KB), writes `out_dir / "policies.jsonl"`, `out_dir / "tickets.jsonl"`, and `report_path`, and returns `RealDatasetReport`.
  - `build_report` computes `total_raw`, `total_kept`, `total_policies`, `by_source`, `by_split`, `by_source_and_split`, `by_domain`, `drop_counts`, median & p95 word/char lengths for `customer_query`, `conversation_history`, `gold_response`, and `policy_body`, and `leakage_check`.
- In `src/sentineldesk/cli.py`:
  - Add `@app.command("ingest-real-data")` with `--sources` (default `"abcd,doc2dial"`), `--raw-dir`, `--out-dir`, `--report-path`, `--seed`, `--force-download`, `--skip-download`, printing a Rich summary table of `RealDatasetReport`.

- [ ] **Step 4: Run full test suite and linter to verify zero regressions**

Run: `pytest -v && ruff check src tests`
Expected: All existing + new tests PASS, `ruff check` reports 0 errors.

- [ ] **Step 5: Commit**

```bash
git add src/sentineldesk/data/ingest_real.py src/sentineldesk/cli.py tests/test_real_ingest.py
git commit -m "feat(cli): add ingest-real-data pipeline and quality report"
```
