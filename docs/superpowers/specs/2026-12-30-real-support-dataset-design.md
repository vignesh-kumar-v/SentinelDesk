# Real Policy-Grounded Support Dataset — Design

**Date:** 2026-12-30  
**Status:** Draft (pending approval)  
**Scope:** Dataset ingestion, normalization, quality filtering, leakage-free splitting, and reporting for SentinelDesk's real-data upgrade (dataset layer only; training, judging, and agent graph updates follow in separate phases).

---

## 1. Intent & Why

SentinelDesk's current pipeline trains and evaluates on synthetic "Nimbus" support tickets generated from 22 handcrafted policies in `configs/policies.yaml` (yielding 290 usable DPO pairs). Under a rigorous, length-deconfounded evaluation, DPO on that dataset produced a +0.124 correctness gain that did not clear statistical significance or practical significance (+0.25).

Replacing synthetic tickets with **100% real human-written, policy-grounded support conversations** solves three root limitations at once:
1. **Scale:** Moves from ~290 usable training pairs to thousands of real customer–agent turns.
2. **Linguistic realism:** Captures genuine human phrasing, ambiguity, multi-turn follow-ups, and real customer misunderstandings rather than LLM-generated persona templates.
3. **Preserves checkable correctness:** Unlike raw support logs (e.g., Twitter/Ubuntu), both chosen datasets pair every real dialogue with explicit ground-truth guidelines or documents—preserving SentinelDesk's core principle that correctness is verifiable against policy text, not judge vibes.
4. **Unlocks gold human replies:** Real agent responses are preserved alongside each turn, enabling future SFT warm-start, reference comparisons, or preference pair construction without forcing off-policy frontier distillation.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Build a reproducible ingestion and normalization pipeline combining **ABCD** (`asappresearch/abcd`) and **Doc2Dial** (`IBM/doc2dial`) into a single unified, validated JSONL dataset under `data/real/`.
- Preserve both **exact ground-truth policy/passage grounding** and **category/document-level distractor context** so downstream retrieval and policy-adherence evaluation remain non-trivial.
- Guarantee **zero data leakage** between `train`, `val`, and `heldout` splits (grouped strictly by dialogue ID; no turns from the same conversation ever cross splits).
- Filter out non-substantive conversational filler (greetings, closings, "ok/thanks", agent-action-only turns) with transparent, auditable drop counts.
- Emit a deterministic dataset quality report (`reports/real_dataset_report.json`) covering row counts, source mix, split sizes, turn/response length distributions, grounding coverage, and filter drop reasons.
- Keep SentinelDesk's existing synthetic pipeline and `data/processed/tickets.jsonl` intact and unbroken so old reports remain reproducible.

### Non-Goals (explicitly out of scope for this phase)
- Changing the DPO training loop (`src/sentineldesk/dpo/`), LLM judge rubric, or LangGraph serving pipeline yet.
- Integrating NVIDIA NeMo Data Designer synthetic augmentation (explicitly deferred as an optional future layer on the training split only).
- Adding ungrounded real support logs (Twitter Support, Ubuntu Dialogue).
- Downloading or hosting private/commercial datasets.

### Anti-Goals (what would make this a failure even if it runs)
- **Split leakage:** Turns from the same dialogue appearing in both `train` and `heldout`, or re-shuffling splits across re-runs.
- **Filler pollution:** Training on "Hi, how can I help?" or "Thanks, have a nice day!" turns that carry zero policy signal.
- **Silent truncation or missing grounding:** Keeping examples whose referenced document/guideline cannot be resolved.
- **Hidden split skew:** Failing to stratify sub-splits or failing to surface source/domain distribution imbalances between `train` and `heldout` in the dataset report.

---

## 3. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **1. Real Policy-Grounded Corpus (ABCD + Doc2Dial)** | Combine ABCD (~10k human e-commerce/SaaS support dialogues + agent guidelines/workflows) and Doc2Dial (~4.5k human dialogues + 450+ real public-service docs with span-level grounding). | 100% real human data; preserves verifiable policy correctness; 10×–30× scale. Requires normalizing two distinct raw schemas. | **Selected** |
| **2. Broad Real Mix (+ Twitter / Ubuntu)** | Add ungrounded real logs (`twcs`/TweetSumm, Ubuntu IRC) to ABCD + Doc2Dial. | Higher raw linguistic noise, but lacks ground-truth policies—dilutes policy-faithfulness training and breaks checkable-correctness grading. | Rejected |
| **3. Hybrid (Real Seed + NeMo Data Designer)** | Seed NVIDIA NeMo Data Designer with real dialogues/policies to synthesize hard edge cases and contrastive preference pairs. | Adds controllable adversarial scale, but adds heavy SDG infrastructure and risks re-introducing synthetic artifacts/confounds before we have a clean real-data baseline. | Deferred (optional future layer on train split only) |

---

## 4. Data Sources & Raw Acquisition

Raw archives are downloaded once and cached under `data/raw/` (gitignored). The downloader must be idempotent (skip if already present unless `--force` is passed) and verify non-empty integrity.

1. **ABCD (`asappresearch/abcd`)**
   - Source: Official GitHub repository (`https://github.com/asappresearch/abcd/raw/master/data/`):
     - `abcd_v1.1.json.gz` (official `train`, `dev`, `test` splits; ~10,042 dialogues)
     - `guidelines.json` (agent policy/FAQ guidelines)
     - `kb.json` (workflow action sequences per subflow)
     - `ontology.json` (flows, subflows, intents)
   - License: MIT / open research repo (record source URL and commit/file provenance in metadata).

2. **Doc2Dial (`IBM/doc2dial`, v1.0.1)**
   - Source: Official Hugging Face dataset (`IBM/doc2dial`, or direct raw files `doc2dial_doc.json`, `doc2dial_dial_train.json`, `doc2dial_dial_validation.json` via `huggingface_hub` / `datasets` / direct archive URL).
   - Contains 4 domains (`ssa`, `va`, `dmv`, `studentaid`), 450+ real public-service documents with span-level annotations (`sp_id`, `text_sp`, `title`), and ~4,500+ dialogues with official `train` and `validation` splits.
   - License: CC-BY-3.0 (record provenance in metadata).

---

## 5. Unified Data Schema

All outputs are validated with Pydantic models and written as JSONL under `data/real/`:

### 5.1 `data/real/policies.jsonl` (`RealPolicy`)
Represents a single ground-truth policy/guideline document or document section:
- `id: str` — Globally unique, deterministic ID (e.g., `abcd:<subflow>` or `doc2dial:<doc_id>#<sec_id>`).
- `source: Literal["abcd", "doc2dial"]`
- `domain: str` — Source domain/flow (e.g., `order_issue`, `account_access`, `ssa`, `dmv`).
- `category: str` — Retrieval category joining `tickets.jsonl` and `policies.jsonl` (builder call: native ABCD flow name for ABCD; domain name for Doc2Dial — rather than forcing 14 real domains into SentinelDesk's 5 fictional Nimbus categories).
- `title: str` — Human-readable title (subflow name or document/section title).
- `body: str` — Clean, normalized policy/guideline text (long Doc2Dial sections chunked to ≤ 400 words so retrieved excerpts fit cleanly within Qwen2.5-0.5B's context window).
- `metadata: dict[str, Any]` — Optional source metadata (e.g., ABCD workflow actions, Doc2Dial span IDs).

### 5.2 `data/real/tickets.jsonl` (`RealSupportExample`)
Represents one substantive customer-support turn ready for resolution, SFT, or DPO candidate generation:
- `id: str` — Deterministic ID (`abcd:<convo_id>:t<turn_idx>` or `doc2dial:<dial_id>:t<turn_idx>`).
- `source: Literal["abcd", "doc2dial"]`
- `dialogue_id: str` — Original conversation ID (used as the atomic grouping key for splits).
- `domain: str` — Source domain/flow.
- `category: str` — Matches `RealPolicy.category` (native ABCD flow name for ABCD; domain name for Doc2Dial) so category-level retrieval joins cleanly on `(source, category)`.
- `conversation_history: list[dict[str, str]]` — Prior turns in `[{"role": "customer"|"agent", "content": "..."}]` format (empty list for first-turn queries).
- `customer_query: str` — The customer message being answered.
- `gold_response: str` — The real human agent's reply to that turn.
- `ground_truth_policy_ids: list[str]` — Exact `RealPolicy.id`(s) that ground this turn (guaranteed to exist in `policies.jsonl`).
- `distractor_policy_ids: list[str]` — Additional same-domain/same-document `RealPolicy.id`(s) (up to a fixed cap, e.g. 4) so the agent must identify the right policy rather than being handed only the answer.
- `split: Literal["train", "val", "heldout"]`
- `metadata: dict[str, Any]` — Turn index, intent/subflow or dialogue act (`da`), char/word lengths.

---

## 6. Extraction, Grounding & Quality Filtering Rules

### 6.1 Turn Extraction
- **Doc2Dial:** Extract every `(customer turn → agent turn)` pair where the agent turn has at least one valid `references` span (`sp_id`) pointing to `doc2dial_doc.json`. Group adjacent spans by document section into `RealPolicy` records; link the turn's referenced section(s) as `ground_truth_policy_ids` and sibling sections from the same document (or same domain if single-section) as `distractor_policy_ids`.
- **ABCD:** For each dialogue, extract substantive `(customer → agent)` turns (excluding pure system/action tokens, merging consecutive same-speaker messages). Mid-dialogue verification and slot-collection turns (e.g., asking for email, username, or order ID) are **kept** (design call), because verification steps are explicitly required by ABCD's `kb.json` workflow policies and represent genuine policy-grounded support behavior; pure greetings/closings are still removed by the filler filter below. Construct one `RealPolicy` per subflow combining its matching entries from `guidelines.json` and workflow steps from `kb.json`. Link the dialogue's subflow policy as `ground_truth_policy_ids` and sibling subflows from the same top-level flow as `distractor_policy_ids`.

### 6.2 Quality Filters (with Auditable Drop Counts)
Every dropped record increments a named counter in the dataset report:
1. **Missing grounding:** Drop if `ground_truth_policy_ids` is empty or any referenced policy body is empty.
2. **Filler / trivial turns:** Drop if `customer_query` has < 4 words OR `gold_response` has < 8 words, or if `gold_response` matches pure greeting/closing/acknowledgment patterns (e.g., `"you're welcome"`, `"is there anything else"`, `"thank you for contacting"` with no substantive content).
3. **Excessive length:** Drop outliers where dialogue input (`conversation_history + customer_query`, excluding attached policy bodies) exceeds 800 words or `gold_response` exceeds 400 words. Policy bodies are bounded separately (≤ 400 words per `RealPolicy` chunk) so distractor length never causes valid tickets to be dropped; final prompt-budget truncation remains the responsibility of downstream prompt rendering.
4. **Deduplication:** Deduplicate exact `(normalized_customer_query, ground_truth_policy_ids)` pairs within each split, and remove any `train` example whose normalized query+grounding overlaps with `val` or `heldout`.

### 6.3 Leakage-Free Splitting
- **Atomic unit:** `dialogue_id` (all turns from one conversation go to the same split).
- **Preserve all qualifying data (no destructive downsampling):** Keep all qualifying examples from the official splits so no real data is discarded at ingestion time; report exact per-source and per-domain split shares in `reports/real_dataset_report.json` so downstream training/evaluation can stratify or weight explicitly if needed.
- **Official split mapping:**
  - **ABCD:** Official `train` → `train`, official `dev` → `val`, official `test` → `heldout`.
  - **Doc2Dial:** Official `train` → `train` (90% of dialogues) + `val` (10% of dialogues, stratified by `domain`), official `validation` → `heldout` (since Doc2Dial's test set labels are withheld).
- **Determinism:** Fixed seed (`get_settings().seed`, default 1337) for any sub-split or distractor sampling.

---

## 7. CLI & Reporting Surface

Add a single idempotent CLI command (leaving existing `gen-tickets` untouched):
- `sentineldesk ingest-real-data` (options: `--sources abcd,doc2dial`, `--out-dir data/real`, `--raw-dir data/raw`, `--force-download`, `--seed`).
- Writes:
  - `data/real/policies.jsonl`
  - `data/real/tickets.jsonl`
  - `reports/real_dataset_report.json` (total raw vs. kept counts, per-source & per-split breakdown, filter drop counts by reason, median/p95 word & char lengths for queries, histories, policies, and gold responses, plus a leakage verification flag confirming 0 shared `dialogue_id`s across splits).
- Prints a Rich summary table of the report so we can inspect real dataset quality immediately before touching Phase 1b/2.

---

## 8. Left to the Builder
- Exact HTTP/library mechanism for fetching Doc2Dial (`huggingface_hub` direct file download vs. `datasets` library, preferring zero new heavy dependencies if `huggingface_hub` + `httpx` already in `pyproject.toml` suffice).
- Exact regex/heuristic list for greeting/closing filler filtering (covered by unit tests with representative keep/drop examples).
- Exact module layout under `src/sentineldesk/data/` (e.g., `real_schema.py`, `abcd.py`, `doc2dial.py`, `ingest.py`).
- Unit tests using small checked-in fixtures (no network access required for `pytest`).
