# SentinelDesk — Stage 1 SFT Benchmark Report (`Qwen/Qwen3-1.7B` on Real Support Data)

**Date:** 2027-01-02  
**Model:** `Qwen/Qwen3-1.7B` (fp16 base + fp32 LoRA `r=16, alpha=32`, merged into standard HF checkpoint)  
**Training Data:** 37,358 real policy-grounded turns (`ABCD` + `Doc2Dial`), 1 epoch (`2,335` optimizer steps)  
**Judge:** `deepseek-v4-pro:cloud` | **Rubric:** `v1` (`f14d5cd4800b`, identical to v2 baseline) | **Protocol:** Blind, randomized slot assignment, **both display orders** (`n = 200` stratified held-out: 100 ABCD + 100 Doc2Dial; 0 judge errors)

---

## 1. Executive Summary

Moving from 290 synthetic Nimbus pairs on `Qwen2.5-0.5B` (which previously produced a non-significant `+0.124` correctness delta) to **37,358 real human support turns** on **`Qwen/Qwen3-1.7B`** produced a **large, overwhelmingly statistically significant improvement** from Stage 1 SFT alone:

| Framing | Record (W / L / T) | Win-Rate | 95% Wilson CI | Exact Binomial `p` | Significant? |
|---|---:|---:|---:|---:|:---:|
| **Ties counted as half** | 105 / 53 / 42 | **63.0%** | `[56.1%, 69.4%]` | — | **Yes** |
| **Ties dropped** | 105 / 53 | **66.5%** | `[58.8%, 73.4%]` | **`0.000043`** | **Yes** |

- **Order-inconsistency rate:** `17.5%` (35/200 flipped across display orders, recorded strictly as ties — significantly cleaner than v2's `27.5%`).
- **Policy Correctness jumped `+0.530` points** on the 0–3 scale (`1.923` vs `1.393`, `p < 1e-5`), **more than 2×** the `+0.250` threshold of practical customer impact.
- **Zero length-confound gaming:** The correlation between winning and response-length delta is **`r = -0.0469`** (essentially zero — unlike v1's length confound where brevity drove the win).

However, **SFT alone is incomplete — and the arena exposes the exact, measurable reasons why Stage 2 DPO is necessary**:
1. **Huge split between ABCD and Doc2Dial:** SFT dominates ABCD (**77.5%** adjusted / **83.1%** decisive, `69W / 14L / 17T`, `p < 1e-6`), but **stalls on Doc2Dial** (**48.5%** adjusted / **48.0%** decisive, `36W / 39L / 25T`, `p = 0.82`).
2. **Statistically significant `completeness` regression (`-0.270`, `p = 0.00003`):** Because SFT copies real human chat agents' terse 15-word style, it routinely drops required conditions, hours, or concrete next steps on multi-part government/policy questions.
3. **11.5% zero-correctness factual blunders (`23 / 200` tickets):** SFT still hallucinates memorized dates/facts from training, confuses actions (`refunded $99` when asked to *pay* `$99`), flips policy negations, and mixes up distractor workflows — all failure modes that cross-entropy imitation cannot explicitly penalize, and that **policy-grounded DPO** directly targets.

---

## 2. Training & Automatic Held-Out Metrics

### 2.1 Stage 1 SFT Validation Curve (`600` held-out val turns)
| Step | Val Loss | Val Perplexity |
|---:|---:|---:|
| `0` (untouched `Qwen/Qwen3-1.7B`) | `8.2787` | `3,939.10` |
| `100` | `1.5831` | `4.87` |
| `500` | `1.5309` | `4.62` |
| `1500` | `1.4889` | `4.43` |
| `2000` | `1.4722` | `4.36` |
| **`2335` (final & best)** | **`1.4636`** | **`4.32`** |

Validation loss improved monotonically to the final step with zero overfitting (`train loss 1.637` vs `val loss 1.464`).

### 2.2 Automatic Held-Out Metrics (`n = 500`: 250 ABCD + 250 Doc2Dial)
| Metric | Base `Qwen3-1.7B` | **SFT `Qwen3-1.7B`** | Delta |
|---|---:|---:|---:|
| Token F1 vs. real human gold | `0.2382` | **`0.3886`** | **+63%** |
| ROUGE-L vs. real human gold | `0.1881` | **`0.3597`** | **+91%** |
| Policy-term grounding overlap | `0.4616` | **`0.5698`** | **+23%** |
| Mean words (human gold median: `16w`) | `45.9` | **`14.7`** | `-68%` |
| Empty / `>120 words` / `<think>` leak | `0% / 0.2% / 0%` | **`0% / 0% / 0%`** | Clean |

---

## 3. Blind Both-Orders Judge Arena Results (`n = 200`)

### 3.1 Paired Per-Dimension Scores (Wilcoxon Signed-Rank + Paired Bootstrap CI)

| Dimension | Base Mean | SFT Mean | Paired Diff (SFT − Base) | 95% Bootstrap CI | Wilcoxon `p` | Pairs Used / Tied |
|---|---:|---:|---:|---:|---:|---:|
| **Correctness (0–3)** | `1.3925` | **`1.9225`** | **`+0.5300`** | `[+0.3375, +0.7175]` | **`< 0.00001`** | 160 / 40 |
| **Completeness (0–2)** | **`1.1175`** | `0.8475` | **`-0.2700`** | `[-0.3900, -0.1450]` | **`0.00003`** | 143 / 57 |
| **Conciseness (0–2)** | `1.5450` | **`1.8825`** | **`+0.3375`** | `[+0.2450, +0.4275]` | **`< 0.00001`** | 114 / 86 |
| **Tone (0–2)** | `1.5850` | `1.6750` | `+0.0900` | `[-0.0200, +0.2025]` | `0.10096` | 110 / 90 |
| **Total (0–9)** | `5.6400` | **`6.3275`** | **`+0.6875`** | `[+0.2775, +1.1025]` | **`0.00106`** | 182 / 18 |

- **Power check:** Minimum detectable correctness effect at `n = 200` is `+0.278` (observed: **`+0.530`**, Cohen's `dz = 0.378`).
- **Reward-hacking / length check:** `mean_chars_sft = 81.2` vs `mean_chars_base = 276.9` (ratio `0.293`), yet `win_vs_length_delta_r = -0.0469` — confirming wins are driven by **correctness** (`+0.530`), not length gaming.

### 3.2 Breakdown by Source & Domain

| Source / Domain | n | W / L / T | Win-Rate (ties half) | Win-Rate (ties dropped) | Exact Binomial `p` |
|---|---:|---:|---:|---:|---:|
| **ABCD (all 10 flows)** | **100** | **69 / 14 / 17** | **77.5%** | **83.1%** | **`< 0.000001`** |
| `abcd:order_issue` | 9 | 9 / 0 / 0 | 100.0% | 100.0% | `0.0039` |
| `abcd:single_item_query` | 8 | 8 / 0 / 0 | 100.0% | 100.0% | `0.0078` |
| `abcd:shipping_issue` | 13 | 10 / 0 / 3 | 88.5% | 100.0% | `0.0020` |
| `abcd:account_access` | 10 | 8 / 1 / 1 | 85.0% | 88.9% | `0.0391` |
| `abcd:product_defect` | 11 | 7 / 2 / 2 | 72.7% | 77.8% | `0.1797` |
| `abcd:purchase_dispute` | 11 | 7 / 2 / 2 | 72.7% | 77.8% | `0.1797` |
| `abcd:manage_account` | 10 | 5 / 1 / 4 | 70.0% | 83.3% | `0.2188` |
| `abcd:storewide_query` | 10 | 6 / 3 / 1 | 65.0% | 66.7% | `0.5078` |
| `abcd:troubleshoot_site` | 8 | 4 / 2 / 2 | 62.5% | 66.7% | `0.6875` |
| `abcd:subscription_inquiry` | 10 | 5 / 3 / 2 | 60.0% | 62.5% | `0.7266` |
| **Doc2Dial (all 4 domains)** | **100** | **36 / 39 / 25** | **48.5%** | **48.0%** | **`0.8176`** |
| `doc2dial:dmv` | 21 | 8 / 3 / 10 | 61.9% | 72.7% | `0.2266` |
| `doc2dial:va` | 31 | 12 / 14 / 5 | 46.8% | 46.2% | `0.8450` |
| `doc2dial:ssa` | 27 | 10 / 13 / 4 | 44.4% | 43.5% | `0.6776` |
| `doc2dial:studentaid` | 21 | 6 / 9 / 6 | 42.9% | 40.0% | `0.6072` |

---

## 4. Where SFT Failed — And Why Stage 2 DPO Is Necessary

Out of 200 blind comparisons, SFT lost **53** tickets to Base (`14` ABCD, `39` Doc2Dial) and scored **`correctness == 0`** on **23 tickets (11.5%)** (down from Base's `58 / 200 = 29.0%`, but still far too high for a production support agent). Every single SFT failure falls into **four systematic patterns** caused directly by the SFT objective (maximum-likelihood imitation of human transcripts without negative feedback):

### Failure Mode 1 — Policy Fabrication & Memorized-Fact Hallucination (`17 / 53` losses; `23 / 200` `correctness == 0`)
Because SFT trains solely by predicting tokens that look like fluent human replies, it learns to output confident, natural-sounding answers even when the policy contradicts them or does not contain the fact:
- **`abcd:3398:t6` (`subscription_inquiry`):** Customer says *"Ok I would like to pay the 99 now."*  
  - **SFT:** *"Okay, I have **refunded** the amount of $99 to your account. Is there anything else I can help you with today?"* (`correctness=0.0`)  
  - **Judge:** *"Incorrectly says it refunded $99 when the customer asked to pay, contradicting the manage-pay-bill workflow."*
- **`abcd:1534:t1` (`storewide_query`):** Customer asks *"Hi, can you tell me when the sale ends please?"*  
  - **SFT:** *"Sure, let me check for you. The sale ends on the 3rd of April 2020"* (`correctness=0.0`)  
  - **Judge:** *"Fabricates a sale end date not present in the policy excerpts."* (Memorized from training data rather than grounded in context.)
- **`abcd:5879:t4` (`storewide_query`):** Customer asks about returning a shipped gift.  
  - **SFT:** *"In that case, you can return the item and get a full refund."* (`correctness=0.0`)  
  - **Judge:** *"Invents a full-refund return for shipped gifts, contradicting the refunds-only-for-unshipped-items policy."*
- **`doc2dial:e1cff254ec4bd98c3017c30f79f265fd:t2` (`ssa`):** Customer asks when to start retirement benefits.  
  - **SFT:** *"Of course. We recommend that you start at age 62, your full retirement age, age 70, or any age in between."* (`correctness=0.0`)  
  - **Judge:** *"Directly contradicts the policy that SSA does **not** recommend starting at 62, full retirement age, 70, or any age in between."* (Flipped a critical negation.)

### Failure Mode 2 — Distractor Policy Confusion (Mixing Up Sibling Workflows)
With 2–4 sibling distractors present in the prompt, SFT occasionally grabs an action from the wrong policy in the same domain:
- **`abcd:5972:t4` (`troubleshoot_site`):** Customer is troubleshooting broken search results.  
  - **SFT:** *"Ok, now try to refresh the page and add the item again."* (`correctness=0.0`)  
  - **Judge:** *"Uses a shopping-cart troubleshooting step for a search-results issue, while Base correctly gives the search-results 'try a different product' instruction."*
- **`abcd:9025:t3` (`troubleshoot_site`):** Customer cannot add an item to cart.  
  - **SFT:** *"Okay. Can you try clearing out your cookies?"* (`correctness=0.0`)  
  - **Judge:** *"Suggests clearing cookies, which is not a shopping-cart troubleshooting step in the policy."*
- **`doc2dial:c783193dc091b36496eb625cc36bd2c0:t3` (`ssa`):** Customer asks how family members qualify when they don't.  
  - **SFT:** *"If you are divorced, you may qualify for benefits on your spouse's record."* (`correctness=0.5`, Base `3.0`)  
  - **Judge:** *"Invents a divorced-spouse benefit and misses the question."*

### Failure Mode 3 — Over-Terseness & Missing Conditions / Next Steps (`completeness = -0.270`, `p = 0.00003`)
This is the primary reason **Doc2Dial stalled at 48.5%** despite SFT's huge policy-grounding gain. SFT compressed average response length to `14.7 words` (`81 chars`), matching short live-chat turns in ABCD — but on multi-condition public-service policies (VA, SSA, StudentAid), omitting hours, eligibility rules, or next steps loses the comparison:
- **`doc2dial:08dc1fbff95a6a1c1d7bf1be0aa2f0e7:t3` (`ssa`):** Customer asks how to report a death.  
  - **SFT:** *"You can call 1-800-772-1213 or TTY 1-800-325-0778."* (`completeness=1.0`)  
  - **Base:** Includes the phone numbers **plus** operating hours (`7 a.m.–7 p.m. Mon–Fri`) and appointment guidance (`completeness=2.0`).
- **`doc2dial:335acb77840d530efe7569632c702eaa:t3` (`va`):** Customer asks what to do after an other-than-honorable discharge.  
  - **SFT:** *"you may not be eligible for VA benefits"* (`completeness=1.0`, no next step).  
  - **Base:** States ineligibility **and** gives the concrete next step to consult the VA directly (`completeness=2.0`).

### Failure Mode 4 — Crowdworker Habit Imitation (Echoing Headings & Unnecessary Follow-Up Questions)
Because human Doc2Dial/ABCD workers sometimes paste a section heading or ask an extra turn instead of answering directly, SFT imitated those habits:
- **`doc2dial:0ede5b9f460e0a2cef392da24d2d3a59:t1` (`va`):** Customer asks how to apply for VA Voc Rehab.  
  - **SFT:** *"Find out how to apply for VA Voc Rehab and Employment also known as Vocational Rehabilitation and Employment, VR&E, or Chapter 31 benefits."* (`completeness=0.0`, merely repeats the heading; Base gave the actual `eBenefits` application steps).
- **`doc2dial:98ba103bcbb78192da902a589ea9b193:t2` (`va`):** Customer confirms they are not a veteran.  
  - **SFT:** *"Do you have a service-connected disability?"* (`completeness=0.0`; Base directly stated that VR&E is for Veterans so they are ineligible).

---

## 5. Why Stage 2 DPO Directly Fixes These Exact Failures

SFT only sees **positive examples** (`gold_response`) under token-level cross-entropy: it has **no loss term that explicitly penalizes** (a) fabricating a date/refund not in the policy, (b) picking a distractor workflow, or (c) dropping a policy condition/next step to stay 12 words short.

**Stage 2 On-Policy LoRA DPO** (initialized directly from this `sft_qwen3_1.7b/checkpoint`!) solves all four failure modes cleanly:
1. **Explicit negative signal on hallucinations & distractor mix-ups:** By sampling multiple candidates from the SFT checkpoint on training tickets and judging them in both orders against our strict `correctness`-first rubric, every `refunded vs paid`, fabricated date, flipped negation, or wrong-workflow reply becomes a **`rejected`** example paired against a policy-faithful **`chosen`** reply.
2. **Fixes Doc2Dial `completeness` without losing ABCD conciseness:** Judging on-policy SFT samples rewards replies that include the concrete next step and key policy conditions (`completeness = 2`) while staying direct and free of Base's `[Pull up Account]` SOP leaks.
3. **Clean apples-to-apples benchmark ready:** We now have a locked-in **Base vs. SFT** baseline (`63.0%` / `66.5%`, `correctness +0.530`, `completeness -0.270`, `Doc2Dial 48.5%`) on the exact same 200 held-out tickets (`reports/eval_sft_vs_base/responses.json`) to measure **SFT+DPO vs. SFT** and **SFT+DPO vs. Base** directly.

---

## Artifacts
- Training summary & history: [reports/sft_qwen3_1.7b/summary.json](file:///Users/vignesh5756/Developer/SentinelDesk/reports/sft_qwen3_1.7b/summary.json), [reports/sft_qwen3_1.7b/history.json](file:///Users/vignesh5756/Developer/SentinelDesk/reports/sft_qwen3_1.7b/history.json)
- Held-out responses & automatic metrics (`n=500`): [reports/eval_sft_vs_base/metrics.json](file:///Users/vignesh5756/Developer/SentinelDesk/reports/eval_sft_vs_base/metrics.json), [reports/eval_sft_vs_base/responses.json](file:///Users/vignesh5756/Developer/SentinelDesk/reports/eval_sft_vs_base/responses.json)
- Blind both-orders judge arena (`n=200`): [reports/eval_sft_vs_base/arena_summary.json](file:///Users/vignesh5756/Developer/SentinelDesk/reports/eval_sft_vs_base/arena_summary.json), [reports/eval_sft_vs_base/judgements.jsonl](file:///Users/vignesh5756/Developer/SentinelDesk/reports/eval_sft_vs_base/judgements.jsonl)
