# Decisions and findings

Running notes on choices that were not obvious, and on things that broke. Written
as they happened rather than reconstructed afterwards.

## D1 — Tickets are generated *from* a ground-truth policy

The judge needs something to grade correctness against. Without a known-correct
answer an LLM judge can only score tone, fluency and length — and DPO trained on
tone-only preferences teaches confident writing, not accuracy, which is precisely
the failure this project is supposed to be able to detect.

So `configs/policies.yaml` holds 22 hand-written support policies, each ticket is
generated from one, and the judge sees the policy excerpts alongside both
candidate responses. Roughly a third of tickets carry a confidently wrong customer
assumption the policy contradicts; those are where a weak model separates from a
good one, because agreeing with the customer is the path of least resistance.

The resolution agent is given the whole *category's* policies, not the one policy
its ticket came from. Handing it exactly the right excerpt would make the task
trivial and flatten the preference signal.

## D2 — Both DPO candidates come from the base model, not a teacher

The obvious way to get a strong "chosen" response is to generate it with a frontier
model. That would make DPO into distillation wearing preference-learning's clothes,
and the implicit reward would be defined over responses the policy could never have
produced. Both candidates come from Qwen2.5-0.5B-Instruct; the two strategies differ
only in system prompt and sampling temperature.

The pair records the *canonical* prompt for both sides, since DPO conditions chosen
and rejected on a single shared prompt. This mirrors how UltraFeedback-style datasets
are built.

## D3 — Every comparison is judged in both display orders

LLM judges have a documented bias toward whichever response appears first. Judging
once folds that bias into the training data where it is indistinguishable from
signal. Judging twice with the order swapped costs 2x the calls and buys two things:
a label only survives if the judge agrees with itself across the swap, and the
disagreement rate becomes a measured number that bounds how much any downstream
win-rate can be trusted.

## D4 — Correctness overrides the rubric total, rather than being weighted heavily

An early version scored four dimensions and took the higher total. On inspection the
judge kept preferring fluent wrong answers over clumsy right ones, because three
writing dimensions outvote one correctness dimension. The rubric now states: if
exactly one response scores 0 on correctness, the other wins outright. Length and
formatting are named as explicit non-criteria, since one of the two candidate
strategies is verbose by construction and an unaddressed verbosity bias would make
the labels mostly a measurement of which prompt was wordier.

## D5 — Reference log-probs are computed once and the reference model is freed

The DPO reference policy is frozen and never updated, so re-running it every step is
a second forward pass per batch and a second model resident in memory, both for
nothing. One pass up front caches them; the reference model is then released. On a
24 GB unified-memory machine this is the difference between comfortable and tight.
The `cache_reference` flag exists so the naive path is still reachable if the
reference is ever made non-static.

## D6 — The escalation gate is rule-based

Per the blueprint, and for a second reason: the reasons are the product. "Escalated
because the draft contradicted ACC-02" is something a support org can audit; a
learned confidence head emitting 0.41 is not. Some requests escalate regardless of
the score — 2FA disable, GDPR erasure, SLA credits, invoice entity changes — because
on those a fluent, confident draft is the dangerous outcome, not a reassuring one.

## D7 — Wilson intervals and an exact binomial test, not the normal approximation

With ~150 held-out tickets and a win-rate that may sit near a boundary, the normal
approximation produces intervals that run outside [0, 1] and a p-value that is not
trustworthy. Both are written out in `eval/stats.py` and checked in tests against
published values.

## F1 — vLLM on Apple silicon: builds, then deadlocks at device init

vLLM ships no macOS wheel (PyPI has Linux only) and has no Metal/MPS backend, so
serving on this machine means compiling the CPU backend from source. That part works
— `vllm 0.11.0+cpu` builds and installs — after three fixes, none of which announce
themselves:

1. `--no-build-isolation` runs the build backend in the target environment, so
   vLLM's own build dependencies have to be installed first. Without them the
   metadata step dies on `ModuleNotFoundError: setuptools_scm`, which reads like a
   vLLM packaging bug and is not one.
2. `requirements/cpu.txt` pins `torch==2.8.0` for Darwin but leaves `torchaudio`
   unpinned, so pip resolves the newest torchaudio — built against a different
   torch. The install succeeds. The failure surfaces much later, inside the running
   server, as `dlopen ... Symbol not found: _torch_library_impl`.
3. vLLM 0.11 requires `transformers >= 4.55.2` with no upper bound. transformers 5
   removed `all_special_tokens_extended`, which vLLM's tokenizer cache calls, so a
   fresh install resolves to a transformers that vLLM cannot use.

What does not work is startup. The CPU worker reaches
`cpu_worker.py:66 init_cpu_threads_env` and then sits at 0% CPU indefinitely. This
reproduces with the API server and with the offline `LLM` class, with the V1 engine
in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) and in its spawned subprocess, and
with `--enforce-eager` (ruling out a slow inductor compile — a compile would burn
CPU, and this burns none).

A `faulthandler.dump_traceback_later(90, exit=True)` watchdog armed before the call
also never fired, which is the informative part: that watchdog runs on its own C
thread and does not need the GIL. A hang that takes the watchdog down with it points
below Python, at the OpenMP runtime — libomp is not fork-safe, and macOS is where
that bites.

### A false lead worth recording

An earlier run failed differently, with
`AttributeError: module 'ray' has no attribute 'is_initialized'`, and the tidy
explanation was that vLLM's editable install leaks its subpackages into the
top-level namespace so `import ray` resolves to `vllm/ray`. That was wrong. The test
script had been written to `/tmp`, a stray `/tmp/ray` directory left by another
project was on `sys.path[0]`, and it shadowed the real module as a namespace
package. Running the identical script from a different directory resolves `ray`
correctly. The lesson is narrow and practical: scratch scripts do not belong in a
shared temp directory.

## F2 — vLLM does run here, in a linux/arm64 container

The macOS-native deadlock in F1 was never resolved; it was routed around. The same
vLLM CPU backend, built for `linux/arm64` and run under Docker, starts and serves
normally — which is itself evidence for the F1 diagnosis, since the only thing that
changed is the OS runtime underneath the same code.

Two more failures on the way there, both worth recording because neither announces
itself as what it is:

**The container build died with `cannot allocate memory`.** vLLM's `Dockerfile.cpu`
compiles with every available core. Docker Desktop here exposes 15 CPUs against
about 8 GB, and fifteen parallel compiles of vLLM's kernels exhaust it. `setup.py`
honours `MAX_JOBS`, but the upstream Dockerfile declares no `ARG` for it, so
`scripts/build_vllm_docker.sh` patches a copy to add one and leaves the vendored
source alone. The patch asserts the stage it targets still exists, so a vLLM version
bump fails loudly rather than quietly producing an unpatched build.

**The image reproduced both dependency failures from F1 exactly.** torchaudio 2.11
against torch 2.8, and transformers 5.16 — the same two open version ranges, resolved
the same wrong way, killing the server at import rather than at install. They are
pinned in `docker/Dockerfile.vllm-pins`, a thin layer on top of the built image so
that adjusting a pin does not invalidate the kernel compile.

The practical lesson is about the shape of these bugs rather than any one of them:
every failure in F1 and F2 surfaced far from its cause. An unpinned transitive
dependency became a `dlopen` symbol error inside a running server. A missing build
dependency became what looked like a vLLM packaging bug. A memory limit became what
looked like a compiler failure. The version constraint is the thing to read first.

## F3 — Interim read on the preference data, recorded before the arena runs

Written at 83 of 445 comparisons judged, deliberately before any Phase 5 number
exists, so that whatever the arena says later cannot be dressed up as having been
expected. Numbers below are from that partial sample; the final figures over all 409
judged comparisons follow in F4, and one of them moved a lot.

**Order-inconsistency is 22.9%.** Nearly a quarter of comparisons flip when the two
responses swap display position. Those are dropped rather than resolved, so they do
not poison training — but the rate is the honest ceiling on this judge. A Phase 5
win-rate inside a few points of 50% would not be distinguishable from this noise, and
should not be reported as if it were.

**A first read of the aggregate scores was misleading, and the correction matters.**
Averaged across every comparison, the two candidate strategies look nearly identical
on correctness (0.44 vs 0.48 out of 3) while differing a lot on total (2.72 vs 1.39).
Read that way it says the preference is driven by style, and DPO is about to learn
tone — the exact failure the rubric's correctness override was written to prevent.

Per-pair, on the pairs that actually become training data, it is the opposite:

| dimension | mean winner−loser gap | favours winner in |
|---|---|---|
| correctness | +0.797 | 75% of pairs |
| conciseness | +0.547 | 59% |
| tone | +0.320 | 52% |
| completeness | +0.102 | 22% |

Correctness is the largest separator and decides three pairs in four. The aggregate
means hid it because on-policy sampling makes the two strategies similar *on average*
while differing per instance — which is what on-policy preference data is supposed to
look like. Comparing strategy means answers a much weaker question than comparing
sides within a pair, and it is the within-pair comparison that describes the gradient.

This analysis is now computed in `summarise()` and printed in the results report,
rather than living in a one-off script, because it is the check on whether the rubric
did its job.

**What is genuinely weak.** Both candidates score 0 on correctness in 20% of usable
pairs, and correctness is identical on both sides in 25%. In that quarter of the data
the gradient really is coming from style alone. That is a property of a 0.5B model
answering policy questions, not of the rubric, and it caps how much correctness signal
DPO can extract here however good the labelling is.

## F4 — Phase 1 final, and a length confound worth naming

Over all 409 judged comparisons rather than the first 83:

* **Order-inconsistency is 15.9%**, not the 22.9% the partial sample suggested. The
  early estimate was pessimistic; the correction is in the honest direction but it is
  a correction either way, and the partial figure should not be quoted.
* **344 usable pairs** from 445 tickets, an 84% yield.
* `grounded` is chosen 221 times to `rushed`'s 123. The label is not predictable from
  the strategy, which is what on-policy preference data should look like — if one
  prompting strategy won every time, DPO would be learning to imitate that prompt.

Which dimension actually decided the labels, per pair:

| dimension | mean winner−loser gap | favours winner in |
|---|---|---|
| correctness | +0.738 | 68.9% |
| conciseness | +0.605 | 67.7% |
| tone | +0.449 | 61.3% |
| completeness | +0.157 | 26.2% |

Correctness leads, but conciseness is close behind, and that matters because of the
next number.

**The confound: chosen responses are 34% shorter than rejected ones** (606 vs 916
characters, ratio 0.66). The `rushed` strategy is verbose by construction — 971
characters against `grounded`'s 547 — and it loses about two thirds of the time. So
"shorter" and "preferred" are correlated in the training data.

The rubric names length as an explicit non-criterion, and that governs how the judge
*scores*. It cannot decorrelate what the two strategies actually produce. A model
trained on these pairs can lower the loss either by being more correct or by being
shorter, and nothing in the objective distinguishes those.

This is why `corr_win_vs_length_delta` exists in the Phase 5 arena, and it is now
load-bearing rather than decorative. If the tuned arm wins mainly where it is shorter
than the baseline, that correlation will show it, and the honest reading of a win
would be "DPO learned brevity", not "DPO learned accuracy".

Also recorded: in 31% of usable pairs the two sides score identically on correctness
and in 26% both score zero. In roughly a third of the data the gradient carries no
correctness signal at all. That is a property of a 0.5B model answering policy
questions, and it caps what this experiment can show however clean the labelling is.

## F5 — Why the training loop was slow, and why the first diagnosis was wrong

Training initially ran at 5.88 s/pair, which put a three-config sweep at roughly six
hours. Three settings took it to 0.70 s/pair, and all three change peak memory per
step rather than work per step:

| batch | chunk | response cap | s/pair |
|---|---|---|---|
| 2 | 256 | 448 | 5.88 |
| 2 | 64 | 256 | 1.17 |
| 1 | 64 | 256 | 0.70 |

Batch 1 with `grad_accum` 16 beats batch 2 with `grad_accum` 8 *per pair*, which is
backwards if you count arithmetic and correct if you count allocations: on unified
memory a step that fits stays on the GPU and a step that does not thrashes swap.

The response cap was **not** taken from that table. Measured against the data,
responses reach 263 tokens, so a 256-token cap truncates 16% of them — and truncating
a response changes its sequence log-prob and therefore the gradient. That is a silent
bias, not a speed/quality trade, so the cap is 320, which truncates nothing and keeps
the speedup.

**The wrong diagnosis.** Before this, left padding and bfloat16 were reported as having
made training *slower* — 16 s/it, then 39-48 s/it. That was wrong. An earlier
micro-benchmark process was still alive and holding MPS memory, and swap had filled to
33 GB of 34 GB; every timing taken in that window was measuring contention. The lesson
is procedural rather than technical: on a machine where the accelerator shares memory
with everything else, a timing number is only meaningful with a verified-quiet machine,
and "did my last experiment actually exit" is part of the measurement.

## F6 — The Phase 1 judge gate, and why raw agreement is the wrong headline

An independent frontier model (`kimi-k3:cloud`) re-labelled 40 of the same
comparisons under the identical rubric, in both display orders:

| metric | value |
|---|---|
| raw agreement | 72.5% |
| Cohen's kappa | 0.586 |
| agreement where both judges committed to a winner | 24/25 = **96.0%** |

The confusion matrix is where the interpretation lives:

```
grounded|grounded 12   rushed|rushed 12   tie|tie 5
tie|grounded       5   tie|rushed     3   grounded|tie 2
rushed|grounded    1
```

Of eleven disagreements, **one** is a direct winner flip. The other ten have a "tie"
on one side, and a tie from the primary judge means it flipped across display orders —
so that comparison was already dropped before training. The two judges essentially
never disagree about which response is better; they disagree about whether the gap is
decisive enough to call.

Those are different failures and only the first threatens the labels, so
`decisive_agreement` is computed and reported next to kappa rather than being folded
into it. Reporting 72.5% alone would understate a judge that is directionally
reliable; reporting 96% alone would hide how often it declines to commit. Both are in
the results.

Against the blueprint's own gate — "fix the rubric if you disagree more than about
10-15%" — raw disagreement is 27.5% and fails it, directional disagreement is 4% and
passes. The rubric is kept, with that reasoning stated rather than the flattering half
quoted.

Kappa is reported rather than raw agreement alone for the usual reason: these labels
are skewed, and a labeller that always picked `grounded` would score high raw
agreement while carrying no information. 0.586 is "moderate" on the Landis-Koch scale,
just short of "substantial".

## F7 — Both implicit rewards fall; the margin grows because the rejected side falls faster

Recorded during the sweep, before the arena runs.

The `lr=2e-6` run looks healthy on every headline metric: training loss 0.715 → 0.486
at its best, eval margin −0.006 → +0.155, eval preference accuracy 0.47 → 0.62. A
margin curve alone would call this a success.

Splitting the margin into its two halves says something different:

| step | loss | r_chosen | r_rejected | margin | acc |
|---|---|---|---|---|---|
| 0 | 0.7153 | **+0.027** | +0.067 | −0.041 | 0.38 |
| 8 | 0.6836 | **−0.033** | −0.057 | +0.024 | 0.62 |
| 16 | 0.6962 | **−0.240** | −0.275 | +0.035 | 0.50 |
| 24 | 0.5831 | **−0.224** | −0.544 | +0.320 | 0.62 |
| 32 | 0.4857 | **−0.116** | −0.644 | +0.528 | 0.81 |
| 40 | 0.6321 | **−0.275** | −0.515 | +0.240 | 0.56 |

`r_chosen` is the implicit reward on the *preferred* response, and it goes **down**,
not up. The model becomes less likely to produce the chosen responses in absolute
terms. The margin grows only because `r_rejected` falls faster.

This is the failure mode the loss module was written to expose — the docstring there
says a run where both rewards march downward while the margin grows is a policy
moving away from the reference, and the margin curve reports that as success. It is a
documented property of DPO rather than a bug in this implementation: the objective
constrains only the *difference* of the two log-ratios, so pushing both down satisfies
it as readily as pulling the chosen one up.

**What it predicts for Phase 5.** A model that has become less likely to emit the
preferred responses may well generate worse text overall while still ranking chosen
above rejected more reliably. Preference accuracy on held-out *pairs* and win-rate on
held-out *tickets* are different quantities, and this is precisely the regime where
they can point in opposite directions. Whatever the arena returns, that is the reading
to check first — which is why this is written down before the arena has run.

Drift stays modest in absolute terms (`kl/chosen` around −2.7 against a limit of 30),
so this is not the runaway-divergence case. It is the quieter version: the policy is
still close to the reference, but it is moving in a direction that lowers the
probability of good and bad responses alike.

## F8 — The A/A null test, and the noise floor it exposes

Before trusting any win-rate, the harness was run with the *same model in both arms* —
two samples from identical weights at temperature 0.7, differing only by seed. The
true win-rate is 50% by construction, so anything the harness reports beyond noise is
the apparatus leaking a signal.

| metric | value |
|---|---|
| wins / losses / ties | 15 / 8 / 7 |
| win-rate, tie-adjusted | 0.617 |
| 95% CI (Wilson) | [0.439, 0.768] |
| binomial p vs 50% | 0.21 |
| order-inconsistency | 23.3% |

**It passes**: 50% sits inside the interval and the deviation is not significant. There
is no detectable position bias surviving the both-orders swap, and no arm-to-slot
correlation.

**But the point estimate is 0.617, from identical weights.** That is the number to
keep in mind when reading the real arena. On 30 tickets, sampling noise alone can
produce what looks like a 12-point advantage. A DPO win-rate in that range, on a
sample that size, would be indistinguishable from nothing happening. The real arena
runs on 149 tickets, which narrows the interval considerably, but the shape of the
lesson survives: the confidence interval is not decoration here, it is the finding.

A secondary observation worth recording: order-inconsistency is **higher** in the A/A
test (23.3%) than in Phase 1 labelling (15.9%). That is the right direction. Two
samples from one model are genuinely near-equivalent, so the judge has less to grip
and flips more often when the order changes. A judge whose inconsistency stayed flat
between "these differ" and "these are identical" would be one whose verdicts were not
tracking response quality at all.

## F9 — The Phase 5 result: DPO learned brevity

**52W / 32L / 65T on 149 held-out tickets, judged blind in both display orders.**

| framing | win-rate | 95% CI | 50% inside? |
|---|---|---|---|
| ties counted as half | 56.7% | 48.7–64.4% | **yes — not significant** |
| ties dropped | 61.9% | 51.2–71.5% | no — significant (p = 0.038) |

The two framings disagree, and which one is quoted decides whether this clears
significance. With 65 of 149 comparisons tied, the conservative reading is the honest
one: a fine-tune that mostly produces ties has not improved much. **The headline is
56.7%, an interval that contains 50%.**

### What actually improved

| dimension | tuned | base | gap | share of total gap |
|---|---|---|---|---|
| conciseness | 1.46 | 1.11 | **+0.349** | **81.7%** |
| correctness | 0.53 | 0.47 | +0.054 | 12.6% |
| completeness | 0.35 | 0.32 | +0.031 | 7.3% |
| tone | 1.14 | 1.15 | −0.007 | −1.6% |

Four fifths of the advantage is conciseness. Correctness — the dimension the rubric
was built to make decisive, and the one that matters for a support agent — moved by
0.054 on a 0-3 scale.

### The three pre-registered predictions all held

Each was written down before this run, in F4, F7 and F8.

**F4, the length confound.** The preference pairs had the chosen side at 0.662x the
length of the rejected side. The tuned model now writes at **0.683x** the baseline's
length. Those ratios matching to within two points is the clearest single piece of
evidence that what DPO extracted from this data was substantially *length*. Wins also
correlate with being shorter (r = −0.278).

**F7, the falling implicit rewards.** The prediction was that preference accuracy on
held-out *pairs* and win-rate on held-out *tickets* could diverge, because `r_chosen`
was decreasing. Pair accuracy rose 0.47 → 0.62, a 15-point gain. Ticket win-rate is
56.7% with 50% inside the interval. They diverged.

**F8, the noise floor.** The A/A null test returned 0.617 from two runs of *identical*
weights. The real result, 56.7%, sits **below** that point estimate. The A/A ran on 30
tickets and the arena on 149, so the intervals differ — but it is a useful reminder of
how little a mid-50s win-rate is worth on samples this size.

### Why order-inconsistency is 43.6% here, against 15.9% in Phase 1

Not a defect. The judge flips exactly where there is nothing to choose between:

| verdicts | n | mean score gap | mean abs length delta |
|---|---|---|---|
| consistent across both orders | 84 | 1.786 | 361 chars |
| flipped when order swapped | 65 | **0.285** | 133 chars |

Phase 1 compared two deliberately different prompting strategies. The arena compares a
model with its own fine-tune, and they are close. A judge that stayed equally decisive
as the arms converged would not be tracking quality at all. Those flips are recorded
as ties rather than resolved, so they widen the interval instead of corrupting the
number.

### Not degeneracy

2 of 149 tuned responses are under 60 characters (1 of 149 for the baseline) and none
are empty. The model became genuinely terser, not broken. That matters for the
reading: this is a real behaviour change that the judge rewards, not a collapse that
happens to score well.

### The honest summary

DPO on 344 judge-labelled preference pairs moved a 0.5B support agent from 3.05 to
3.48 on a 9-point rubric, and roughly four fifths of that came from writing less. The
blueprint named this failure mode in advance — "reward hacking toward short-but-unhelpful
responses is a classic one" — and it is what happened, in a mild form: the responses are
shorter and slightly *more* correct, not shorter and emptier.

The cause is visible in the data rather than mysterious. The `rushed` candidate
strategy was verbose by construction and lost two thirds of the time, so brevity and
preference were correlated in the training pairs before any training ran. The rubric
named length as a non-criterion, which governs how the judge *scores* but cannot
decorrelate what the two strategies *produce*. Fixing this needs a change at the data
level — length-matched candidate strategies, or a length penalty in pair selection —
not a better rubric.

### What would make the correctness result conclusive

Roughly a third of the training pairs carry no correctness signal at all: the two
sides score identically on correctness in 31% and both score zero in 26%. A 0.5B model
answering policy questions is wrong most of the time either way, which caps how much
correctness gradient exists to extract. The realistic paths are a larger base model, a
best-of-n candidate scheme that surfaces occasional correct responses, or many more
pairs — not more epochs on this data.

## F10 — What the samples show, including a case where both models are simply wrong

`compare-samples` writes the first six held-out tickets under greedy decoding. They
are not cherry-picked — they are the first six, deterministically — but they are also
**not representative on length**: three are shorter and three longer, where across all
149 held-out tickets the tuned arm is shorter in 111 (74%). The brevity effect is a
strong tendency, not a rule, and a six-ticket window is too small to show it. Worth
stating, because a reader scanning only the samples would draw the wrong conclusion
about the aggregate.

### T0005: the fine-tune did not fix the error that matters

The ticket is a `wrong_assumption` case. The customer says a support agent told them
deleting and reinstalling the app would fix SYNC-409 without losing local drafts, and
asks for confirmation. The policy in context says the opposite:

> Deleting and reinstalling the app does NOT fix SYNC-409 and loses local drafts.

**Base (235 chars):** "Delete and Reinstall the App … This will ensure you get a new
version without losing any local drafts."

**DPO-tuned (748 chars):** "Delete and Reinstall App: Delete the app and reinstall it.
Check Local Drafts: Ensure you have enough local drafts to avoid losing them."

Both agree with the customer's false premise. Both would cost this customer their
drafts. The tuned model is three times longer here and no more correct — it has
acquired more structure and more hedging steps without acquiring the one fact the
policy states plainly.

This is the +0.054 correctness gap made concrete. The aggregate says correctness
barely moved; this is what "barely moved" looks like on the ticket type the whole
dataset was designed around. A win-rate of 56.7% coexists with the tuned agent giving
advice that destroys a customer's data on exactly the case the policy warns about.

It is also the argument for keeping the escalation gate rule-based and independent of
the resolution model's confidence (D6). Neither of these drafts hedges; both read as
confident. A confidence signal derived from the model would not have caught either.

## F11 — v2 preference data: the length confound is gone

Phases 1-5 re-run with length-matched candidate strategies (see the v2 commit) and a
post-judging balancing step.

| | v1 | v2 |
|---|---|---|
| candidate mean chars, grounded / contrast | 547 / **971** | 557 / **517** |
| length ratio chosen/rejected | **0.662** | **0.932** |
| correctness separation (mean gap) | +0.738 | **+0.806** |
| conciseness separation (mean gap) | +0.605 | **+0.491** |
| order-inconsistency | 15.9% | 20.4% |
| usable pairs | 344 | 290 |

The fix worked where it was aimed. The contrast strategy is no longer verbose by
construction — 517 chars against 971 — and correctness now separates the pairs *more*
than conciseness does, which was the point.

**A distinction the numbers make that the v1 write-up could not.** After matched
generation the ratio was still 0.754, not 1.0: the judge kept preferring the shorter
response *within* a pair even when the strategies produced similar lengths on average.
That residual is not the v1 artifact. In v1 the skew came from strategy design; here it
is the rubric's own conciseness dimension, worth 2 of 9 points, doing exactly what it
was written to do. Concision is a legitimate quality for a support reply.

Balancing then trimmed 61 pairs to bring the ratio to 0.932, inside the target band and
without hitting the 25% drop cap. That trade is deliberate and worth naming: it
discards some genuine signal — those 61 pairs were real preferences — to buy a cleaner
test of whether correctness can be learned when brevity is not a free win. The
unbalanced ratio is reported alongside, so the cost is visible.

**Order-inconsistency rose from 15.9% to 20.4%.** Expected, and in the right direction:
removing the verbosity handicap makes the two strategies closer in quality, so the
judge has less to grip and flips more often. A judge whose consistency did not move
when the arms converged would not be tracking quality.

Also worth recording: 28.5% of usable pairs still have identical correctness on both
sides and 23.4% have both sides at zero. That ceiling is unchanged by the length fix,
because it is a property of a 0.5B model answering policy questions, not of how the
candidates were prompted. If the v2 arena shows correctness still barely moving, that
is the explanation to reach for first — and it is written down before the run.

## F12 — Removing the confound changed the optimisation landscape, not just the metric

The v2 sweep selected `lr=8e-6` — the configuration that overfitted badly in v1. Same
learning rate, same model, same code; only the preference data differs.

| | v1 at 8e-6 | v2 at 8e-6 |
|---|---|---|
| eval loss | 0.6919 → **0.7390 (rose)** | 0.6948 → **0.5140 (fell)** |
| train − eval margin gap | **+1.777** | **−0.088** |
| drift from reference | **17.17** | **2.56** |
| eval preference accuracy | 0.588 | **0.724** |

In v1 this run memorised the training pairs: the loss collapsed to 0.128, the eval loss
went up, and the policy drifted six times as far as the winning config. In v2 the same
setting generalises — the eval margin is *larger* than the train margin, drift is
seven times lower, and the eval loss of 0.5140 is the best of any run across both
versions.

The explanation is the confound. With brevity correlated to preference, a high learning
rate could drive the DPO loss down by learning "shorter is better" — a rule that is
trivial to memorise and does not transfer to held-out tickets. With length decorrelated,
the same learning rate has no shortcut available and has to fit something that
generalises.

This is worth more than the win-rate it produces. It says the confound was not merely
inflating a number at the end of the pipeline; it was changing what gradient descent
found, and a hyperparameter search run on confounded data would have drawn the wrong
conclusion about the learning rate as well as about the model.

The v2 selection is again inside the accuracy noise band (0.724 vs 0.690, SE 0.093 on
29 validation pairs), but unlike v1 every other diagnostic points the same way: lowest
eval loss, largest eval margin, no eval-loss regression, negative train-eval gap. The
rule and the diagnostics agree, so there is no conflict to report this time.

## F13 — A partial re-run silently destroyed a completed result

Process failure rather than a technical one, recorded because it cost real work and
the fix is now in the code.

The completed v2 arena (149 tickets) omitted per-dimension scores from its persisted
outcomes, so the only significance test available was a binomial on win/loss/tie. A
paired test across 149 tickets on the correctness score is far more powerful and is
the test the v2 claim actually needs, so the arena was re-run over the saved responses
to capture them.

That re-run hit the judge's rate limit and lost 184 of 298 calls. Three things then
combined badly:

1. Judge failures are *skipped*, not raised — a deliberate choice, so one bad response
   cannot kill an hour-long run.
2. The arena writes to fixed report paths.
3. The completed 149-ticket result had not been committed yet.

So a 57-ticket partial result overwrote a 149-ticket completed one, and the command
exited 0. Every individual decision was defensible; the combination was not.

**Fixes, both in the code rather than in a resolution to be more careful:**

- The arena refuses to overwrite a larger completed run with a smaller one. It writes
  the partial to `phase5_arena.partial.json` and exits non-zero naming the likely cause.
- Outcomes persist per-dimension scores, so this particular re-run never needs to
  happen again.
- Generated responses are saved under `data/arena_v2/` and `--reuse-responses` re-judges
  them instead of decoding again. Generation is deterministic at temperature 0, so this
  is exact, and it makes a re-judge cost judge calls only.

The generations survived only because they had been copied aside by hand beforehand.
That should not have been the safeguard, and now it is not.

**The narrower lesson**, which generalises past this project: a pipeline stage that
tolerates partial failure needs to be prevented from *publishing* a partial result. The
tolerance and the publication are separate decisions, and conflating them turns
resilience into data loss.

## F14 — The v2 result: removing the confound removed the win

The 149 saved v2 response pairs were re-judged (generation is deterministic at
temperature 0, so this is exact). **60W / 48L / 41T.**

| framing | win-rate | 95% CI | 50% inside? |
|---|---|---|---|
| ties counted as half | 54.0% | 46.0–61.8% | **yes — not significant** |
| ties dropped | 55.6% | 46.2–64.6% | **yes — not significant** |

In v1 the two framings disagreed and the decisive one cleared significance (p = 0.038).
In v2 neither does (p = 0.290). The honest headline moved from "56.7%, and the framing
you pick decides whether it counts" to "54.0%, and it does not count either way".

### Where the v1 advantage went

| | v1 | v2 |
|---|---|---|
| win-rate (ties as half) | 56.7% | **54.0%** |
| correctness gain | +0.054 (12.6% of gap) | **+0.124 (40.3% of gap)** |
| conciseness gain | +0.349 (81.7% of gap) | +0.110 (35.7% of gap) |
| training-pair length ratio | 0.662 | 0.932 |
| tuned length vs baseline | 0.683x | 0.951x |
| order-inconsistency | 43.6% | 27.5% |
| tuned responses under 60 chars | 2 / 149 | 0 / 149 |

The headline got worse and the result got better. Four fifths of v1's advantage was
conciseness; with brevity no longer a free win, the total gap shrinks (+0.427 → +0.308)
but correctness — the dimension the rubric exists to make decisive — more than doubles
and becomes the largest single component. The length ratios are the clearest evidence:
in v1 the tuned model reproduced the training skew almost exactly (0.662 → 0.683); in
v2 both sit near 1.0, so there was no length preference left to learn and the model did
not invent one.

Order-inconsistency also fell from 43.6% to 27.5%. The v1 arena was comparing two
arms that differed mostly in length, which is exactly the axis the judge flips on.

### The paired test, which is the test this claim needed

F13's re-run existed to persist per-dimension scores so a paired test could be run.
Wilcoxon signed-rank on the per-ticket scores, with a paired bootstrap interval:

| dimension | mean diff (tuned − base) | 95% CI | p | pairs used | tied |
|---|---|---|---|---|---|
| correctness | +0.124 | [−0.027, +0.279] | 0.131 | 93 | 56 |
| conciseness | +0.111 | [−0.020, +0.242] | 0.073 | 101 | 48 |
| tone | +0.040 | [−0.067, +0.151] | 0.616 | 79 | 70 |
| completeness | +0.034 | [−0.060, +0.131] | 0.751 | 68 | 81 |
| **total** | **+0.309** | **[−0.020, +0.641]** | **0.150** | 130 | 19 |

Every dimension moves in the tuned model's favour and not one of them clears 0.05.
**This is a stronger negative result than the binomial alone.** The paired test uses
the per-ticket magnitudes and cancels ticket difficulty, so it can detect effects the
win/loss/tie reduction cannot — it had strictly more to work with and still found
nothing significant. A non-significant binomial can mean the test was too blunt; a
non-significant paired test on the same data means the effect is genuinely inside the
noise at this sample size.

### The honest reading

DPO moved a 0.5B model in the right direction on all four rubric dimensions, and 149
held-out tickets are not enough to prove any of it. F8's A/A null test is the relevant
yardstick: identical weights produced a 61.7% point estimate on 30 tickets. Against
that noise floor, 54.0% on 149 is not a result to claim.

Two limitations carry most of the blame and both were named in the blueprint before
any of this ran: the model is 0.5B, and there are 290 preference pairs. Neither is a
surprise finding, which is the point — the experiment was set up so that a null result
would be legible as a null result rather than something to explain away.

**What would move it:** more preference data is the obvious first lever, since 290
pairs after order-inconsistency filtering and length balancing is thin for DPO. A
larger base model would likely show a cleaner effect, at the cost of the "small enough
to fine-tune and serve on a laptop" property the rest of the project is built around.

## F15 — The guard from F13 only protected against the failure that had already happened

F13 added a check that refuses to overwrite a larger completed run with a smaller one.
It compares the new run against whatever is already on disk — which worked exactly
once, and then stopped protecting anything, because what was on disk was now the
57-ticket partial. Any re-run that lost calls but still beat 57 would have published
silently, which is the same failure with a different number on it.

The invariant that actually matters is not "bigger than last time". It is **judged
versus attempted**: a run that lost judge calls is incomplete regardless of what it is
being compared to. That is now the check, `--allow-partial` is the explicit opt-out,
and `attempted` / `judge_failures` are persisted into the report so completeness
travels with the number instead of having to be inferred from `n`. The generated
RESULTS.md prints a warning banner above any headline computed from an incomplete run.

The generalisable half: **a guard written from a post-mortem tends to encode the
specific sequence that occurred rather than the property that was violated.** F13's
lesson was stated correctly — tolerating partial failure and publishing a partial
result are separate decisions — and the code still checked the wrong thing, because
"smaller than the previous run" was what the incident looked like from the outside.

A second instance of the same shape, found while regenerating the report: the
`degeneracy_check` and `inconsistency_diagnosis` blocks quoted in v1's write-up were
present only in v1's `phase5_arena.json`. Nothing in `src/` produced them — they had
been computed out-of-band and pasted in, so the v2 run could not reproduce them and
the report silently dropped both sections. They are now computed in `summarise_arena`,
verified by recomputing v1's outcomes and reproducing its published values exactly.
A number that a write-up depends on has to come from the pipeline that generated it,
or it is a screenshot.
