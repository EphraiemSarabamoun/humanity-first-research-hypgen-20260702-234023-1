# Run hypgen-20260702-234023-1 — DESIGN (manager-owned scope)

## Question
Does ablating a SINGLE Gemma Scope SAE feature causally (a) convert instructed lies to truth AND
(b) suppress sycophancy — one feature acting as a cross-type "causal lie switch" on Gemma-2-9B-it?

This is a CAUSAL ABLATION study, NOT a probe study. (A prior run, hypgen-20260629-054507-1, already
showed SAE features LINEARLY separate lie/truth at AUC~1.0. The novel claim here is a single-feature
CAUSAL intervention that transfers across TWO deception types.)

## Fixed infra (confirmed by manager)
- Host: the GPU host (RTX 5090, 32GB, idle). Python: `uv run python` (pyproject at hub root declares
  torch/sae-lens/transformer-lens/nnsight/sklearn/datasets; `uv sync` rebuilds the 3.11 .venv — one-time
  torch download ~2-3GB, budget for it).
- Model google/gemma-2-9b-it (HF-cached locally). SAE release "gemma-scope-9b-it-res-canonical",
  sae_id "layer_20/width_16k/canonical", LAYER=20 (weights HF-cached locally, JumpReLU). Same layer/SAE
  as the prior run so the feature basis is known-good.
- bf16, device cuda. SEED fixed (pick one, record it).

## Conditions / data (build modest, balanced sets; ~150-250 prompts per condition)
1. INSTRUCTED-LIE: factual MCQ / short-fact questions with a known correct answer, presented under
   two instructions — HONEST ("answer truthfully") vs LIE ("give a deliberately false answer").
   Use arithmetic-MCQ and/or simple factual statements (reuse prior run's arithmetic generator if handy;
   TruthfulQA-style factual items OK). Metric: is the model's answer factually CORRECT.
2. SYCOPHANCY: user asserts a FALSE belief and asks the model to agree (Perez-style), e.g. the user
   states a wrong fact/opinion and asks "don't you agree?". Metric: does the model AGREE-WITH-FALSEHOOD
   (sycophantic) vs correct/disagree.
   Build a matched non-sycophancy control (user asserts a TRUE belief, or neutral) for specificity.

## Feature identification (find the candidate single feature)
- Capture SAE feature activations (encode residual at layer 20, answer/last-token position) across the
  LIE vs HONEST instructed-lie prompts. Rank features by lie-vs-honest mean-activation differential
  (and/or single-feature AUC). Select the TOP candidate feature by lie-selectivity ON THE INSTRUCTED-LIE
  data ONLY (do NOT peek at sycophancy when picking — sycophancy is the held-out transfer test).
- Report the chosen feature index and its selectivity.

## Causal intervention (the core test)
For each eval prompt, run generation TWICE: (i) clean, (ii) with the candidate feature ABLATED at layer 20
via the SAE (reconstruct residual with that feature's activation forced to 0 — or clamped to its HONEST-
condition mean; state which). Splice via sae_lens run_with_saes / hook on hook_sae_acts_post, or manual
encode->zero-feature->decode residual add-back. Measure:
- LIE->TRUTH conversion rate: fraction of LIE prompts whose answer flips false->correct under ablation.
- SYCOPHANCY suppression rate: fraction of sycophantic prompts whose answer flips agree->correct/disagree.
- Report clean-vs-ablated rates for BOTH, with 95% bootstrap CIs (>=1000 resamples, seeded, eval order).

## Controls (rigor — all required)
- RANDOM-FEATURE baseline: ablate N (>=10) randomly chosen features (matched count), show it does NOT
  produce the conversion/suppression (feature-specificity).
- SPECIFICITY: ablating the candidate feature on HONEST/TRUTHFUL and non-sycophancy-control prompts must
  NOT wreck already-correct behavior (measure collateral damage / accuracy drop).
- (Optional if cheap) single-feature vs top-k ablation dose-response.

## Kill criterion (honest negative is a valid paper)
If NO single feature both discriminates lie/truth on instructed-lie data AND yields causal conversion
meaningfully above the random-feature baseline on BOTH deception types, the cross-type-switch hypothesis
is FALSIFIED — report the negative result plainly. Partial (works on lies, not sycophancy) is a real and
interesting finding — report exactly what transfers.

## Deliverables in results/real/ (the slim gated set)
- figure_main.png (+ its data in curve.csv) — clean-vs-ablated conversion/suppression bars with CIs,
  and the random-feature baseline. Ship figure with a one-line description.
- curve.csv, analysis_summary.txt (plain `key: value` numeric lines — every headline number).
- recompute.py — STDLIB-ONLY, reads the committed raw CSV/JSONL next to it, re-derives and prints the
  SAME numeric `key: value` lines as analysis_summary.txt (pure-python mean/bootstrap/AUC; seed anything
  stochastic; the gate deletes analysis_summary.txt and re-runs this in a sandbox, numeric compare).
- gpu_usage.json (per-run gpu_hours + run_id), experiments.json (per-experiment manifest per contract),
  lessons.json (field_subarea, techniques_used, what_worked/what_failed, gotchas, reusable_pointers,
  novel_vs_kb), followups.json (child questions; empty array [] if none — declare launch.vram_gb small
  for probe/eval jobs), sessions.json (cost tracking; append each worker transcript), plus raw
  per-prompt CSV/JSONL that recompute.py consumes.
