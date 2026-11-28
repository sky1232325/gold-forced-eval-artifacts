# Anonymous reproducibility package

Companion code and results for "Coverage Asymmetry Makes Gold-Forced Evaluation Misrank Retrievers in Low-Resource Intent Classification". Author identity removed for review.

## Contents
- `scripts/`: all experiment and analysis scripts (Route B confirmation, held-out seeds, classifier/language generalization, MTOP, mechanism, mitigation, LLM boundary, causal intervention + 3x3x5 expansion, native-index control + qualified subsets, hierarchical bootstrap v3, realistic-pool regret, figures).
- `reports/`: JSON results per experiment (see subfolders v12, v21, gen, probeB2, mtop, mechanism, mitigation, llm, causal, native, stats, pool).
- `config/protocol_v1.2.yaml`: locked protocol (retrievers, revisions, splits, gates).
- `figures/`: vector Figure 1 (regret dual curve) and Figure 2 (causal 5-level), PDF+SVG.
- `references.bib`: bibliography (REIC from ACL Anthology; full author lists verified from ACL Anthology / arXiv).
- `SHA256SUMS.txt`: checksums of every file in this package.

## Environment
Python 3.13; torch 2.6.0+cu124; transformers 5.24.1; CUDA 12.4; single RTX 4060 Laptop (8 GB). Model weights obtained via ModelScope mirror (revisions differ from upstream HF commits; disclosed). Datasets: MASSIVE (AmazonScience/massive, locked revision) and MTOP (official release).

## Protocol
Validation selects winners; test touched once. Seeds 42-46 primary, 47-51 held-out (re-trained). Candidate lists store full top-8 ranking sliced per k (k in {2,4,8}). Cluster bootstrap over cross-lingual parallel utterance IDs (10,000 draws). Main interval = paired cluster bootstrap; hierarchical v3 resamples the cluster set once per replicate, shared across seeds.

## Reproduction order
1. `confirm_test` / `heldout_confirm` (primary + held-out). 2. `classifier_generalization`, `language_generalization`. 3. `mtop_experiment`, `mtop_recheck`, `mtop_native`. 4. `mechanism_distractor`, `retrain_causal`, `causal_expand`. 5. `native_and_stats` (v2/v3), `stats_only`. 6. `regret_pool`. 7. `make_figures`.
Score matrices (`outputs_v12/scores_*.npz`) are retained so causal/native/regret analyses run without retraining.

## Known fixes disclosed
k-truncation bug (retrieve now stores top-8); native per-locale subset bug; val-select/test-eval bug; hierarchical cluster-resample bug (v3). All numbers re-confirmed after fixes.
