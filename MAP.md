# Script → Report → Paper artifact map

Figure numbering follows `paper/main.tex`: Fig 1 = teaser, Fig 2 = causal, Fig 3 = regret.
Table numbering: T1 raw, T2 winners, T3 causal-seeds, T4 advantage, T5 classifier×k, T6 native-cov, T7 per-locale; appendix T8 audit, T9 per-seed main, T10 MTOP-cov.

| Script | Report / output | Paper artifact |
|---|---|---|
| scripts/train_classifier.py | outputs_v12/scores_*.npz; outputs/train/training_manifest.json | §4 classifiers; all score-based tables |
| scripts/probeB2_high_stakes.py, probeB2_confirm_test.py | reports/probeB2/confirm_test_report.json | §5.1; T1 (MASSIVE test), T4 |
| scripts/compute_extras.py | reports/gen/table2.json; reports/gen/native_multi_detail.json | T1 raw C/F/E; §5.6 native divergence cost |
| scripts/confirm_heldout_seeds.py | reports/v21/heldout_confirm_report.json | §5.1 held-out; T4; T9 |
| scripts/generalize_classifiers.py | reports/gen/classifier_generalization.json | §5.3/5.4; T5 |
| scripts/generalize_languages.py | reports/gen/language_generalization.json | §5.4 +4 locales; T4 |
| scripts/mtop_experiment.py, mtop_recheck.py, postprocess_mtop.py | reports/mtop/mtop_report.json, mtop_recheck.json | §5.2 MTOP dose-response; T4; T10 |
| scripts/mtop_native.py | reports/mtop/mtop_native_report.json | §5.6 MTOP native |
| scripts/mechanism_distractor.py | reports/mechanism/distractor_report.json | §5.2 direct measurement |
| scripts/mechanism_full.py (cache+analyze) | reports/mechanism/decomposition_report.json, swap2x2_report.json | §5.2 covered/uncovered decomposition; natural 2×2 swap |
| scripts/retrain_causal.py, causal_expand.py | reports/causal/causal_report.json, causal_expand_report.json | Fig 2; T3 |
| scripts/native_and_stats.py, stats_only.py | reports/native/native_index_report.json; reports/stats/hierarchical_report.json | §5.6 native; T6; hierarchical CI |
| scripts/regret_pool.py | reports/pool/regret_report.json, regret_points.json | Fig 3; T7 |
| scripts/mechanism_full.py (analyze) | reports/pool/regret_independence_report.json | §5.5 LOO + unique sub-pools + MTOP out-of-sample |
| scripts/mitigation_analysis.py | reports/mitigation/mitigation_report.json | §5.5 C·F |
| scripts/llm_classifier.py, debug_llm.py | reports/llm/llm_report.json | §5.6 classifier competence |
| scripts/make_figures.py | paper/figures/fig1_regret.*, fig2_causal.* | Fig 2, Fig 3 |
| paper/make_teaser.py | paper/figures/fig0_teaser.pdf | Fig 1 |