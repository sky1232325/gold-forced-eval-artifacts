# Anonymous reproducibility package

Companion code and results for "Coverage Asymmetry Makes Gold-Forced Evaluation Misrank Retrievers in Low-Resource Intent Classification" (ARR/ACL 2027, under review). Author identity removed for review.

## Contents
- `src/`: library (data loading/dedup, retrievers, metrics incl. gold injection, stats, classifier training).
- `scripts/`: experiment + analysis entry points (see `MAP.md` for script → report → paper table/figure).
- `config/protocol_v1.2.yaml`: locked protocol (retrievers + revisions, splits, gates, stats). `config/training.yaml`: classifier hyperparameters.
- `reports/`: JSON results per experiment (v12, v21, probeB2, mtop, mechanism, mitigation, llm, causal, native, stats, pool, gen).
- `paper/LITERATURE_AUDIT.md`: 40-paper audit (a/b/c counts) behind §6 and Appendix A.
- `paper/`: compileable LaTeX (`main.tex`, `acl.sty`, `acl_natbib.bst`, `references.bib`, `main.pdf`) + `figures/` (Fig 1 teaser, Fig 2 causal, Fig 3 regret; PDF+SVG) + `make_teaser.py`.
- `outputs/model_paths.json`: repo → local ModelScope snapshot mapping (relative to `$MODEL_ROOT`).
- `SHA256SUMS.txt`: checksums of every tracked file (LF-normalized; see Verification).
- `MAP.md`, `LICENSE`, `requirements.txt`.

## Environment
Python 3.13; torch 2.6.0+cu124; transformers 5.24.1; CUDA 12.4; single RTX 4060 Laptop (8 GB). See `requirements.txt`. Model weights via ModelScope mirror (revisions differ from upstream HF commits; disclosed in paper §4).

## Data & weights (not redistributed)
- Score matrices and canonical splits ARE provided as GitHub Release assets (tag `v1.0-artifacts`): `scores_massive.zip` (135 `outputs_v12/scores_*.npz`), `scores_mtop.zip` (55 MTOP `scores_*.npz`), `canonical_splits.zip` (`outputs_probeB2/canonical_split/*.jsonl`, includes `source_id`). With these, all classifier-side analyses (causal, native, regret, mitigation, tables) run **without retraining**.
- Retriever candidate top-8 lists are NOT bundled; they are regenerated deterministically by `src/retrievers.py` at the locked revisions in `protocol_v1.2.yaml` (requires the model weights below).
- Model weights: download via ModelScope into `$MODEL_ROOT` (default `<repo>/models`) using the directory names in `outputs/model_paths.json`; or point `MODEL_ROOT` at an existing snapshot root.
- Datasets: MASSIVE (CC BY 4.0) and MTOP (official release license) obtained from official sources; canonical splits here are the deduped subsets used.

## Quickstart
```
pip install -r requirements.txt
# unpack Release assets into the repo root:
#   scores_massive.zip -> outputs_v12/ ; scores_mtop.zip -> outputs/mtop_outputs/ ; canonical_splits.zip -> outputs_probeB2/canonical_split/
export MODEL_ROOT=/path/to/models   # optional
python scripts/compute_extras.py    # Table 1 raw + native divergence cost
python scripts/regret_pool.py       # Fig 3 / Table 7
```
To retrain classifiers instead of using provided scores: `python scripts/train_classifier.py --all` (3 systems × 5 seeds; hyperparameters in `config/training.yaml`).

## Protocol
Validation selects winners; test touched once. Seeds 42-46 primary, 47-51 held-out (re-trained). Candidate lists store full top-8 ranking sliced per k (k in {2,4,8}). Cluster bootstrap over cross-lingual parallel utterance IDs (10,000 draws). Main interval = paired cluster bootstrap; hierarchical v3 resamples the cluster set once per replicate, shared across seeds.

## Reproduction order (matches paper; see MAP.md)
1. `train_classifier.py` (or unpack provided scores) → `outputs_v12/scores_*.npz`
2. `probeB2_confirm_test.py` → §5.1, T1/T4
3. `confirm_heldout_seeds.py` → held-out replication
4. `mechanism_distractor.py`, `causal_expand.py`, `mechanism_full.py` (`cache` then `analyze`) → §5.2 (covered/uncovered decomposition + natural-candidate 2×2 swap), Fig 2, T3
5. `generalize_classifiers.py`, `generalize_languages.py`, `mtop_experiment.py` → §5.3–5.4, T5
6. `mitigation_analysis.py` → §5.5
7. `native_and_stats.py`, `stats_only.py`, `mtop_native.py`, `compute_extras.py` → §5.6, T6
8. `regret_pool.py` + `mechanism_full.py analyze` → Fig 3, T7, §5.5 independence (leave-one-retriever-out, unique sub-pools, MTOP out-of-sample)
9. `llm_classifier.py` → competence boundary
10. `make_figures.py`, `paper/make_teaser.py` → figures; `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`

## Verification
`sha256sum -c SHA256SUMS.txt` passes on Linux/macOS. Text files are LF-normalized via `.gitattributes` (`* text=auto eol=lf`); checksums were computed on the LF content. If your checkout converts line endings, re-normalize (`git add --renormalize .`) before verifying.

## Known fixes disclosed
k-truncation bug (retrieve now stores top-8); native per-locale subset bug; val-select/test-eval bug; hierarchical cluster-resample bug (v3). All numbers re-confirmed after fixes.

## Licenses
Code Apache-2.0; reports/figures/docs CC BY 4.0 (see `LICENSE`). MASSIVE CC BY 4.0; MTOP per official release; model weights per upstream licenses.