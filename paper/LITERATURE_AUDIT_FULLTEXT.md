# Full-text Literature Audit — L0–L3 selection-protocol levels (round 5)

Levels (reviewer 10-day plan):
- L0: oracle/gold-included reported ONLY as a separated upper bound/ceiling.
- L1: retriever comparison AND an oracle row coexist, but no joint selection/conclusion uses the oracle.
- L2: gold-included results are used in a cross-cutting argument (bias gap, correlation, bottleneck claim), not merely a ceiling.
- L3: authors explicitly select/choose a retriever or top-k based on gold-included scores.

Decision gate: >=1 L3 OR >=2 L2 -> Route A (reproduce natural vs gold-forced ranking in a published setting); else Route B.

| # | Paper | Level | Evidence (verbatim / location) | Candidate construction | Author selection conclusion |
|---|---|---|---|---|---|
| 1 | IC-DST 2203.08568 | L1 | §2.3 "We find SBERT leads to the best result; therefore, all IC-DST results reported here use SBERT"; Table 4 oracle row "assumes prior knowledge of the gold test instance dialogue state" | natural retrievers + separate F1-oracle | selects SBERT via NATURAL JGA; oracle only upper bound |
| 2 | Maekawa 2402.13492 | L2 | §4.3 "agreement ratios between RALM performance and passage accuracy are 85.5%,82.4%,88.5%,88.4%,88.7%, and 93.1% for BM25, Contriever, GTR-large, GTR-xl, BGE, and Oracle" | Oracle always retrieves correct passage, included in same correlation analysis | uses Oracle inside cross-cutting retrieval-error argument |
| 16 | CrossSession 2608.27945 | L1[p] | oracle = K random same-intent siblings beside retriever comparison (snippet) | oracle condition + comparison | not full-text confirmed |
| 21 | T2-RAGBench 2506.12071 | L1 | §5.2 Oracle Context row; "all SOTA models still struggle to match ... Oracle Context"; method rankings use natural NM/MRR | Oracle Context ceiling + method table | method conclusions natural; oracle ceiling |
| 24 | AllLanguages 2604.20199 | L2 | Table 1 "comparison ... of vanilla reranking and oracle evidence estimating"; per-language Oracle−BGE/Qwen3 gap used to argue language bias; bold best among non-upper-limit | oracle evidence estimating beside rerankers | bias argument uses oracle−natural gap (cross-cutting) |
| 25 | ConvMemory 2606.10842 | L1[p] | oracle_top10_guard "true ceiling" beside learned reranker arms (snippet) | ceiling + comparison | not full-text confirmed |
| 26 | ContextSelection 2603.21193 | L1[p] | oracle gold paragraph = upper bound beside retriever+reranker configs (snippet) | ceiling + comparison | not full-text confirmed |
| 27 | EPR 2112.08633 | L2 | §4.4 "EPR outperforms BM25-Oracle on MTop and SMCalFlow ... illustrating that the signal ... goes beyond surface text similarity"; BM25-Oracle scores with GOLD output | BM25/LM-Oracle upper bounds + comparison | cross-cutting claim benchmarked against gold-included oracle |
| 29 | ICR2 | L1[p] | Oracle RAG row beside SFT/RAG methods (snippet) | ceiling + comparison | not full-text confirmed |
| 30 | CanSmallLMs 2603.11513 | L2 | abstract "even with oracle retrieval, models <=7B fail ... 85–100%"; "any retrieval—including oracle—destroys 42–100% of previously correct parametric answers"; conclusion "RAG bottleneck is context utilization, not retrieval quality" | oracle rank-1 gold passage + BM25/Dense/Hybrid | utilization-bottleneck conclusion derived from oracle failures |
| 31 | BERGEN | L1[p] | oracle passages beside BM25/RetroMAE/SPLADE+DeBERTa (snippet) | ceiling + comparison | not full-text confirmed |
| 32 | GigitAI 2026.semeval-1.389 | L1[p] | Task B oracle passages vs Task C system retrieval (snippet) | oracle + comparison | not full-text confirmed |
| 33 | IsRelevancePropagated 2502.15025 | L1[p] | Rel(Oracle) upper bound beside BM25/MonoT5 (snippet) | ceiling + comparison | not full-text confirmed |
| 34 | FactFetchReason 2409.12941 | L1[p] | Oracle Prompt = upper bound of perfect retrieval beside BM25-R (snippet) | ceiling + comparison | not full-text confirmed |
| 35 | BuildBench oHEaIwPv9s | L1[p] | Perfect Retrieval ablation = upper bound beside RAG/LLM-retriever (snippet) | ceiling + comparison | not full-text confirmed |

[p] = provisional L1 from snippet; full-text pending. Confirmed full-text: 1,2,21,24,27,30.

## Counts and gate
Confirmed L2 = 4 (rows 2,24,27,30); L3 = 0; L1 = 2 confirmed + 9 provisional.
Gate: >=2 L2 satisfied -> **Route A** eligible. No audited paper selects a retriever by gold-forced scores alone (L3=0), so the paper's claim remains a prospective protocol stress test, now backed by concrete L2 cases where gold-included results already enter cross-cutting arguments.

## Route A plan (next scheduled step)
Primary target: Maekawa WiTQA (arXiv:2402.13492, public code+data) — reproduce per-retriever natural vs gold-forced ranking; secondary EPR (public code). Three-column deliverable: Prior setting / Gold-forced choice / End-to-end choice-regret; distinguish "original authors already mis-selected" vs "we find a latent inversion in their setting". If reproduction yields no inversion and Route B adds nothing, stop rule applies: submit safe-3.5.

## New mechanistic result this round (same family)
pairwise_condition_report.json: F=E+U (U=(1-C)F_unc), identity max err 5.9e-8; inversion iff uncovered-inflation差 outweighs end-to-end差; condition holds 112/112 pairs; 85–89/112 inversions per seed. Example jv-ID bge-m3 vs e5-base-v2: dE=+29.73pp, dU=-41.80pp, margin=+12.07pp -> inversion, regret 29.73pp. Appendix full C/F_cov/F_unc/U/E table included.