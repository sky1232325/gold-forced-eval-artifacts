# Literature Audit — gold-included / oracle candidate evaluation (expanded, categorized)

Protocol: for each paper that compares retrievers/rerankers or reports retrieval-augmented classification, record how the candidate set is constructed:
- (a) gold-included/oracle reported ONLY as a labeled upper bound / ceiling;
- (b) gold-included candidates used to COMPARE or SELECT retrievers/rerankers or top-k (not labeled oracle);
- (c) both (retriever comparison AND an oracle upper-bound row).
Papers whose inference candidates are natural (no gold forcing) are excluded. Snippet-level evidence; full-text confirmation pending for rows marked [u].

| # | Paper (ID) | Task | Candidate construction | Cat |
|---|---|---|---|---|
| 1 | IC-DST, arXiv:2203.08568 | DST/SLU | Table 3/4 compares BM25/SBERT/Ours AND an Oracle row assuming the gold test instance | c |
| 2 | Retrieval Helps or Hurts (Maekawa et al.), arXiv:2402.13492 | RAG | compares BM25/Contriever/BGE against Oracle passages | c |
| 3 | LameR (Shen et al.), 2024.findings-acl.943 / arXiv:2304.14233 | retrieval | LameR-oracle = gold query–doc demos, labeled upper bound | a |
| 4 | TART/BERRI, arXiv:2211.09260 | retrieval | oracle closed setup | a |
| 5 | EncouRAGe, 2026.rag4reports-1.5 | RAG | Oracle-Context setting | a |
| 6 | Drowning in Documents, arXiv:2411.11767 | reranking | oracle reranker always selects gold; labeled upper bound | a |
| 7 | What Makes Good ICD for Code, arXiv:2304.07575 | code ICL | Oracle "regarded as an upper bound" (explicit) | a |
| 8 | In-Context Exemplars as Clues, arXiv:2311.03498 | ICL | oracle exemplars assume ground truth | a |
| 9 | Confidence-Aware Ranker Ensembles, 2026.findings-acl.1750 | knowledge editing | "report the oracle upper bound" | a |
| 10 | FactReranker, arXiv:2303.08335 | reranking | Oracle comparison (upper bound) | a |
| 11 | Decomposing Retrieval Failures (Financial), arXiv:2602.17981 | RAG | oracle doc/page conditions | a |
| 12 | ViDoRe V3, arXiv:2601.08620 | RAG | oracle pipeline = upper bound | a |
| 13 | MIRAGE, 2025.naacl-findings.157 | RAG | Oracle-Context setting | a |
| 14 | Comprehensive Comparison RAG ConvQA, arXiv:2602.09552 | RAG | Oracle-Context = ceiling | a |
| 15 | hoBIT, arXiv:2608.26604 | chatbot RAG | Oracle profile setting | a |
| 16 | Cross-Session Decomposition Attacks, arXiv:2608.27945 | retrieval defense | Oracle = K random same-intent siblings, used as a condition beside retriever comparison | c |
| 17 | REIC, **2025.emnlp-industry.74** | intent | training candidates cleaned/gold; INFERENCE candidates noisy | excluded (natural at inference) |
| 18 | CED-ICL, arXiv:2305.14726 | ICL demo selection | [u] snippet insufficient | u |
| 19 | Ambiguity-Aware ICL, arXiv:2309.07900 | ICL | natural demonstrations | excluded |
| 20 | Expand Rerank Retrieve, arXiv:2305.17080 | QA | natural retrieval | excluded |

Counts (n=20 audited; 16 classifiable): **(a)=13, (c)=3, (b)=0 confirmed**, excluded=3, uncertain=1.

## Implication for the paper's claim (honest)
Gold-included/oracle candidate evaluation is COMMON (13/16), but it is almost always a **labeled upper bound**, not a selection criterion; we found **no confirmed (b)** in this sample. Therefore the §1 claim must NOT be "X papers select retrievers by gold-forced scores." Use the fallback framing:

> "Gold-included (oracle) candidate diagnostics are widespread — in a targeted audit of 20 recent retrieval-augmented papers, 13 report oracle/gold-included upper bounds and 3 compare retrievers alongside an oracle row. These diagnostics are usually presented as ceilings, yet the same gold-included shortlists are what a practitioner obtains when they force the gold label into the candidate set to compare retrievers or choose top-k. We quantify what happens when such shortlists are used for selection: the resulting ranking can invert end-to-end deployment, and the inversion scales with coverage asymmetry."

REIC is NOT a gold-forced-inference anchor (inference noisy); cite it only as a retrieval-augmented intent system, ID unified to **2025.emnlp-industry.74**.

## Extending to 30–50
Seed list above + search strings: ("oracle context" RAG), ("gold" reranker upper bound), (ICL "oracle" demonstration), (intent/SLU retrieval "gold" candidates). For each new paper read the evaluation section and assign a/b/c; only count (b) when gold-inclusion is used for comparison/selection without an oracle label. Report final counts and keep §1 matched to (b).

## Expansion round 3 (2026-11-28, n=40)
| # | Paper (ID) | Task | Candidate construction | Cat |
|---|---|---|---|---|
| 21 | T2-RAGBench, arXiv:2506.12071 | RAG | Oracle Context ceiling row beside Base-RAG/Hybrid/Reranker/HyDE comparison | c |
| 22 | CompactDS / Frustratingly Simple Retrieval, arXiv:2507.01297 (ICLR 2026) | RAG | Oracle Reranking explicitly "upper-bound performance" | a |
| 23 | RECOMP, arXiv:2310.04408 | RAG compression | extractive/abstractive oracle = "performance upper bound" | a |
| 24 | All Languages Matter, arXiv:2604.20199 | multilingual RAG | Oracle Evidence Estimating upper limit beside BGE/Qwen3 reranker comparison | c |
| 25 | ConvMemory v2, arXiv:2606.10842 | conversational memory | oracle_top10_guard "true ceiling" beside learned reranker arms | c |
| 26 | Context Selection for Hypothesis/Evidence Extraction, arXiv:2603.21193 | scientific IE | oracle gold paragraph = upper bound beside retriever+reranker configs | c |
| 27 | EPR, arXiv:2112.08633 | ICL prompt retrieval | BM25-ORACLE / LM-ORACLE labeled upper bounds beside retriever comparison | c |
| 28 | CED-ICL, arXiv:2305.14726 (resolves row 18 [u]) | ICL demo selection | oracle = ideal selector, "true oracle performance" upper bound | a |
| 29 | ICR² (Eliciting In-context Retrieval and Reasoning) | long-context RAG | Oracle RAG row beside SFT/RAG methods | c |
| 30 | Can Small LMs Use What They Retrieve, arXiv:2603.11513 | RAG | Oracle gold-answer passage at rank 1 beside BM25/Dense/Hybrid | c |
| 31 | BERGEN | RAG benchmark | oracle passages beside BM25/RetroMAE/SPLADE+DeBERTa comparison | c |
| 32 | GigitAI SemEval-2026 Task 8, 2026.semeval-1.389 | conv RAG | Task B oracle passages vs Task C system retrieval | c |
| 33 | Is Relevance Propagated from Retriever to Generator, arXiv:2502.15025 | RAG | Rel(Oracle) upper bound beside BM25/MonoT5 | c |
| 34 | Fact, Fetch, and Reason, arXiv:2409.12941 | RAG | Oracle Prompt = upper bound of perfect retrieval beside BM25-R | c |
| 35 | Build-Bench / OSS-BUILD-AGENT, OpenReview oHEaIwPv9s | code agents | Perfect Retrieval ablation = upper bound beside RAG/LLM-retriever | c |
| 36 | CoverICL, 2024.emnlp-main.1185 | ICL annotation | "oracle" = human annotators, not gold-forced candidates | excluded |
| 37 | Few-shot Intent Classification with Retrieved Examples | intent | tgt-domain support = upper bound, not gold-included shortlist | excluded |
| 38 | RAG for Domain-specific QA, arXiv:2404.14760 | RAG | natural retrieval evaluation (nDCG, human-verified) | excluded |
| 39 | RetrievalQA, 2024.findings-acl.415 | adaptive RAG | natural adaptive retrieval | excluded |
| 40 | Self-retrieval / Retrieval-Pretrained Transformer, 2024.tacl-1.66 | LM | natural self-retrieval | excluded |

**Final counts (n=40 audited; 31 classifiable): (a)=16, (c)=15, (b)=0 confirmed; excluded=9.** Row 18 resolved to (a).

## Repositioning (round 3, mandatory)
Because (b)=0 even at n=40, the paper is repositioned as a **measurement-protocol stress test**, not a claim of documented widespread misuse:
- Title/abstract/§1/contributions: gold-forced selection is a *protocol choice we stress-test*; the audit establishes that gold-included diagnostics are common (32/40 report them) but almost always labeled ceilings; the risk is *prospective* (a practitioner who repurposes the diagnostic for selection), not documented prevalence.
- Remove "widespread evaluation trap" phrasing; keep "when such shortlists are used for selection, the ranking can invert".
- §6/Limitations: state explicitly that no audited paper was confirmed to select retrievers by gold-forced scores alone; the contribution is quantifying the consequence of that protocol choice and the coverage-asymmetry boundary, plus a recommendation to report C and E alongside F.