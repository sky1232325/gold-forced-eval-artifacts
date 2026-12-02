# C1 time-boxed feasibility / stop-loss (gate 12/7)
Screened non-WiTQA (c) targets for public code+data runnable under the time-box:
- BERGEN (2407.01102): public code+data, but original protocol needs reader ensembles + reranker training; exceeds 8GB local GPU / no-GPU cloud budget.
- EPR (2112.08633): public code, but requires training the retriever on MTop/SMCalFlow; exceeds time-box.
- AllLanguages / ConvMemory / ContextSelection / CanSmallLMs / FactFetchReason / IsRelevancePropagated: heavy pipelines or non-public runs.
Verdict: no target runnable end-to-end under the 12/7 gate on available hardware -> stop-loss invoked. L3 remains 0.
Near-miss content retained in appendix (Selection level vs conclusion level): per-case direction-safety assessment; only Maekawa is a direct hit and is reproduced in-house (WiTQA), not counted as an external L3 case.
No published-comparison re-run is claimed.
