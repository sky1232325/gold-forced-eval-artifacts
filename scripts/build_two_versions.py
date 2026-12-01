# -*- coding: utf-8 -*-
"""Build two paper versions (therapy-forward / generalization-forward) from the r14 base."""
import os, re

BASE = r"E:\RouteB_experiment_summary\paper\acl_submission\main.tex"
OUTDIR = r"E:\RouteB_experiment_summary\paper"
src = open(BASE, encoding="utf-8").read()

# ---------------- shared new appendix sections ----------------
APP_THERAPY = r"""
\section{A retriever-fair gold-included protocol (common distractors)}
\label{app:therapy}
The confound is that each retriever is scored on its \emph{own} top-$(k{-}1)$ non-gold distractors. We isolate it constructively: for each query we build a \emph{single shared} distractor set --- the union of the four pool retrievers' top-$k$ non-gold intents, keeping the $k{-}1$ most frequent across retrievers (tie-break by intent id, a retriever-independent rule) --- and score every retriever on $\{\text{gold}\}+\text{shared}$. Because the discriminative classifier is candidate-agnostic (a full-space score vector restricted to the eligible set), the common-distractor accuracy $F_{\mathrm{com}}$ is identical across retrievers by construction.

Table~\ref{tab:therapy} reports the result on the four-retriever MASSIVE pool ($k{=}4$, seeds 42--46, macro over four locales). The natural gold-forced spread is 17.2 pp (\texttt{e5-base-v2} 0.770 vs.\ \texttt{bge-m3} 0.598), and selecting by $F$ costs 40.8 pp of end-to-end accuracy. Under common distractors the spread collapses to \textbf{0 pp}: every retriever scores $F_{\mathrm{com}}{=}0.606$, so $F$ can no longer misrank. This isolates distractor composition as the \emph{sole} source of $F$'s retriever-dependence beyond coverage --- removing it removes the inversion entirely. The standardized shortlist is harder than the weak retriever's natural one (0.606 vs.\ 0.770) and easier than the strong retriever's (0.606 vs.\ 0.598 is comparable), confirming that the natural $F$ gap measures distractor difficulty, not retriever quality.

\begin{table}[h]
\centering
\small
\begin{tabular}{lccc}
\toprule
Selection rule & Winner & $F$ spread (pp) & Regret (pp) \\
\midrule
Natural gold-forced $F$ & e5-base-v2 & 17.2 & 40.8 \\
$C\cdot F_{\mathrm{cov}}$ recovery & bge-m3 & --- & ${\approx}0$ \\
Common-distractor $F_{\mathrm{com}}$ & (tie) & 0 & n/a \\
\bottomrule
\end{tabular}
\caption{Protocol-fix comparison (MASSIVE four-retriever pool, $k{=}4$, seeds 42--46). Natural $F$ prefers the low-coverage retriever and forfeits 40.8 pp; the $C\cdot F_{\mathrm{cov}}$ correction (\S\ref{sec:mechanism}) recovers the end-to-end winner; standardizing distractors makes $F$ retriever-independent (spread 0), so it cannot misrank. $F_{\mathrm{com}}{=}0.606$ for all retrievers.}
\label{tab:therapy}
\end{table}

\paragraph{Scope.} For candidate-agnostic discriminative classifiers the common-distractor control is offline (no extra inference) and $F_{\mathrm{com}}$ is constant by construction; this is precisely the point --- $F$ carries no retriever-specific signal once distractor difficulty is held fixed. For candidate-dependent generative classifiers the same protocol requires re-generation on the shared shortlist but removes the same confound. The recommended fair comparisons remain $E$ and $C\cdot F_{\mathrm{cov}}$; the common-distractor $F_{\mathrm{com}}$ is a diagnostic that certifies when a gold-included comparison is distractor-fair.
"""

APP_MONO = r"""
\section{Monolingual replication (CLINC150)}
\label{app:monolingual}
To test whether the inversion is a cross-lingual artifact, we replicate the identical gold-forced protocol on monolingual English CLINC150 \citep{larson-etal-2019-evaluation} (150 intents; 15{,}000 train / 4{,}500 test). The index is the English train set; the classifier is \texttt{xlmr\_ce} trained on English train (seed 42, validation-selected); retrievers span lexical and dense families. Table~\ref{tab:clinc} reports $C/F/E$ at $k{=}4$.

\begin{table}[h]
\centering
\small
\begin{tabular}{lccc}
\toprule
Retriever & $C$ & $F$ & $E$ \\
\midrule
BM25 & 0.954 & \textbf{0.969} & 0.930 \\
\texttt{e5-base-v2} & 0.985 & 0.965 & 0.955 \\
\texttt{bge-base-en-v1.5} & 0.992 & 0.962 & 0.958 \\
\texttt{bge-m3} & 0.990 & 0.964 & \textbf{0.958} \\
\texttt{paraphrase-MiniLM} & 0.977 & 0.964 & 0.947 \\
\bottomrule
\end{tabular}
\caption{CLINC150 monolingual English ($k{=}4$, seed 42, $n{=}4{,}500$). The same signature appears --- the lowest-coverage retriever (BM25) attains the highest $F$ but the lowest $E$ --- but attenuated: the costly inversion is 2.78 pp (95\% CI $[2.18, 3.38]$, query bootstrap), versus 40.8 pp cross-lingually.}
\label{tab:clinc}
\end{table}

The inversion replicates monolingually but is ${\approx}15\times$ smaller (2.78 vs.\ 40.8 pp), exactly as the coverage-asymmetry account predicts: coverage spread here is only 0.038 (0.954--0.992) versus 0.666 (0.187--0.853) on MASSIVE. BM25, the weakest retriever, still leaves the weakest distractors and scores the highest $F$ (0.969) while delivering the lowest $E$ (0.930); selecting by $F$ costs 2.78 pp (CI excludes 1 pp). Monolingual English retrieval is uniformly strong, so the coverage asymmetry that drives the large cross-lingual inversion is largely absent --- a dose-response confirmation, not a failure to replicate. This is a single-seed probe with query-bootstrap CIs (queries are independent in CLINC150); multi-seed replication uses the same cached candidate sets.
"""

APP_SWAP = r"""
\section{Full $2\times2$ natural-candidate swap}
\label{app:swap2x2}
Table~\ref{tab:swap2x2} gives the per-locale cells and paired CIs for the natural-candidate swap (\S\ref{sec:mechanism}), crossing coverage regime with distractor source on identical queries. The distractor-difficulty effect (weak minus strong distractors) at fixed \emph{uncovered} coverage is $+15$ to $+18$ pp on all four locales (all CIs exclude zero); at fixed \emph{covered} coverage it is smaller and null on two locales. Removing natural gold coverage at fixed weak distractors changes accuracy by 67--85 pp. Both factors operate on natural candidates.

\begin{table}[h]
\centering
\small
\begin{tabular}{lcccc}
\toprule
Locale & cov$_{\text{strong}}$ & cov$_{\text{weak}}$ & unc$_{\text{strong}}$ & unc$_{\text{weak}}$ \\
\midrule
am-ET & 72.08 & 80.98 & 56.49 & 78.98 \\
jv-ID & 76.43 & 80.24 & 51.15 & 66.62 \\
my-MM & 77.10 & 85.41 & 66.52 & 87.90 \\
sw-KE & 77.86 & 85.87 & 50.91 & 67.95 \\
\bottomrule
\end{tabular}
\caption{$2\times2$ swap cell means (gold-forced accuracy \%, $k{=}4$). cov: covered by both retrievers; unc: uncovered by the weak one; subscript: distractor source (strong \texttt{bge-m3} / weak \texttt{e5-base-v2}).}
\label{tab:swap2x2}
\end{table}

\begin{table}[h]
\centering
\small
\begin{tabular}{lcc}
\toprule
Locale & unc: weak$-$strong (pp) & cov: weak$-$strong (pp) \\
\midrule
am-ET & 16.70 [14.95, 18.44] & 4.90 [$-0.82$, 11.02] \\
jv-ID & 15.08 [13.15, 17.01] & 4.70 [2.89, 6.63] \\
my-MM & 17.95 [16.27, 19.66] & $-0.99$ [$-5.61$, 3.63] \\
sw-KE & 17.48 [15.64, 19.32] & 7.76 [5.12, 10.56] \\
\bottomrule
\end{tabular}
\caption{Paired cluster-bootstrap contrasts (pp, 95\% CI) for the distractor-difficulty effect at fixed coverage. The uncovered effect is large and reliable on every locale; the covered effect is smaller and null on am-ET/my-MM.}
\label{tab:swap2x2-ci}
\end{table}
"""

APP_OUTLIER = r"""
\section{Classifier-free outlier baseline}
\label{app:outlier}
An alternative explanation for the high uncovered gold-forced accuracy $F_{\mathrm{unc}}$ is trivial outlier detection: if the gold intent is the semantic outlier among weak distractors, a classifier-free rule that picks the candidate least similar to the rest of the candidate group would reproduce $F_{\mathrm{unc}}$. We test this on the same forced candidate sets using the cached \texttt{bge-m3} intent prototypes: for each uncovered query, pick the candidate with the lowest mean cosine to the other candidates and check whether it is gold.

\begin{table}[h]
\centering
\small
\begin{tabular}{lccc}
\toprule
Retriever & $F_{\mathrm{unc}}$ outlier & $F_{\mathrm{unc}}$ classifier & explained \\
\midrule
\texttt{e5-base-v2} & 0.343 & 0.764 & 44.8\% \\
\texttt{bge-m3} & 0.339 & 0.258 & 131\% \\
\texttt{paraphrase-MiniLM} & 0.196 & 0.570 & 34.4\% \\
\bottomrule
\end{tabular}
\caption{Classifier-free outlier baseline vs.\ trained classifier on uncovered queries (MASSIVE macro, $k{=}4$, seed 42). The outlier rule reproduces less than half of the weak retriever's $F_{\mathrm{unc}}$, so the inversion is not mere outlier detection.}
\label{tab:outlier}
\end{table}

For the weak retriever \texttt{e5-base-v2}, the outlier rule reproduces only 44.8\% of $F_{\mathrm{unc}}$ (0.343 vs.\ 0.764); classifier discrimination on weak distractors supplies the majority. For the strong retriever \texttt{bge-m3}, hard distractors sit close to gold, so gold is not a clear outlier and the classifier struggles ($F_{\mathrm{unc}}{=}0.258$) while the outlier rule over-picks gold. The alternative explanation is therefore bounded: the high $F_{\mathrm{unc}}$ that drives the inversion requires genuine classifier discrimination, not a semantic-outlier heuristic.
"""

# ---------------- shared in-body edits ----------------
# D3 slope sentence appended to direct-measurement paragraph
D3_SENT = (r" The local slope is steep: across the two retrievers, $F_{\mathrm{unc}}$ falls 48.9 pp "
           r"while uncovered distractor similarity rises only 0.038 (0.551$\to$0.589), i.e.\ "
           r"${\approx}13$ pp per 0.01 cosine; the natural 0.04 cross-retriever gap thus suffices to produce "
           r"${\approx}50$ pp, and the controlled intervention spans a wider similarity range still.")

# D2 paragraph inserted after the natural-candidate swap paragraph (before the weaker-classifier paragraph)
D2_PARA = (r"\paragraph{Not trivial outlier detection.} A classifier-free rule that picks the semantic outlier "
           r"among the forced candidates reproduces only 44.8\% of the weak retriever's $F_{\mathrm{unc}}$ "
           r"(0.343 vs.\ 0.764; Appendix~\ref{app:outlier}), so the inversion requires genuine classifier "
           r"discrimination on weak distractors, not an outlier heuristic.")

def insert_before(text, marker, payload):
    assert marker in text, "marker missing: " + marker[:40]
    return text.replace(marker, payload + "\n" + marker, 1)

def insert_after_para(text, anchor, payload):
    assert anchor in text, "anchor missing: " + anchor[:40]
    return text.replace(anchor, anchor + "\n\n" + payload, 1)

# apply shared edits
shared = src
# D3: append to the direct-measurement paragraph (ends with "covered contrast persists across shortlist sizes.")
shared = shared.replace("the covered contrast persists across shortlist sizes.",
                        "the covered contrast persists across shortlist sizes." + D3_SENT, 1)
# D2: insert before "The weaker classifier starts lower"
shared = insert_before(shared, "The weaker classifier starts lower", D2_PARA)
# reference the full 2x2 table in the swap paragraph
shared = shared.replace("Both factors therefore operate on natural candidates, not only constructed ones.",
                        "Both factors therefore operate on natural candidates, not only constructed ones "
                        "(per-locale cells and CIs in Appendix~\ref{app:swap2x2}, Table~\ref{tab:swap2x2}).", 1)
# F: candidate-list regeneration wording (setup Protocol)
shared = shared.replace("Candidate lists store the full top-8 ranking and are sliced per $k$, avoiding truncation artifacts.",
                        "The natural top-8 ranking is cached once per retriever; the gold-forced set at each $k$ is "
                        "regenerated deterministically from that ranking (top $k{-}1$ non-gold intents, then gold), "
                        "so no separate gold-forced list is stored and truncation artifacts cannot arise.", 1)
# F: weights checksum pin (setup Protocol last sentence)
shared = shared.replace("weights were obtained through a ModelScope mirror with revisions distinct from upstream commits.",
                        "weights were obtained through a ModelScope mirror with revisions distinct from upstream commits; "
                        "because mirror snapshots carry no revision tag, every weight file is pinned by SHA-256 content hash "
                        "in \\texttt{WEIGHTS\\_PROVENANCE.md} (Appendix~\ref{app:repro}).", 1)
# F: conclusion threshold hedge
shared = shared.replace("Check coverage spread first: below ${\\approx}0.1$ the ranking is safe to 1--2 points; above it, report $C$ and $E$.",
                        "Check coverage spread first: as an empirical rule of thumb, below ${\\approx}0.1$ the ranking is safe to 1--2 points in our pools; above it, report $C$ and $E$.", 1)
# F: E=C*F_cov per-cell aggregation order in Discussion recommendation
shared = shared.replace("When only a gold-forced run is available, coverage times covered-subset accuracy recovers $E$ exactly per cell (\\S\\ref{sec:mechanism}); the naive $C \\cdot F$ does not, and its winner agreement drops to 40\\% at $k{=}8$ despite rank correlation 0.88.",
                        "When only a gold-forced run is available, coverage times covered-subset accuracy recovers $E$ exactly per cell (\\S\\ref{sec:mechanism}); apply the product per retriever$\\times$locale$\\times k$ cell \\emph{before} macro-averaging, since averaging first reintroduces a ${\\le}0.53$ pp gap. The naive $C \\cdot F$ does not recover $E$, and its winner agreement drops to 40\\% at $k{=}8$ despite rank correlation 0.88.", 1)

# new appendix sections before \end{document}
APP_ALL = APP_THERAPY + "\n" + APP_MONO + "\n" + APP_SWAP + "\n" + APP_OUTLIER + "\n"
shared = shared.replace(r"\end{document}", APP_ALL + "\n\\end{document}", 1)

# ---------------- new results subsections ----------------
SUB_THERAPY = r"""\subsection{A retriever-fair gold-included protocol}
\label{sec:therapy}
The diagnosis yields a constructive control. If the confound is retriever-specific distractor composition, holding the distractors fixed across retrievers should remove the inversion. We build one shared distractor set per query (the union of the pool's top-$k$ non-gold intents, keeping the $k{-}1$ most frequent) and score every retriever on $\{\text{gold}\}+\text{shared}$. The natural $F$ spread of 17.2 pp collapses to \textbf{0 pp}: all four retrievers score $F_{\mathrm{com}}{=}0.606$, so $F$ can no longer misrank (Appendix~\ref{app:therapy}, Table~\ref{tab:therapy}). This isolates distractor composition as the sole source of $F$'s retriever-dependence beyond coverage and upgrades the recommendation from ``do not compare retrievers by $F$'' to ``if a gold-included comparison is required, standardize the distractor set or report $C\cdot F_{\mathrm{cov}}$.'' The control is offline for candidate-agnostic classifiers and certifies when a gold-included comparison is distractor-fair.
"""

SUB_MONO = r"""\subsection{Monolingual replication and the coverage dose-response}
\label{sec:monolingual}
The inversion is not a cross-lingual artifact. Replicating the identical protocol on monolingual English CLINC150 (150 intents, 4{,}500 test queries, \texttt{xlmr\_ce} trained on English), the same signature appears --- the lowest-coverage retriever (BM25, $C{=}0.954$) attains the highest $F$ (0.969) but the lowest $E$ (0.930) --- yet the costly inversion is only 2.78 pp (95\% CI $[2.18, 3.38]$), ${\approx}15\times$ smaller than the cross-lingual 40.8 pp (Appendix~\ref{app:monolingual}, Table~\ref{tab:clinc}). The attenuation tracks the coverage spread: 0.038 monolingually versus 0.666 cross-lingually. Together with the $2\times2$ swap (Table~\ref{tab:swap2x2}), which separates distractor difficulty from coverage on identical queries, this confirms the inversion as a coverage-asymmetry phenomenon whose magnitude is predicted by the coverage gap, across languages and tasks.
"""

# ---------------- version-specific framing ----------------
V1_TITLE = r"\title{Diagnosing and Repairing Gold-Included Retriever Comparison: \\ Coverage Asymmetry and a Retriever-Fair Protocol}"
V2_TITLE = r"\title{Coverage Asymmetry Reverses Gold-Included Retriever Ranking: \\ Monolingual Replication and Causal Separation}"

V1_ABSTRACT = r"""\begin{abstract}
Gold-included (oracle) candidate sets are a standard diagnostic in retrieval-augmented evaluation, but using them to \emph{compare} retrievers is confounded: a retriever with poor coverage leaves weak distractors in the shortlist, inflating gold-forced accuracy $F$ while end-to-end accuracy $E$ collapses. Across two intent datasets, three discriminative architectures and a 3B generative LLM on 13 locales, the retriever preferred by $F$ loses 21--65 pp end-to-end at $k{=}4$ in this stress test, confirmed by a validation-frozen test-once protocol and held-out seeds; the same signature appears in open-domain QA (10--16 pp). We give a constructive repair: standardizing the distractor set across retrievers collapses the $F$ spread from 17.2 pp to 0, isolating distractor composition as the confound, and the identity $E=C\cdot F_{\mathrm{cov}}$ recovers $E$ exactly from a single gold-forced run. The effect is bounded by coverage asymmetry --- it replicates monolingually but attenuates ${\approx}15\times$ (2.8 pp) as coverage spread shrinks, and falls to 1--2 pp among comparable-coverage retrievers. We recommend reporting coverage and end-to-end accuracy, or a distractor-fair gold-included protocol, alongside any oracle score.
\end{abstract}"""

V2_ABSTRACT = r"""\begin{abstract}
When gold-included (oracle) candidate sets are used to compare retrievers, coverage asymmetry can reverse the ranking: a low-coverage retriever leaves weak distractors that inflate gold-forced accuracy $F$ while end-to-end accuracy $E$ collapses. We show this is a general coverage-asymmetry phenomenon, not a cross-lingual artifact. It replicates on monolingual English CLINC150 with the identical protocol, attenuated ${\approx}15\times$ (a costly 2.8 pp inversion, CI $[2.2, 3.4]$) as coverage spread shrinks from 0.67 to 0.04; across two intent datasets, three architectures and a 3B LLM on 13 locales the cross-lingual cost is 21--65 pp at $k{=}4$, and 10--16 pp in open-domain QA. A $2\times2$ natural-candidate swap causally separates distractor difficulty from coverage, a classifier-free outlier baseline bounds the alternative explanation, and a common-distractor control removes the inversion entirely ($F$ spread $17.2\to0$ pp). Because $E=C\cdot F_{\mathrm{cov}}$, a single gold-forced run recovers $E$ exactly per cell. The ranking is safe to 1--2 pp among comparable-coverage retrievers; we recommend reporting coverage and end-to-end accuracy alongside any oracle score.
\end{abstract}"""

# intro contribution blocks
V1_CONTRIB = r"""We make three contributions.
(1) \textbf{Formalize, correct, and repair.} An exact account $F=E+U$, $U=(1-C)F_{unc}$, the recovery $E=C\cdot F_{\mathrm{cov}}$ from a single gold-forced run, and a constructive retriever-fair protocol: standardizing distractors across retrievers collapses the $F$ spread to zero, isolating and removing the confound (\S\ref{sec:phenomenon}, \S\ref{sec:mechanism}, \S\ref{sec:therapy}).\footnote{The accompanying selection-inversion condition is an algebraic consequence of $F=E+U$ and therefore holds by construction; it is numerically verified on all 112 retriever pairs, of which 85--89 actually invert per seed.}
(2) \textbf{Explain.} The weak-distractor mechanism, validated by distractor-strength measurement, a 3-architecture $\times$ 3-seed $\times$ 5-level intervention, a fixed-coverage natural swap, a classifier-free outlier baseline, and $k$/coverage dose-responses across two datasets, three classifiers and 13 locales (\S\ref{sec:mechanism}--\S\ref{sec:generalization}).
(3) \textbf{Delimit and audit.} The coverage-asymmetry boundary (native-index controls, comparable-coverage subsets, realistic-pool regret, monolingual replication), a cross-task replication on open-domain QA, and an L0--L3 audit of 40 papers separating selection-level misuse (none confirmed) from conclusion-level reliance (nine cases) (\S\ref{sec:boundary}--\S\ref{sec:qa}, \S\ref{sec:related})."""

V2_CONTRIB = r"""We make three contributions.
(1) \textbf{Generalize and causally separate.} The inversion replicates under the identical protocol on monolingual English CLINC150, attenuated ${\approx}15\times$ as coverage spread shrinks, and a $2\times2$ natural-candidate swap separates distractor difficulty from coverage on identical queries (\S\ref{sec:monolingual}, \S\ref{sec:mechanism}).
(2) \textbf{Formalize and explain.} An exact account $F=E+U$, $U=(1-C)F_{unc}$, the recovery $E=C\cdot F_{\mathrm{cov}}$, the weak-distractor mechanism validated by a 3-architecture $\times$ 3-seed $\times$ 5-level intervention, a classifier-free outlier baseline that bounds the alternative explanation, and a common-distractor control that removes the inversion (\S\ref{sec:phenomenon}, \S\ref{sec:mechanism}, \S\ref{sec:therapy}).\footnote{The accompanying selection-inversion condition is an algebraic consequence of $F=E+U$ and therefore holds by construction; it is numerically verified on all 112 retriever pairs, of which 85--89 actually invert per seed.}
(3) \textbf{Delimit and audit.} The coverage-asymmetry boundary (native-index controls, comparable-coverage subsets, realistic-pool regret), a cross-task replication on open-domain QA, and an L0--L3 audit of 40 papers separating selection-level misuse (none confirmed) from conclusion-level reliance (nine cases) (\S\ref{sec:boundary}--\S\ref{sec:qa}, \S\ref{sec:related})."""

V1_CONCLUSION = r"""\section{Conclusion}
Gold-forced rankings misrank retrievers when coverage asymmetry is large (21--65 pp at $k{=}4$) and replicate on open-domain QA and monolingual English, but vanish among comparable-coverage retrievers. The diagnosis is constructive: standardizing distractors across retrievers removes the inversion ($F$ spread $17.2\to0$ pp), and $E=C\cdot F_{\mathrm{cov}}$ recovers end-to-end accuracy from a single gold-forced run. Check coverage spread first --- as an empirical rule of thumb, below ${\approx}0.1$ the ranking is safe to 1--2 points in our pools; above it, report $C$ and $E$, or use a distractor-fair gold-included protocol."""

V2_CONCLUSION = r"""\section{Conclusion}
The gold-forced inversion is a coverage-asymmetry phenomenon: it replicates monolingually and across tasks, scales with the coverage gap (40.8 pp cross-lingually, 2.8 pp monolingually), and is causally separated from distractor difficulty by a $2\times2$ swap. It vanishes among comparable-coverage retrievers and under a common-distractor protocol. Check coverage spread first --- as an empirical rule of thumb, below ${\approx}0.1$ the ranking is safe to 1--2 points in our pools; above it, report $C$ and $E$, which a single gold-forced run recovers exactly per cell."""

OLD_TITLE = r"\title{When Gold-Included Scores Are Used to Compare Retrievers, \\ Coverage Asymmetry Reverses the Ranking}"
OLD_CONTRIB_START = "We make three contributions."
OLD_CONCLUSION = r"""\section{Conclusion}

Gold-forced rankings misrank retrievers when coverage asymmetry is large (21--65 pp at $k{=}4$) and replicate on open-domain QA, but vanish among comparable-coverage retrievers. Check coverage spread first: below ${\approx}0.1$ the ranking is safe to 1--2 points; above it, report $C$ and $E$."""

def replace_abstract(text, new):
    return re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", lambda m: new, text, count=1, flags=re.S)

def replace_contrib(text, new):
    # replace from "We make three contributions." up to (not incl) the "No audited paper" paragraph
    start = text.index("We make three contributions.")
    end = text.index("No audited paper was confirmed")
    return text[:start] + new + "\n\n" + text[end:]

def replace_conclusion(text, new):
    start = text.index(r"\section{Conclusion}")
    end = text.index(r"\section*{Limitations}")
    return text[:start] + new + "\n\n" + text[end:]

def build(version, title, abstract, contrib, conclusion, sub_order):
    t = shared
    t = t.replace(OLD_TITLE, title, 1)
    t = replace_abstract(t, abstract)
    t = replace_contrib(t, contrib)
    t = replace_conclusion(t, conclusion)
    # insert new subsections after Generalization (before \subsection{The coverage-asymmetry boundary})
    block = sub_order
    t = insert_before(t, r"\subsection{The coverage-asymmetry boundary}", block)
    return t

v1 = build("v1", V1_TITLE, V1_ABSTRACT, V1_CONTRIB, V1_CONCLUSION, SUB_THERAPY + "\n" + SUB_MONO + "\n")
v2 = build("v2", V2_TITLE, V2_ABSTRACT, V2_CONTRIB, V2_CONCLUSION, SUB_MONO + "\n" + SUB_THERAPY + "\n")

os.makedirs(os.path.join(OUTDIR, "version1_therapy"), exist_ok=True)
os.makedirs(os.path.join(OUTDIR, "version2_generalization"), exist_ok=True)
open(os.path.join(OUTDIR, "version1_therapy", "main.tex"), "w", encoding="utf-8").write(v1)
open(os.path.join(OUTDIR, "version2_generalization", "main.tex"), "w", encoding="utf-8").write(v2)
print("v1 bytes:", len(v1), "v2 bytes:", len(v2))
print("v1 has therapy sub:", r"\label{sec:therapy}" in v1, "mono sub:", r"\label{sec:monolingual}" in v1)
print("v2 has therapy sub:", r"\label{sec:therapy}" in v2, "mono sub:", r"\label{sec:monolingual}" in v2)
print("app therapy:", r"\label{app:therapy}" in v1, "app mono:", r"\label{app:monolingual}" in v1,
      "app swap:", r"\label{app:swap2x2}" in v1, "app outlier:", r"\label{app:outlier}" in v1)