import os
base = r"E:\RouteB_experiment_summary\paper\acl_submission\references.bib"
bib = open(base, encoding="utf-8").read()
entry = """
@inproceedings{larson-etal-2019-evaluation,
    title = "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction",
    author = "Larson, Stefan and Mahendran, Anish and Peper, Joseph J. and Clarke, Christopher and Lee, Andrew and Hill, Parker and Kummerfeld, Jonathan K. and Leach, Kevin and Laurenzano, Michael A. and Tang, Lingjia and Mars, Jason",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)",
    year = "2019",
    pages = "1311--1316",
}
"""
bib2 = bib + entry
for d in ["version1_therapy", "version2_generalization"]:
    open(os.path.join(r"E:\RouteB_experiment_summary\paper", d, "references.bib"), "w", encoding="utf-8").write(bib2)
print("bib entries now:", bib2.count("\n@"))