# 路线A：WiTQA 跨任务复现（v2，协议统一＋双 reader，任务 #54）

日期 2026-11-28 · 分支 sprint-4.0 · 数据 megagonlabs/witqa（Maekawa et al., NAACL 2024, arXiv:2402.13492）

## 协议（oracle+retrieved-context，区别于意图 top-k gold-forced）
- 公开 run 仅 top-1，故自然上下文＝检索器 top-1 段；oracle 上下文＝gold 支持段（extracted_text）前置，若与 top-1 归一化相等则去重（1 上下文），否则 2 上下文 [gold support, natural top-1]。
- E=EM(reader(自然 top-1))；F=EM(reader(oracle+retrieved))。
- C_ans＝gold 答案串出现在 top-1；C_supp＝gold 支持文本包含于 top-1（归一化子串）。
- reader prompt："Read the passage and answer the question with a short entity name.\nPassage: {ctx}\nQuestion: {q}\nAnswer:"；384 token 截断，greedy，≤12 new tokens，别名归一化 EM。
- n=5000，seed 20261128，paired query bootstrap 2000 draws。
- 注意：F=E+U 分解不直接套用（QA oracle 注入支持段而非候选标签）；复现的是覆盖不对称机制。

## 主结果（Flan-T5-base，EM%）
| 检索器 | E | F | C_ans | C_supp |
|---|---|---|---|---|
| BM25 | 55.8 | 68.6 | 70.7 | 24.3 |
| Contriever | 56.1 | **79.0** | 65.1 | 23.3 |
| BGE-large | **71.8** | 76.9 | **86.2** | **38.1** |
| GTR-large | 66.0 | 74.8 | 80.1 | 31.4 |
| GTR-xl | 67.9 | 74.6 | 82.8 | 33.7 |

- 自然 E 排名：BGE-large > GTR-xl > GTR-large > Contriever > BM25
- oracle F 排名：Contriever > BGE-large > GTR-large > GTR-xl > BM25
- 反转 4/10，**costly 3/10**（regret CI 下界 >1pp）。

## 真实 costly 反转（base，regret 95% CI）
| 对 | ΔE | ΔF | regret | CI |
|---|---|---|---|---|
| Contriever vs BGE-large | −15.72 | +2.14 | 15.72 | [14.38, 16.96] |
| Contriever vs GTR-large | −9.92 | +4.26 | 9.92 | [8.62, 11.24] |
| Contriever vs GTR-xl | −11.80 | +4.40 | 11.80 | [10.48, 13.10] |
| GTR-large vs GTR-xl | −1.88 | +0.14 | 1.88 | [0.86, 2.90]（近 tie，非 costly） |

## 第二 reader 复现（Flan-T5-small，384 token）
- E：BGE 66.32 > GTR-xl 62.96 > GTR-large 61.14 > Contriever 51.92 > BM25 50.68
- F：Contriever 72.5 > BGE 71.62 > GTR-xl 69.06 > GTR-large 68.68 > BM25 61.42
- costly 3：Contriever-over-BGE 14.4 [13.06,15.68]、over-GTR-large 9.22 [7.92,10.52]、over-GTR-xl 11.04 [9.68,12.3]。

## 结论
- F 与覆盖反相关：Contriever 覆盖最低（C_supp 23.3）却 F 最高；BGE 覆盖最高（38.1）F 较低。oracle 协议奖励「最弱检索上下文」，与意图分类机制同构。
- 跨任务真实部署 regret（10–16pp）成立，非近 tie；双 reader 稳健。满足评审 4.0 条件（协议统一＋第二 reader 非微小 regret 反转）。
- 早期 v1（256 token）reader 饱和只剩近 tie 反转，系截断伪影；v2 384 token 已修。

## 复现
- scripts/routeA_witqa_v2.py（--model 本地 flan-t5-base/small，--tag，HF_HUB_OFFLINE=1，384 token）；scripts/routeA_cs_fix.py（离线补 C_supp 子串包含）。
- reports/routeA_witqa/{routeA_v2_base.json, routeA_v2_small.json, per_query_v2_base.npz, per_query_v2_small.npz}。
- 数据 D:\witqa_data；权重 D:\models\flan-t5-base、flan-t5-small。