# 路线A：WiTQA natural vs gold-forced 检索器排名复现（任务 #45）

日期 2026-11-28 · 分支 sprint-4.0 · 数据 megagonlabs/witqa（Maekawa et al., NAACL 2024, arXiv:2402.13492）

## 协议
- 固定 reader = Flan-T5-small（本地权重，greedy，max_new_tokens=12）。
- 5 个公开 top-1 run：BM25 / Contriever / BGE-large / GTR-large / GTR-xl（各 14837 行，每行＝该检索器 top-1 段）。
- 子样本 n=5000，固定种子 20261128；bootstrap 2000 次 95% CI。
- E = EM(reader(自然 top-1))；F = EM(reader(gold 支持段 + 该检索器 top-1 作干扰))；C = gold 答案出现在 top-1 的比例。
- 答案匹配：object_surfaceform + expanded_object_label 别名，归一化 EM。

## 主结果（%，95% CI）
| 检索器 | E 自然 | F gold-forced | C 覆盖率 |
|---|---|---|---|
| BM25 | 27.78 [26.58, 29.08] | 29.20 [27.92, 30.46] | 58.30 |
| Contriever | 39.46 [38.14, 40.80] | **53.34 [51.92, 54.78]** | 55.64 |
| BGE-large | 39.04 [37.74, 40.40] | 34.72 [33.44, 36.04] | **76.80** |
| GTR-large | 38.98 [37.60, 40.38] | 36.08 [34.76, 37.46] | 69.66 |
| GTR-xl | **39.60 [38.26, 40.98]** | 36.24 [34.90, 37.54] | 73.08 |

- 自然排名 E：GTR-xl > Contriever > BGE-large > GTR-large > BM25
- gold-forced 排名 F：Contriever > GTR-xl > GTR-large > BGE-large > BM25
- 反转对：2/10。

## 三列表（Prior setting / Gold-forced choice / End-to-end choice-regret）
| Prior setting（自然 E 选优） | Gold-forced choice（按 F 选优） | End-to-end choice-regret |
|---|---|---|
| GTR-xl（E=39.60，自然第一） | Contriever（F=53.34，强制第一） | 按 F 选 Contriever 而非自然最优 GTR-xl：E 损失 0.14pp（自然 E 顶部四者几乎并列，CI 重叠） |
| 按覆盖率 C 选优 → BGE-large（C=76.80） | 按 F 选优 → Contriever（C 仅 55.64） | 按 C 选 BGE：E=39.04 vs 自然最优 39.60，损失 0.56pp；但 F 比 Contriever 低 18.62pp |

## 关键反转与机制
- **Contriever vs GTR-xl**：ΔE=−0.14pp（自然几乎并列，GTR-xl 微胜），ΔF=+17.10pp（强制下 Contriever 大胜）。gold-forced 把自然并列/微劣的检索器抬到第一。
- **BGE-large vs GTR-large**：ΔE=+0.06pp（BGE 微胜），ΔF=−1.36pp（强制下 GTR-large 反超）→ 第二处反转。
- **F 与覆盖率 C 反相关**：Contriever 覆盖率最低（55.64%）却 F 最高（53.34）；BGE-large 覆盖率最高（76.80%）却 F 最低（34.72）。gold-forced 分数奖励的是「top-1 段作为 reader 上下文/干扰的质量」，而非检索质量本身——与意图分类主线 F=E+U、U 由 uncovered 干扰驱动的机制同构。

## 结论（路线A 成功标准）
- 自然反转：**达成**（2/10 对，含顶部 Contriever↔GTR-xl 的 17pp 级 ΔF 反转）。
- 指标准确预测安全/危险：F 排名与 E 排名不一致，且 F 与 C 反相关 → gold-forced 协议在 QA 上同样误导检索器选择。
- 跨任务边界验证：gold-forced 测量陷阱不局限于意图分类，在开放域 QA（Maekawa 设置）独立复现。

## 复现
- 脚本 scripts/routeA_witqa.py（--model 本地 flan-t5-small，HF_HUB_OFFLINE=1，--n 5000 --bs 64）。
- 数据 D:\witqa_data\{data\witqa.tsv, retrieved_passages\*.jsonl}；权重 D:\models\flan-t5-small\。
- 输出 reports/routeA_witqa\routeA_report.json + per_query.npz。