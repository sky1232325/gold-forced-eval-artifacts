# Rebuttal 预备（五条核心问答＋跨任务边界）

适用稿：sprint-4.0（Coverage Asymmetry Makes Gold-Forced Evaluation Misrank Retrievers in Intent Classification and Question Answering）。
口径：只陈述已验证证据，不承诺分数；所有数字可溯源到 reports/ 与正文表。

## Q1 「Strawman：谁会用英文单语检索器做低资源语言？这不是常识吗？」
答：论点不是「英文检索器差」（这确实平凡），而是**评测协议主动把它评成最优**。在 gold-forced（clean-candidate）协议下，e5-base-v2 覆盖率仅 18.7% 却拿到最高 F=0.770，而 bge-m3 覆盖 85.3%、F=0.598、端到端高 3.7×（表 tab:raw）。许多多语 pipeline 默认英文检索器＋英文索引；clean-candidate 评测给了错误信心。我们量化的是「协议何时、为何误导选型」，并给出边界（覆盖率接近时误差 1–2pp）。这是协议缺陷，不是检索器常识。审计 40 篇中 15 篇把 oracle 行与检索器比较并列（c 类），0 篇确认仅凭 gold-included 选型（b=0）——风险是前瞻性的，距离选型规则只差一次重标注。

## Q2 「单数据集／单任务，结论能推广吗？」
答：意图分类内部已跨 2 数据集（MASSIVE＋MTOP）×3 分类器×13 locale×3 个 k×双留出（test 一次性＋种子 47–51 重训）。**跨任务**新增 WiTQA 开放域 QA 复现（Maekawa NAACL24 公开 5 个 top-1 run）。注意协议区别：公开 run 仅 top-1，故 QA 用「oracle+retrieved-context」协议（自然=top-1 段；oracle=gold 支持段前置，重复则去重），与意图 top-k gold-forced 不同，F=E+U 不直接套用；我们复现的是覆盖不对称机制。固定两个 Flan-T5 reader（small/base），n=5000，384 token。base：自然 E 排名 BGE-large(71.8)>GTR-xl>GTR-large>Contriever(56.1)>BM25；oracle F 排名 Contriever(79.0) 第一。Contriever 覆盖最低（C_supp 23.3）却 F 最高，BGE 覆盖最高（38.1）F 仅 76.9 → F 与覆盖反相关。**3/10 对真实 costly 反转**：按 F 选 Contriever 而非自然最优 BGE-large 损失 15.72pp [14.38,16.96]；vs GTR-large 9.92pp、vs GTR-xl 11.8pp（regret CI 均排 1pp）。small reader 部分复现（384：14.4/9.2/11.0pp；512 下 Contriever–BGE 回退，因 384 F margin 仅 0.88pp 近 tie，GTR 两对仍保）。headline costly 反转以 base reader 为准（预算稳健）。早期 256 截断使 reader 饱和只剩近 tie，384 已修。明确限定已测任务族，不外推 DST/所有 RAG。

## Q3 「K=1 时 gold-forced 恒为 1，结论平凡？」
答：主动剔除并披露 k=1 退化（正文 §2 明确排除）。主结果 k∈{2,4,8} 非退化，且给出 k 剂量响应（tab:clfk：xlmr_ce 48.98/40.80/29.86pp），k 越大弱检索器覆盖率上升、干扰变硬、差距收窄但 k=8 仍反转。C·F 诊断在 k≤4 恢复排序、k=8 仅 40% 一致——主动披露失败点，不藏。

## Q4 「优势这么大（21–65pp）只是因为检索器太烂？」
答：正是论点——协议把「烂」评成「好」，stakes 大说明危害大。且并非只靠极端弱检索器：(i) 现实六检索器池（覆盖 0.30–0.91，全多语）regret 随覆盖 spread 单调上升，低覆盖 MiniLM 入池才到 15–33pp，剔除后五强池仅 1.3–3.1pp；(ii) 覆盖率接近子集误差≤1pp；(iii) 留一检索器＋MTOP 独立子池复现均保单调。多语检索器互比也有稳健反转（probeB）。机制有直接证据：uncovered F_unc 0.754 vs 0.264、干扰相似度 0.551 vs 0.589、r=−0.68，加上固定候选构造的 5 级难度控制干预（easy–hard 36–40pp，3 架构×3 种子全正；因果识别主要由固定覆盖自然 swap 承担，难度分位与候选身份共变，故称控制证据）与固定覆盖自然 swap（+15–18pp，4 locale CI 排 0）。

## Q5 「事后挑设置／p-hacking？」
答：探索（val）→确认（test 一次性＋留出种子 47–51 重训）分离；预注册 v2.1 冻结闸门，无事后改闸门。主区间为配对 cluster bootstrap（10000 draws，MASSIVE 2974 簇／MTOP 3460、4217 簇），hierarchical bootstrap 辅助一致（40.80 [39.59,42.03]）。K 截断 bug 修后全链重跑。regret 曲线明确标注伪重复（35 个唯一子集、642/700 cell），用逐 locale CI＋LOO＋独立 MTOP 复现支撑，不宣称模型池普适律。所有中心数字可溯源到锁定 scores_*.npz 离线重算，无需重训。

## 附加边界问「这是典型部署吗？」
答：英文索引跨语言是最大化覆盖不对称的**压力测试**，非典型部署。原生索引衰减（MASSIVE 40.80→24.15pp；MTOP 41.44→14.52pp），覆盖接近池消除效应。边界声明给出实用阈值（我们池内 spread<≈0.1 安全），并强调任何新模型池需重检。弱生成分类器（Qwen2.5-1.5B 零样本）F 几乎平（0.412–0.423）而 E 仍跨度 0.092–0.309、F/E 胜者一致——判别力弱的分类器不会被弱干扰抬高，与架构梯度一致；明确限定为单模型单设置。

## Q6 「1.5B 为何不反转？是判别力梯度还是单纯 instruction-following 失败？」
答：判别力梯度，而非格式失败。1.5B 与 3B 同 prompt、同 greedy、同 name-matching，输出都能解析到候选意图（格式失败率两者都低）；区别在判别力。1.5B 的 F 跨检索器几乎平（0.412–0.423）——弱分类器对干扰难度不敏感，F 不随覆盖不对称变化，故 F/E 胜者一致（bge-m3），无反转。3B 判别力足够，F 随干扰变弱而升高（e5-base-v2 F=0.480），反转出现（regret 29.85pp）。这与判别式架构梯度同向（xlmr_ce 40.80 > pairwise 39.34 > mbert 21.21）：分类器越能区分，越容易被弱干扰欺骗。1.5B 的 E 端仍有跨度（0.092–0.309），说明它并非完全无能力，只是 F 端判别力不足以产生反转。边界主张因此是「判别力充分时成立」，3B 是下界示例，更大 size sweep 留 future work。

## Q7 「生成式 gold 恒末位、QA oracle 恒 prepend，反转会不会只是位置伪影？」
答：不是。两条任务都做了位置控制复现（Appendix app:position），结论对位置稳健。
- QA（Flan-T5-base，512 token，oracle 截断<1.7%，故位置与长度解耦）：prepend / append / 逐 query random（seed 20261130）三序下，Contriever 始终 F 第一；因 E 与 oracle 位置无关，三条核心反转的 regret 完全一致（15.72/9.92/11.80pp，CI 不变）。Contriever–BGE 的 F margin 从 prepend 2.14pp 收窄到 append 1.2pp、random 0.8pp，但仍为正——反转保持，非 prepend 伪影。
- 生成式（Qwen2.5-3B，MASSIVE 低资源，K=4）：last / first / 逐 query random 三序下，F 胜者恒为 e5-base-v2、E 胜者恒为 multilingual-e5-base。E 用自然（未强制）候选集，与 gold 位置无关，故 regret 恒为 29.85pp。绝对 F 在 gold 非末位时升高（基线协议有 recency 惩罚：first 序 e5-base-v2 F=0.701、random 0.561、last 0.480），但排序反转不变。
- 机制层面：反转的充要条件是 U_i−U_j>E_j−E_i，由覆盖不对称驱动，与候选排列顺序正交。位置控制把「排列」这一混淆变量排除后，效应仍在，说明它是覆盖现象而非位置伪影。

## 数字溯源索引
- tab:raw / tab:mech / tab:causal-seeds / tab:clfk / tab:advantage / tab:qa / tab:invert / tab:native-cov / tab:perlocale / tab:mtop-cov。
- reports/mechanism/pairwise_condition_report.json（112/112 条件、28 pairwise）；reports/routeA_witqa/routeA_report.json（QA n=5000）。
- 恒等式 F=E+U 逐 query 最大误差 5.9e-8；反转充要条件 U_i−U_j>E_j−E_i（E_j>E_i）。