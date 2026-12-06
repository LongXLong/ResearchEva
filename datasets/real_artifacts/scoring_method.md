# ResearchEva 综合打分机制说明（`composite-scoring-1.4.0`）

本文档依据系统当前后端实现整理，完整说明 ResearchEva 综合评分体系的版本体系、外层聚合公式、三大核心维度（忠实度 $F$、有效性 $E$、新颖性 $N$）的计分逻辑、门控条件与审计冻结机制。

---

## 一、总体架构与版本冻结

ResearchEva 采用“**三模块独立计分 + 外层短板敏感聚合**”的两层架构。所有评分均基于已归档的模块运行产物，并与论文身份（SHA-256）严格绑定。

### 1.1 版本号体系

| 维度 / 组件 | 当前版本标识 |
| --- | --- |
| 综合评分规则（外层） | `composite-scoring-1.4.0` |
| 忠实度适配器 | `fidelity-v5-authoritative-blocks-1.3.0` |
| 有效性适配器 | `effectiveness-four-criteria-explicit-zero-1.2.0` |
| 新颖性适配器 | `novelty-evaluation-json-typed-relations-1.3.0` |
| 新颖性量表 | `novelty-scale-1.1.0` |
| 新颖性裁判提示词 | `novelty-judge-prompt-1.2.0` |

### 1.2 四态状态机

每个评分模块及外层状态均严格遵循以下四种状态：

- **`scored`（已出正式分）**：全部必要条件、完整性与证据核验均通过，发布正式 `score` 与 `display`（保留 1 位小数）。
- **`provisional`（暂定分）**：数值本身已可计算（记录在 `candidate_score` / `candidate_display`），但存在待解决的阻断项（如跨模块论文哈希不一致、引文核验不通过、基准适用性待人工复核、参考空间哈希缺失等），**不发布正式分**。
- **`unscorable`（不可评分）**：缺少必需输入、运行未成功结束、存在未定档/未布尔化的关键字段，或适用需求数 $K = 0$，**不计算正式分**（部分场景按规定可保留候选分或非正式代理分）。
- **`failed`（失败）**：输入产物存在结构性非法错误（如重复 ID、越界分值、权威清单外额外条目）或新颖性裁判模型调用/解析/修复失败。

### 1.3 身份一致性与审计冻结

- **跨模块论文身份校验（`paper_sha256`）**：系统校验忠实度、有效性、新颖性三个来源产物的论文 SHA-256 哈希。若跨模块论文身份不一致，已达 `scored` 的涉事模块将被降级为 `provisional`（保留 `candidate_score`，清空正式 `score`），外层无法形成正式总分。
- **配置与快照冻结**：创建每条评分记录时，系统会冻结规则/适配器版本、外层权重、新颖性裁判模型非敏感绑定信息（`model`、`base_url`、`credential_id`、`source`、`role`）以及人工适用性裁决快照（`applicability_snapshot`）。若后续模型配置变化，执行阶段会拒绝复用旧绑定并要求按新配置新建评分记录；变更任何规则版本号均会生成新的评分记录，**不会静默改写既有历史记录的语义**。

---

## 二、外层综合总分聚合

### 2.1 加权调和平均公式

外层将忠实度 $F$、有效性 $E$、新颖性 $N$ 三个维度按**加权调和平均**聚合为综合总分 $T$：

$$T = \begin{cases} 0, & \min(F, E, N) \le 0 \\ \dfrac{1}{\dfrac{w_F}{F} + \dfrac{w_E}{E} + \dfrac{w_N}{N}}, & \min(F, E, N) > 0 \end{cases}$$

- **默认权重**：三模块等权，$w_F = w_E = w_N = \frac{1}{3}$。
- **自定义权重校验**：必须且只能包含 `fidelity`、`effectiveness`、`novelty` 三个键；每个权重必须为有限正数（不允许通过设零权重跳过缺失模块）；三项权重之和必须等于 `1`（容差 `1e-9`），系统**不会自动归一化**。
- **短板敏感性**：由于使用调和平均，任一维度偏低时其倒数项 $\frac{w_i}{s_i}$ 会主导拉低总分；当任意一个维度为 `0` 时，综合总分直接归 `0`，避免高分长板掩盖严重短板。

### 2.2 正式总分、候选分与非正式代理分

1. **正式总分（`status = "scored"`）**：当且仅当 `fidelity`、`effectiveness`、`novelty` 三个模块的状态**全部为 `scored`**（且隐含三者 `paper_sha256` 一致）时，发布正式总分 `score`（及 `display`）。
2. **候选总分（`candidate_score`）**：当存在模块未达到 `scored`（外层 `status = "unscorable"`），但三个模块均存在有效数值（正式 `score` 或暂定 `candidate_score`）时，外层仍按相同调和平均公式计算 `candidate_score` 供参考，不作为正式总分发布。
3. **非正式综合代理分（`proxy`）**：当 `novelty` 因仅缺 `R` 维而产生 `pm_weight_renormalization` 非正式代理分，且 `fidelity` 与 `effectiveness` 均为 `scored`、三模块 `paper_sha256` 一致时，外层使用 `novelty` 的代理分与正式 $F$、$E$ 计算非正式调和平均代理分（方法标记为 `harmonic_mean_with_novelty_pm_proxy`，`formal: false`，`missing_dimensions: ["R"]`）。

---

## 三、忠实度 $F$ 打分机制

忠实度模块采用**纯确定性计算**，直接消费上游忠实度 V5 运行产物中已发布的权威功能块分值，**不重判源码，也不从黑/半/白圈符号重新映射或将冲突块置零**。

### 3.1 计分公式

针对上游权威完整功能块清单（`blocks`）中的全部 $K$ 个功能块，读取每个功能块在 `run_metadata.fidelity_scoring.blocks` 中对应的 `adjusted_score`（范围 $[0, 1]$），取等权算术平均并乘以 100：

$$F = \frac{100}{K}\sum_{i=1}^{K} \text{adjusted\_score}_i$$

### 3.2 准入与完整性门控

- **准入检查**：来源产物可读；运行状态不为 `failed` / `interrupted`；`policy_version` 必须以 `2026-11-05.equal-weight-absence-share.v5` 开头；必须同时提供非空的权威功能块清单 `blocks` 与功能块评分记录。
- **严格对齐**：权威清单、评分记录、`block_mappings` 核验映射三者的 `block_id` 不得重复，不得缺少，且评分记录与核验映射中不得出现权威清单之外的额外块（出现重复或额外块直接判 `failed`）。
- **执行完整性**：要求 `execution_summary.run_complete == true`、`validity_status` 为 `None` 或 `"valid"`、且 `completed_tasks == required_tasks`。若任一权威块缺少 `adjusted_score`，状态为 `unscorable`（不计算候选分）；若分值齐全但存在上述完整性或块级门控阻断，状态为 `provisional`。

### 3.3 白圈门控放行与冲突处理

- **两类白圈复核情况的放行**：当忠实度运行已完整结束（`run_complete == true`、`validity_status` 合法且 `completed_tasks == required_tasks`）时：
  1. 若功能块存在 `level` 且 `white_fact_gate` 为 `status == "pending_review"`、`confirmed is None` 且具备 `accepted_absence_check_ids`（待独立审计白圈语义），不阻断正式分；
  2. 若功能块已有 `adjusted_score` 且 `white_fact_gate` 为 `status == "no_confirmed_absence_or_conflict"`、`confirmed is False`（白圈门控待人工复核、未发现缺失或冲突实锤），同样按保守分值计入正式分。
  上述两种情况均会在对应功能块详情写入 `review_hint` 并在模块 `warnings` 中提示人工核查源码。
- **已确认冲突块**：若功能块记录了 `conflicts`，系统保留原 `adjusted_score` 不置零，并在 `warnings` 中明确提示原模块等级与冲突结论仍为准。

---

## 四、有效性 $E$ 打分机制

有效性模块同样采用**纯确定性计算**，衡量作者论文的实验是否覆盖系统提出的验证需求。

### 4.1 准入与分母定义

- **准入检查**：仅接受 `mode == "paper"`（论文评估模式）、运行状态非 `failed`/`interrupted` 且发布结果为 `ok: true`、`status: "completed"` 的运行产物。
- **验证需求分母 $K$**：从系统验证方案 `structured_plan` 中提取全部 `main_experiments`（主实验）、`auxiliary_experiments`（补充实验）与 `ablation_experiments`（消融实验），经人工适用性裁决排除标记为 `excluded` 的不适用需求后，剩余**适用系统验证需求数**即为分母 $K$。
  - 论文自身记载的**作者实验数量永不进入分母**。
  - 若所有需求均被排除（$K = 0$），模块状态为 `unscorable`（**不记 100 分**）。

### 4.2 四维布尔计分公式

每项适用系统验证需求在四个维度上进行布尔评估（`aligned` 为 `true` 或 `false`）：

1. `claim`（主张覆盖）
2. `objective`（研究目标覆盖）
3. `factors`（关键实验因素覆盖）
4. `procedure`（形成证据的流程覆盖）

每满足 1 个维度得 25 分，全部 $K$ 项适用需求等权平均：

$$E = \frac{1}{K}\sum_{i=1}^{K} 25 \times (\text{aligned=true 的维度数}_i)$$

- **未知不替零**：若任一适用需求的四个维度未全部给出明确布尔值（`bool`），则直接判 `unscorable`，绝不用 0 替代未知。

### 4.3 证据核验与适用性门控

满足以下任意条件时，仅发布暂定候选分（`status = "provisional"`），不发布正式有效性分：

1. **满足项双侧引文核验失败**：对于任一 `aligned == true` 的维度，必须同时具备：
   - 非空 `author_experiment_ids`（且所引用作者实验 ID 必须真实存在）；
   - 论文侧 `reference_evidence`：所引 `paragraph_id` 必须存在、属于所匹配的作者实验锚点，且 `quote` 可在对应段落原文中核验；
   - 方案侧 `generated_evidence`：`experiment_id` 必须指向当前需求 ID，且 `quote` 可在当前需求的证据字段中核验。
   （注：四维全为 `false` 属于明确未覆盖，不需要匹配作者实验或引文即可成立。）
2. **基准适用性问题未人工裁决**：系统通过结构化字段与确定性正则规则（检测“基准适用性问题”“系统建议超出 idea 支持范围”“基准不适用”等非否定表述）识别潜在适用性争议。若触发且尚未有人工 `included` / `excluded` 裁决，则阻断正式分发布。

---

## 五、新颖性 $N$ 打分机制

新颖性模块采用“**唯一主贡献 + 冻结参考空间 + 证据约束量表评审 + 确定性加权**”机制。大语言模型（如需要调用）仅负责选定离散分档并给出可核验的引用与解释，权重计算、状态门控与引用真实性全部由确定性代码强制校验。

### 5.1 计分公式与量表定义

针对上游抽取出的唯一主贡献（`primary`），从问题创新（`P`，权重 20%）、方法创新（`M`，权重 50%）、贡献关系创新（`R`，权重 30%）三个维度进行五档离散评分（仅允许 `0 / 25 / 50 / 75 / 100`，无法判断时返回 `null`）：

$$N = 0.20P + 0.50M + 0.30R$$

各维度量表定义（`novelty-scale-1.1.0`）如下：

| 档位 | P 问题创新（20%） | M 方法创新（50%） | R 贡献关系创新（30%） |
| --- | --- | --- | --- |
| **0** | 研究问题、目标和关键约束与已有研究相同 | 核心技术机制与已有方案相同 | 相同的问题—方案贡献关系已有明确先例 |
| **25** | 调整研究对象或应用场景，未改变实质研究要求 | 参数、配置或局部实现调整，核心机制不变 | 直接沿用已有关系，仅做常规适配 |
| **50** | 提出实质性子问题、新目标或新约束，仍属已有问题延伸 | 存在实质性局部机制改进，主体解决路径沿用已有方案 | 把已有方法用于不同问题，需要非平凡适配并形成不同贡献 |
| **75** | 问题定义明显变化，已有问题设定不能直接涵盖，能指出新增要求 | 核心机制或多个关键环节明显改变，能解释如何形成不同解决路径 | 已有要素建立新的协同关系，形成不同解决路径，超过简单叠加或迁移 |
| **100** | 有充分近邻对照证据支持独立的新问题定义，不能归结为替换或局部扩展 | 充分对照证据支持不同的核心技术原理或方法框架 | 充分对照证据支持新的问题—方案对应原理，不能归结为直接沿用或局部延伸 |

评审规则要求选取被证据完整支持的最高档；证据不足不得拔高；实验效果提升或实验数量不作为新颖性加分；仅提出后续需求而未实现验证的，不得仅据此评 `75` / `100`。

### 5.2 两条定档路径

1. **确定性零分路径（不调用模型）**：当上游明确判定为已有历史贡献复现（`novelty_status == "not_novel"`、`novelty_type == "existing_historical_contribution"` 或 `verdict == "duplicate"`），且问题/方案节点匹配一致、贡献关系为一致的历史关系、无实质差异项且必要参考证据可核验时，系统直接输出 `P = M = R = 0`（`model.used = false`）。
2. **证据约束裁判模型路径**：除上述情况外，调用 OpenAI 兼容接口（`temperature = 0`）按 JSON 契约评分。代码强制校验：
   - `comparison_ids` 只能引用输入材料中的合法 `leaf_id`、`edge_id` 或 `paper_id`；
   - `target_evidence_ids`（`T*`）与 `reference_evidence_ids`（`R*`）必须全部来自输入目录，且参考证据必须属于本维度 `comparison_ids`；
   - 非 `100` 分档位必须填写 `next_tier_reason`（说明未达到下一档的理由）；
   - 初次输出若未通过结构或引用校验，自动触发一次 `repair` 修复调用；仍不通过则判 `failed`。

### 5.3 贡献关系（`R`）的冻结快照补边、封顶与代理分

- **冻结快照补边**：系统会从冻结参考空间的 `contribution_edges.json` 与 `candidate_edges` 中，为已匹配的问题侧与方案侧各补充最多 **6 条**具备直接证据的历史贡献边，形成四类关系对照模式（`relation_mode`）：
  - `historical`：上游已匹配明确历史贡献边（端点须与选中节点一致）；
  - `novel_combination`：新组合且存在可比近邻材料；
  - `single_side_anchor`：上游关系未解决，但至少一侧匹配节点能关联到历史单端邻边（校验 `R` 必须引用至少一条可核验贡献边证据）；
  - `neighbor_upper_bound`：双侧均未匹配或无单端邻边时，退回 `candidate_edges` 中最多 6 条带直接证据的最近邻历史贡献边。
- **未解决关系 `R` 封顶 75**：当上游贡献关系处于未解决状态（`unresolved`）时，若模型对 `R` 评出 `100`，代码强制将其封顶为 `75`（同时在 `capped_from` 中记录原档位 `100` 并附带 warning）。
- **无可用贡献边锁定与 `P/M` 代理分**：若参考空间没有任何可用于 `R` 评估的贡献边，代码锁定 `R = null`。当最终 `P`、`M` 已定档而仅 `R = null` 时，正式 `N` 状态为 `unscorable`，但系统按 `P`（0.20）与 `M`（0.50）权重重归一化给出非正式代理分：

$$N_{\text{proxy}} = \frac{0.20P + 0.50M}{0.20 + 0.50}$$

### 5.4 新颖性降级条件（`provisional`）

即使 `P`、`M`、`R` 均已定档并计算出 `candidate_score`，出现以下任一情况仍降级为 `provisional`：

- 来源运行未记录冻结参考空间的 `sha256` 哈希；
- 上游新颖性标签自身存在逻辑冲突（如 `novelty_status = not_novel` 与 `novelty_type = partial_novelty` 并存）；
- 上游明确判定为复现，但本次分项不全为 `0`，或虽全为 `0` 但缺少一致匹配与完整证据。

---

## 六、核心实现文件索引

| 模块 / 职责 | 源码路径 |
| --- | --- |
| 版本常量、权重与维度配置 | `g:\System\integration\research_eva\scoring\constants.py` |
| 综合评分编排、身份与配置冻结 | `g:\System\integration\research_eva\scoring\service.py` |
| 外层加权调和平均聚合 | `g:\System\integration\research_eva\scoring\aggregate.py` |
| 忠实度确定性评分 | `g:\System\integration\research_eva\scoring\fidelity.py` |
| 有效性确定性评分与引文/适用性校验 | `g:\System\integration\research_eva\scoring\effectiveness.py` |
| 新颖性量表评审、补边与封顶校验 | `g:\System\integration\research_eva\scoring\novelty.py` |
| 新颖性裁判提示词与模型客户端 | `g:\System\integration\research_eva\scoring\llm.py` |
