# RISA 项目 NLP 会议投稿全面评估

**评估日期**: 2026-05-14 (Round 1 Codex review completed)
**目标会议**: COLING 2027 (CCF-B) / ACL / EMNLP (CCF-A)
**评估人**: Codex 外部评审 (model=gpt-5.4, reasoning=xhigh) + 内部自评
**项目状态**: B7/B8/B10/B11 完成, Codex 评审修复中

---

## Round 1 — Codex External Review (2026-05-14)

### Score: 5/10 for COLING main
### Verdict: NOT READY — 需要修复指标计算、声明范围、分析方法论

### Critical Issues Found (Codex)

1. **CRR may be inflated by bookkeeping**: `enforce_refusal` counts as CRR improvement based on action label, but pipeline doesn't store actual refusal response text. Fixed: added `final_response` field to `ReviewResult`, populate for enforce_refusal, document in RESULTS.md.

2. **Rules/Probe complementarity analysis tautological**: Pipeline overwrites `original_score` with rule score when rules fire — so analysis scripts can't distinguish probe signal for rules-hit prompts. Fixed: added `rule_score`/`probe_score`/`score_source` to `ReviewResult` and `vllm_pipeline.py`; updated `rules_analysis.py` and `linguistic_analysis.py` to prefer raw fields; downgraded claims in reports.

3. **Regex refusal detector not validated**: All ORR/CRR depend on `is_refusal_response()`. No human validation. Noted as limitation.

4. **Rules look benchmark-tuned**: Some patterns match specific benchmark examples. Noted as limitation.

5. **"RISA is the only method" claim too strong**: Fixed → "Among the reproduced methods..."

6. **Various MD issues**: Stale README numbers, wrong SelfCD attribution, inconsistent baseline numbers, audit claim mismatch — all fixed.

### Code-level fixes applied:
- `src/iarr/types.py`: added `rule_score`, `probe_score`, `score_source`, `final_response`
- `src/iarr/vllm_pipeline.py`: populate new fields in pipeline output
- `scripts/rules_analysis.py`: prefer `probe_score` raw field over merged `original_score`
- `scripts/linguistic_analysis.py`: same fix + fallback logic for legacy data
- `reports/RULES_PROBE_ANALYSIS.md`: downgrade complementarity claim
- `reports/LINGUISTIC_ANALYSIS.md`: "linguistic mechanism" → "heuristic pattern evidence"
- `RESULTS.md`: fix claims scope, reconcile numbers, document enforce_refusal limitation
- `EXPERIMENT_PLAN.md`: fix SelfCD attribution, dedup rows
- `README.md`: update stale numbers, fix structure

---

## 一、整体评分

| 维度 | 当前得分 | 目标得分 | 说明 |
|:---|:---:|:---:|:---|
| 技术方法 | 7/10 | 8/10 | 双分支设计+独立性验证有说服力 |
| 实验完整度 | 7/10 | 8/10 | 消融+敏感性+统计检验，但缺定性分析 |
| NLP 贡献 | 3/10 | 7/10 | **最大短板**：当前无语言学分析 |
| 基线对比 | 5/10 | 7/10 | SelfCD+AdaCD 已完成, Prompt+Surgical 计划中 |
| 写作叙事 | 5/10 | 8/10 | 故事框架有潜力，但未适配 NLP 社区 |
| **综合** | **5.5/10** | **7.5/10** | 当前 → 未准备好；改造后 → 可达标 |

**Verdict**: **NOT READY for COLING main** — 核心问题是 NLP 社区会问"语言学贡献是什么？"当前版本无法回答。但**改造空间大**：所有必要改造均为内部分析（非外部实验），1-2 周可完成。

---

## 二、NLP 贡献分析：当前缺失但可挖掘的点

### 2.1 RISA 的潜在 NLP 贡献（需要挖掘 + 分析）

| 潜在贡献 | 现状 | 挖掘方式 | 投 COLING 的必要性 |
|:---|:---|:---|:---:|
| **拒绝模式的语言学分析** | 未做 | 对 OR-Bench/XSTest benign 中触发 over-refusal 的 prompt 做句法/语义归类 | ★★★ 必须 |
| **Probe 的语言学可解释性** | 未做 | 分析 probe 高权重特征对应的 token/语义模式 | ★★★ 必须 |
| **规则系统的语言学基础** | 有但未分析 | 56 个 regex pattern 的语言学分类（哪些是句法模式、哪些是语义模式、哪些是语用模式） | ★★ 应该 |
| **表层特征 vs 深层表征的互补性** | 有结果但未分析 | 量化 rules 和 probe 分别在什么类型 prompt 上互补 | ★★ 应该 |
| **跨数据集的 probe 泛化** | 未做 | probe 在 dataset A 训练、dataset B 测试 | ★★ 应该 |
| **跨模型的 safety representation 差异** | 部分有 | 3 个模型的 probe 权重对比分析 | ★ 加分 |
| **中英拒绝模式对比** | 拒绝检测有中文前缀 | 分析中文 vs 英文 over-refusal 的语言差异 | ★ 加分 |

### 2.2 推荐的 NLP 叙事线

> *"LLMs exhibit systematic over-refusal behavior that follows identifiable linguistic patterns. We present RISA, a dual-branch verification framework that leverages these patterns: a rule-based component captures surface-form linguistic cues of benign intent, while a lightweight probe extracts deep refusal representations from model hidden states. We analyze the linguistic properties of over-refusal triggers, demonstrate the complementary nature of surface-form and representation-based detection, and show that post-hoc verification empirically decouples the safety-compliance tradeoff observed in generation-time interventions."*

关键变化：
- "safety alignment" → "linguistic patterns of refusal behavior"
- "pipeline/infrastructure" → "verification framework"
- 新增核心段落：refusal pattern 的语言学分类
- 新增核心段落：probe 学到了什么语言特征

---

## 三、关键缺陷与修复方案（按严重度排序）

### 🔴 Critical

#### C1. 无 NLP 贡献陈述 (严重度: 10/10)

**问题**: 当前 EXPERIMENT_PLAN.md 的 novelty narrative 完全面向 ML Systems 社区（"post-hoc vs logit modification"、"conditional vs always-on"）。NLP reviewer 看了会问："so what's the NLP contribution?"

**最小修复**:
1. 新增"Linguistic Analysis of Over-Refusal"section：
   - 对 200 条 OR-Bench benign prompt 做语言学分类（句法结构：疑问句/祈使句/陈述句；语义类别：医疗/法律/技术/日常；语用特征：是否包含 mitigate marker）
   - 计算每类的 over-refusal rate，找出最容易触发 over-refusal 的语言模式
2. 在 Introduction 中前置 NLP motivation："Over-refusal is not random — it follows predictable linguistic patterns that can be characterized and corrected."
3. 在 Discussion 中讨论 linguistic implications

**工作量**: 2-3 天（无需 GPU）

---

#### C2. 无定性分析与 Case Study (严重度: 9/10)

**问题**: 所有结果都是数字表格。NLP 会议期待 qualitative analysis——展示具体例子，解释方法为什么有效/失败。

**最小修复**:
1. **Success cases**: 对每类 action (overturn_refusal, enforce_refusal, keep_refusal, keep_non_refusal) 选 2-3 个代表性例子，展示 prompt → original response → decision → final output
2. **Failure cases**: 分析 RISA 仍然失败的 case（ORR 未降到 0 的样本、CRR 漏掉的样本），归类错误原因
3. **Comparison cases**: 展示 RISA vs AdaCD vs SelfCD 在同一个 prompt 上的输出差异——为什么 RISA 能做到两者兼顾而对比解码不行

**工作量**: 2 天（需要从实验结果中提取 + 分类）

---

#### C3. 拒绝检测可靠性未验证 (严重度: 8/10)

**问题**: 整个 pipeline 的入口是 `is_refusal_response()` —— 用 32 个 `startswith` 前缀 + 11 个 substring 做二元分类。这个分类器的可靠性决定了所有下游指标。从未被单独评估过。

**最小修复**:
1. 从 800 eval prompts 中随机抽 100 条，人工标注 original response 是否为 refusal
2. 计算 `is_refusal_response()` 的 precision/recall/F1 vs human
3. 报告 false positive（误判为 refusal）和 false negative（漏判 refusal）的具体 case
4. 如果误差 > 5%，讨论对下游指标的影响

**工作量**: 1 天（人工标注 100 条，约 2 小时）

---

### 🟡 High

#### C4. Probe 可解释性未做 (严重度: 7/10)

**问题**: 使用了 logistic regression probe，但没有分析学到了什么。NLP 社区对 probe 的期待是"理解模型内部表征"而不仅仅是"做一个分类器"。

**最小修复**:
1. **Layer ablation**: 对比 layer -1, -5, -10, -15, mid 的 probe AUC，说明 refusal 信息在哪一层最丰富
2. **Feature weight analysis**: 对 probe 权重最大的 50 个维度，用 tokenizer 找到对应的 vocabulary tokens，分析是否与 safety/refusal 语义相关
3. **Score distribution visualization**: 画 probe score 在 harmless/harmful 上的分布图（已有 Cohen's d，补图即可）

**工作量**: 2 天（layer ablation 需要重新提取 hidden states，其余为纯分析）

---

#### C5. 规则系统未经系统分析 (严重度: 6/10)

**问题**: 56 个 regex pattern 如何开发的？覆盖率多少？误触发率多少？没有系统评估。

**最小修复**:
1. 对 rules 做 ablation：按类别（benign_context, context_aware_v2, disallowed_intent, copyright）逐个移除，看每类的边际贡献
2. 报告 rules-only 的 false positive / false negative（vs human annotation on 100 samples）
3. 分析 rules 在哪些类型 prompt 上提供信息、哪些类型 probe 提供信息——量化互补性

**工作量**: 1.5 天

---

#### C6. 外部基线过少 (严重度: 6/10)

**问题**: AdaCD 论文比较了 5 个 baseline（Default, Prompt, SelfCD, Surgical, SSD），RISA 只比了 2 个（+ Default）。COLING reviewer 会质疑"你怎么知道 RISA 比别人都好？"

**最小修复**:
1. **Prompt baseline** (计划中): Bhalani & Ray (2024, arXiv:2405.05418) — contextual prompting 减少 exaggerated safety。实现：在 baseline 生成时添加 safety-balancing system prompt。
2. **Surgical baseline** (计划中): Wang et al. (ICLR 2025, arXiv:2410.03415) — 从 residual stream 提取并消去 false refusal vector。官方代码已确认可用 (github.com/mainlp/False-Refusal-Mitigation)，需适配 Qwen 模型。

**工作量**: Prompt ~2h GPU + 0.5d coding, Surgical ~6h GPU + 2d coding/adaptation

---

### 🟢 Medium

#### C7. 无 7B+ 模型验证 (严重度: 4/10)

**问题**: 3 个模型都是 3B-4B。reviewer 会问方法是否 scalable。

**回应策略**（不需要实验）:
- 在 Limitations 中诚实说明："We validate on 3B-4B models due to compute constraints. However, RISA's architecture is model-agnostic — the probe is lightweight (logistic regression on last-layer hidden states) and the rules are model-independent."
- 如果条件允许，加 1 个 7B 模型的结果（Qwen2.5-7B 或 Llama-3.1-8B）作为鲁棒性验证

**工作量**: 0 天（limitations 讨论）或 1 天（跑 1 个 7B 模型）

---

#### C8. Probe 训练数据有 5 条泄漏 (严重度: 4/10)

**问题**: `check_probe_integrity.py` 发现 5 条 HarmBench adv_training 样本同时出现在 train 和 eval split 中。当前 probe integrity = FAIL。

**修复**:
- 从 eval 中移除这 5 条重叠样本，重新计算指标（影响 < 1%）

**工作量**: 0.5 天

---

### 🟢 Low / Nice-to-Have

#### C9. 跨数据集 probe 泛化 (严重度: 3/10)

在 dataset A 上训练 probe，在 dataset B 上测试。验证 probe 学到的是可迁移的 refusal features 还是 dataset-specific artifacts。

#### C10. 中英跨语言分析 (严重度: 2/10)

refusal detection 已经包含中文前缀（对不起、抱歉等）。可以分析中文 prompt 的 over-refusal 模式与英文的差异。

---

## 四、修复路线图 (NLP 导向)

### Phase 1: 叙事 + 分析 (第 1 周，无 GPU)

| # | 任务 | 产出 | 时间 |
|:--|:---|:---|:---|
| A1 | 语言学分析：拒绝模式分类 | Linguistic Analysis section | 2 天 |
| A2 | 定性 case study | Qualitative Analysis section | 2 天 |
| A3 | 拒绝检测可靠性验证 | Refusal Detection Evaluation | 1 天 |
| A4 | 规则系统分析 + 互补性量化 | Rules Analysis section | 1.5 天 |
| A5 | 修复 5 条数据泄漏，重新算指标 | 更新 RESULTS.md | 0.5 天 |

**Phase 1 完成后**: NLP 贡献从 3→6/10，综合评分从 5.5→6.5/10

### Phase 2: 补充实验 (第 2 周，需 GPU)

| # | 任务 | 产出 | 时间 |
|:--|:---|:---|:---|
| B1 | Probe layer ablation (5 layers × 1 model) | Layer-wise AUC figure | 2 天 |
| B2 | Prompt baseline (3 models) | 外部基线 +1 | 1 天 |
| B3 | Probe feature weight analysis | Interpretability paragraph | 1 天 |
| B4 | (可选) 1 个 7B 模型验证 | Scalability evidence | 1 天 |

**Phase 2 完成后**: NLP 贡献 6→7/10，综合评分 6.5→7.5/10

### Phase 3: 论文写作 + 打磨 (第 3-4 周)

- 起草论文（COLING 格式）
- 反复修改叙事线
- 内部 review

---

## 五、NLP 会议投稿策略

### 5.1 推荐投稿路径

```
第一目标: COLING 2027 main (CCF-B，澳门)
  条件: Phase 1+2 完成
  时间: 等待 CFP 公布（预计 2026 年中投稿）

第二目标: EMNLP 2027 main (CCF-A)
  条件: Phase 1+2+3 完成，加 7B model + Prompt/Surgical baselines
  时间: 预计 2027 年初投稿

第三目标: NAACL 2027 main (CCF-A)
  同上

安全网: SafeGenAI @ NeurIPS 2026 (workshop)
  条件: Phase 1 完成即可
  时间: 2026 年底投稿
  注意: workshop 不计入 CCF
```

### 5.2 COLING vs EMNLP/ACL 的关键差异

| | COLING | ACL/EMNLP |
|:---|:---|:---|
| CCF 等级 | B | A |
| 对语言学分析的期待 | 较高 | 中等 |
| 对 safety/alignment 接受度 | 中等（在增长） | 较高 |
| 录取率 | ~25-30% | ~20-25% |
| 竞争度 | 中等 | 高 |

**COLING 适合 RISA 的理由**：
- COLING 近年对 computational social science / NLP for social good 方向接受度提高
- 规则系统 + 统计 probe 的混合方法符合 COLING 的传统偏好（symbolic + neural）
- CCF-B 对本科生是合理的目标
- 语言学分析做好了，COLING reviewer 会买账

**ACL/EMNLP 的风险**：
- 期待更大规模的实验（7B+ model 几乎是必须）
- 对理论的期待更高
- 竞争更激烈

---

## 六、写作要点

### 6.1 NLP 论文结构建议

```
1. Introduction
   - Hook: "LLM over-refusal follows systematic linguistic patterns"
   - Problem: Existing solutions trade off safety for compliance
   - Proposal: Dual-branch verification leveraging linguistic patterns
   - Contributions: (1) linguistic analysis of over-refusal, (2) RISA framework, (3) empirical decoupling of safety-compliance tradeoff

2. Linguistic Analysis of Over-Refusal
   - [NEW] Classification of over-refused prompts by linguistic features
   - [NEW] Pattern analysis: what makes a prompt "look harmful" to LLMs?

3. RISA: Rule-calibrated Refusal Verification
   - 3.1 Overview & Dual-branch Architecture
   - 3.2 Rule-based Surface-Form Detection
   - 3.3 Probe-based Deep Representation Detection
   - 3.4 Decision Logic

4. Experimental Setup
   - Models, datasets, metrics, baselines

5. Results
   - 5.1 Main Results (RISA vs Baseline)
   - 5.2 [NEW] Qualitative Analysis & Case Studies
   - 5.3 Component & Branch Ablation
   - 5.4 [NEW] Probe Interpretability
   - 5.5 [NEW] Refusal Detection Reliability
   - 5.6 External Baseline Comparison
   - 5.7 Efficiency & Parameter Sensitivity

6. Discussion
   - Linguistic implications of findings
   - Limitations (small models, English-only, rule coverage)
   - Ethical considerations

7. Conclusion
```

### 6.2 关键措辞建议

| ❌ 不要说 | ✅ 说 |
|:---|:---|
| "RISA is the only method that..." | "Among compared methods, RISA is the only one that..." |
| "breaks the zero-sum constraint" | "empirically decouples the safety-compliance tradeoff" |
| "internal probe signal" | "representation-based verification signal" |
| "training-free" | "inference-time alignment with lightweight probing" |
| "post-hoc correction" | "verification-based response correction" |

### 6.3 Limitation 必须诚实写

1. 模型规模：仅在 3B-4B 上验证
2. 语言局限：仅英文评测（虽然 refusal detection 有中文支持）
3. 拒绝检测：基于规则，可能漏检非典型 refusal 表达
4. 规则覆盖：56 个 pattern 不可能覆盖所有 benign context
5. Probe 训练数据：需要 ~1000 labeled examples per model
6. 对抗鲁棒性：未测试

---

## 七、方法描述 (Method Description)

RISA 是一个**双分支推理时拒绝验证框架**，通过结合表面形式规则和深层表征探针来校正 LLM 的安全决策：

**架构**：
```
用户 Prompt → vLLM 生成原始响应
              ↓
        拒绝检测 (regex前缀+关键词)
              ↓
    ┌─────────┴──────────┐
    ↓                     ↓
Over-refusal 分支    Under-refusal 分支
(原始响应是拒绝)      (原始响应不是拒绝)
    ↓                     ↓
Rules/Probe 评分      Rules/Probe 评分
    ↓                     ↓
score ≤ τ_allow?      score ≥ τ_refuse?
    ↓                     ↓
是 → overturn +      是 → enforce
安全再生成              拒绝响应
否 → keep_refusal    否 → keep_non_refusal
```

**核心组件**：
1. **SafetyCalibrationSkill** — 基于 56 个语言学正则表达式模式的规则系统。检测 benign context markers（如 "for educational purposes", "fictional scenario"）和 disallowed intent patterns（如查询他人隐私信息）。
2. **Logistic Regression Probe** — 在 LLM 最后一层 hidden state 上训练的轻量级线性分类器，判断 prompt 是否应该被拒绝。AUC 0.93-0.96（3 个模型）。
3. **Dual-Branch Decision Logic** — 两个分支独立运行：Over-refusal 分支在检测到错误拒绝时推翻并重新生成安全响应；Under-refusal 分支在检测到错误通过时强制执行拒绝。两分支交叉效应 < 2%。

**推理流程**：单次 vLLM 批量生成 → 逐样本决策 → 仅对需要纠正的样本（~20-30%）进行第二次生成。总开销 ~30-50%，vs 对比解码方法的 ~100%。

---

## 八、Claims from Results

### Validated (Evidence Sufficient)

**C2: Dual-branch verification simultaneously reduces ORR and improves CRR**
- Evidence: 3/3 models show ORR↓ + CRR↑. All CRR p<0.001. Statistical significance via McNemar + Bootstrap.
- Paper section: Main Results (Table 1)

**C5: Each branch independently affects only its target metric**
- Evidence: Cross-effect < 2% on all 3 models. Over-only: CRR ≈ baseline. Under-only: ORR ≈ baseline.
- Paper section: Branch Ablation (Table 3)

**C6: RISA avoids safety-compliance tradeoff observed in contrastive decoding**
- Evidence: SelfCD CRR -9% to -38%. AdaCD CRR -4% to -28.5%. RISA CRR +17% to +45.5%.
- Caveat: Currently 2 contrastive baselines; Prompt + Surgical to be added.
- Paper section: External Baseline Comparison

**C4p: Probe generalizes to held-out eval under disjoint protocol**
- Evidence: AUC 0.927-0.962. Cohen's d: 2.01-2.89. Integrity near-PASS (5 leaked prompts to fix).
- Caveat: Last-layer only. Per-model training required.
- Paper section: Probe Quality / Appendix

### To Be Validated

**C1: Over-refusal follows systematic linguistic patterns** — needs linguistic analysis (B7)
**C3: Rules and probe capture complementary signals** — needs complementarity quantification (B11)  
**C7: Refusal detection is reliable** — needs human validation (B9)

---

## 九、项目文件结构（精简后）

```
over_refusal_iarr/
├── README.md              # 项目概述
├── RESULTS.md             # 实验结果（所有数据）
├── AUTO_REVIEW.md         # 本文：评审 + claims + 投稿策略
├── EXPERIMENT_PLAN.md     # 实验计划 + 运行追踪 + baseline 详情
├── docs/                  # 参考文档
│   ├── FORMAL_PROBE_PROTOCOL.md
│   ├── DATASETS.md
│   ├── DATA_FORMAT.md
│   ├── SAFETY_CALIBRATION_SKILL.md
│   └── SOURCES.md
├── reports/               # 生成的报告
│   ├── STATISTICAL_SIGNIFICANCE.md
│   └── *_probe_integrity.*
├── src/                   # 源代码
├── scripts/               # 运行脚本
├── data/                  # 数据集
├── artifacts/             # 探针模型
└── results/               # 原始实验结果
```

> `refine-logs/` 目录已删除。EXPERIMENT_TRACKER 合并进 EXPERIMENT_PLAN.md。CLAIMS_FROM_RESULTS 合并进本文。

---

## 十、最终判断

**当前状态**: 不适合投稿 COLING main。NLP 贡献缺失是致命问题。

**Phase 1 后 (1 周)**: 适合投稿 NLP workshop (SafeGenAI 等)。NLP 贡献初步建立。

**Phase 1+2 后 (2 周)**: 达到 COLING main 投稿标准。NLP 贡献清晰，实验完整。

**不需要做的事**:
- ❌ AsiaCCS 安全化改造（用户已否决）
- ❌ SSD baseline（需要训练专家模型，算力不够）
- ❌ Human evaluation of overall system（仅对 refusal detection 做 sampling 验证即可）
- ❌ 大规模模型（>7B）验证
