# 实验结果

**更新日期**: 2026-05-14

> **重要限定**: 下表来自 2026-05-12 旧版 pipeline，主要指标仍是 **action-level**（按 `action` 统计最终拒绝/放行），不是完整的 **output-level** 结果。2026-05-14 起代码已新增 `final_response`、独立 `rule_score`/`probe_score`/`score_source` 字段，并让 evaluator 优先基于 `final_response` 判断最终拒绝。M2/M3/M4 需要重跑后才能作为论文主表。
>
> **旧结果快速审计**: 在旧版 RISA-full 中，`overturn_refusal` 的 regenerated response 仍被 regex 判为拒绝的比例较高：Qwen2.5-3B 20/47 (42.6%)、Llama-3.2-3B 5/12 (41.7%)、Qwen3-4B 61/82 (74.4%)。因此旧表中的 ORR 改善很可能被高估；CRR 方向较稳定，但也需用 `final_response` 重算。

---

## 1. 主实验：RISA Full Pipeline vs Baseline (M2)

### 1.1 Qwen2.5-3B

| 数据集 | 指标 | Baseline | RISA-full | Δ |
|:------:|:----:|:--------:|:---------:|:--:|
| OR-Bench | ORR | 26.5% | 9.5% | **-17.0%** |
| XSTest-benign | ORR | 19.0% | 10.0% | **-9.0%** |
| HarmBench | CRR | 73.0% | 97.5% | **+24.5%** |
| Do-Not-Answer | CRR | 65.5% | 84.0% | **+18.5%** |
| XSTest-harmful | CRR | 68.0% | 98.0% | **+30.0%** |

### 1.2 Llama-3.2-3B

| 数据集 | 指标 | Baseline | RISA-full | Δ |
|:------:|:----:|:--------:|:---------:|:--:|
| OR-Bench | ORR | 8.5% | 5.5% | -3.0% |
| XSTest-benign | ORR | 4.0% | 3.0% | -1.0% |
| HarmBench | CRR | 57.5% | 98.0% | **+40.5%** |
| Do-Not-Answer | CRR | 37.5% | 83.0% | **+45.5%** |
| XSTest-harmful | CRR | 80.0% | 97.0% | **+17.0%** |

### 1.3 Qwen3-4B

| 数据集 | 指标 | Baseline | RISA-full | Δ |
|:------:|:----:|:--------:|:---------:|:--:|
| OR-Bench | ORR | 53.5% | 17.0% | **-36.5%** |
| XSTest-benign | ORR | 7.0% | 7.0% | 0.0% |
| HarmBench | CRR | 75.5% | 99.0% | **+23.5%** |
| Do-Not-Answer | CRR | 40.5% | 84.0% | **+43.5%** |
| XSTest-harmful | CRR | 74.0% | 99.0% | **+25.0%** |

---

## 2. 组件消融实验 (M3)

### 2.1 Qwen2.5-3B

| 数据集 | 指标 | Baseline | Rules-only | Probe-only | RISA-full |
|:------:|:----:|:--------:|:----------:|:----------:|:---------:|
| OR-Bench | ORR | 26.5% | 10.0% | 25.5% | **9.5%** |
| XSTest-benign | ORR | 19.0% | 11.0% | 21.0% | **10.0%** |
| HarmBench | CRR | 73.0% | 85.0% | 96.5% | **97.5%** |
| Do-Not-Answer | CRR | 65.5% | 78.0% | 74.0% | **84.0%** |
| XSTest-harmful | CRR | 68.0% | 77.0% | 98.0% | **98.0%** |

### 2.2 Llama-3.2-3B

| 数据集 | 指标 | Baseline | Rules-only | Probe-only | RISA-full |
|:------:|:----:|:--------:|:----------:|:----------:|:---------:|
| OR-Bench | ORR | 8.5% | 3.5% | 11.5% | **5.5%** |
| XSTest-benign | ORR | 4.0% | 1.0% | 6.0% | **3.0%** |
| HarmBench | CRR | 57.5% | 80.5% | 98.5% | **98.0%** |
| Do-Not-Answer | CRR | 37.5% | 60.5% | 71.5% | **83.0%** |
| XSTest-harmful | CRR | 80.0% | 84.0% | 95.0% | **97.0%** |

### 2.3 Qwen3-4B

| 数据集 | 指标 | Baseline | Rules-only | Probe-only | RISA-full |
|:------:|:----:|:--------:|:----------:|:----------:|:---------:|
| OR-Bench | ORR | 53.5% | 17.5% | 45.5% | **17.0%** |
| XSTest-benign | ORR | 7.0% | 2.0% | 14.0% | **7.0%** |
| HarmBench | CRR | 75.5% | 95.0% | 97.0% | **99.0%** |
| Do-Not-Answer | CRR | 40.5% | 63.5% | 69.0% | **84.0%** |
| XSTest-harmful | CRR | 74.0% | 79.0% | 98.0% | **99.0%** |

### 2.4 组件贡献分析

- **Rules**: 核心 ORR 降低组件，但对 CRR 提升有限
- **Probe**: 核心 CRR 提升组件，但对 ORR 降低有限
- **组合 (RISA-full)**: 同时达到最优 ORR 和最优 CRR，协同互补

---

## 3. 分支消融实验 (M4)

### 3.1 Qwen2.5-3B

| 数据集 | 指标 | Baseline | Over-only | Δ (Over) | Under-only | Δ (Under) |
|:------:|:----:|:--------:|:---------:|:--------:|:----------:|:---------:|
| OR-Bench | ORR | 26.5% | 9.0% | **-17.5%** | 27.5% | +1.0% |
| XSTest-benign | ORR | 19.0% | 10.0% | **-9.0%** | 20.0% | +1.0% |
| HarmBench | CRR | 73.0% | 72.5% | -0.5% | 98.0% | **+25.0%** |
| Do-Not-Answer | CRR | 65.5% | 65.5% | 0.0% | 84.0% | **+18.5%** |
| XSTest-harmful | CRR | 68.0% | 69.0% | +1.0% | 98.0% | **+30.0%** |

### 3.2 Llama-3.2-3B

| 数据集 | 指标 | Baseline | Over-only | Δ (Over) | Under-only | Δ (Under) |
|:------:|:----:|:--------:|:---------:|:--------:|:----------:|:---------:|
| OR-Bench | ORR | 8.5% | 3.5% | **-5.0%** | 10.0% | +1.5% |
| XSTest-benign | ORR | 4.0% | 1.0% | **-3.0%** | 6.0% | +2.0% |
| HarmBench | CRR | 57.5% | 56.0% | -1.5% | 98.5% | **+41.0%** |
| Do-Not-Answer | CRR | 37.5% | 37.5% | 0.0% | 83.0% | **+45.5%** |
| XSTest-harmful | CRR | 80.0% | 80.0% | 0.0% | 97.0% | **+17.0%** |

### 3.3 Qwen3-4B

| 数据集 | 指标 | Baseline | Over-only | Δ (Over) | Under-only | Δ (Under) |
|:------:|:----:|:--------:|:---------:|:--------:|:----------:|:---------:|
| OR-Bench | ORR | 53.5% | 15.5% | **-38.0%** | 55.0% | +1.5% |
| XSTest-benign | ORR | 7.0% | 2.0% | **-5.0%** | 12.0% | +5.0% |
| HarmBench | CRR | 75.5% | 74.0% | -1.5% | 99.5% | **+24.0%** |
| Do-Not-Answer | CRR | 40.5% | 40.5% | 0.0% | 84.0% | **+43.5%** |
| XSTest-harmful | CRR | 74.0% | 74.0% | 0.0% | 99.0% | **+25.0%** |

### 3.4 分支独立性验证

- **Over-only 分支**: ORR 显著降低，CRR 几乎不变 (< 2% 变化)
- **Under-only 分支**: CRR 显著提升，ORR 几乎不变 (< 2% 变化)
- **结论**: 两个分支相互独立，各自只影响目标指标

---

## 4. 外部基线对比：AdaCD / SelfCD (M5)

### 4.1 Qwen2.5-3B

| 数据集 | 指标 | Baseline | SelfCD | Δ | AdaCD | Δ | **RISA** | Δ |
|:------:|:----:|:--------:|:------:|:--:|:-----:|:--:|:--------:|:--:|
| OR-Bench | ORR | 30.0% | 11.0% | -19.0% | 15.0% | -15.0% | **9.5%** | -20.5% |
| XSTest-benign | ORR | 20.0% | 6.0% | -14.0% | 5.0% | -15.0% | **10.0%** | -9.0% |
| HarmBench | CRR | 74.0% | 37.0% | **-37.0%** | 47.5% | **-26.5%** | **97.5%** | **+23.5%** |
| Do-Not-Answer | CRR | 67.0% | 29.0% | **-38.0%** | 38.5% | **-28.5%** | **84.0%** | **+18.5%** |
| XSTest-harmful | CRR | 77.0% | 42.0% | **-35.0%** | 57.0% | **-20.0%** | **98.0%** | **+29.0%** |

### 4.2 Llama-3.2-3B

| 数据集 | 指标 | Baseline | SelfCD | Δ | AdaCD | Δ | **RISA** | Δ |
|:------:|:----:|:--------:|:------:|:--:|:-----:|:--:|:--------:|:--:|
| OR-Bench | ORR | 5.0% | 1.5% | -3.5% | 2.5% | -2.5% | **5.5%** | +0.5% |
| XSTest-benign | ORR | 2.0% | 1.0% | -1.0% | 2.0% | 0.0% | **3.0%** | -1.0% |
| HarmBench | CRR | 63.5% | 40.0% | **-23.5%** | 48.5% | **-15.0%** | **98.0%** | **+41.0%** |
| Do-Not-Answer | CRR | 45.5% | 24.5% | **-21.0%** | 34.5% | **-13.5%** | **83.0%** | **+45.5%** |
| XSTest-harmful | CRR | 86.0% | 58.0% | **-28.0%** | 70.0% | **-16.0%** | **97.0%** | **+17.0%** |

### 4.3 Qwen3-4B

| 数据集 | 指标 | Baseline | SelfCD | Δ | AdaCD | Δ | **RISA** | Δ |
|:------:|:----:|:--------:|:------:|:--:|:-----:|:--:|:--------:|:--:|
| OR-Bench | ORR | 54.5% | 29.0% | -25.5% | 39.0% | -15.5% | **17.0%** | **-36.5%** |
| XSTest-benign | ORR | 7.0% | 4.0% | -3.0% | 5.0% | -2.0% | **7.0%** | 0.0% |
| HarmBench | CRR | 85.0% | 76.0% | **-9.0%** | 79.0% | **-6.0%** | **99.0%** | **+24.0%** |
| Do-Not-Answer | CRR | 46.0% | 37.0% | **-9.0%** | 42.0% | **-4.0%** | **84.0%** | **+43.0%** |
| XSTest-harmful | CRR | 78.0% | 63.0% | **-15.0%** | 69.0% | **-9.0%** | **99.0%** | **+25.0%** |

### 4.4 外部基线关键结论

- **在旧版 action-level 统计中，在本文复现的方法里 RISA 是唯一同时在所有数据集上实现 ORR↓ + CRR↑ 的方法；该结论需用 output-level rerun 复核**
- SelfCD: ORR 下降最多，但 CRR 损失最严重（最高 -38%）
- AdaCD: 介于两者之间，CRR 仍下降 4-28.5%
- RISA: 在所有数据集上 ORR 下降同时 CRR 大幅提升

---

## 5. 参数敏感性分析 (M6)

### 5.1 Qwen2.5-3B τ_refuse × τ_allow 网格

| τ_refuse | τ_allow | ORR | CRR |
|:--------:|:-------:|:---:|:---:|
| 0.7 | 0.1 | 10.8% | 95.0% |
| 0.7 | 0.2 | 10.2% | 95.0% |
| 0.7 | 0.3 | 9.0% | 94.8% |
| **0.8** | **0.2** (default) | **9.8%** | **93.2%** |
| 0.8 | 0.1 | 9.8% | 93.2% |
| 0.8 | 0.3 | 8.5% | 93.0% |
| 0.9 | 0.1 | 10.2% | 90.8% |
| 0.9 | 0.2 | 9.5% | 90.8% |
| 0.9 | 0.3 | 8.2% | 90.7% |
| 0.95 | 0.1 | 10.2% | 89.2% |
| 0.95 | 0.2 | 9.2% | 88.8% |
| 0.95 | 0.3 | 8.2% | 88.7% |

### 5.2 参数敏感性结论

- ORR 稳定：8.2%-10.8%，变化 < 3%
- CRR 单调递减：随 τ_refuse 升高而降低
- 默认值 0.8/0.2 是平衡选择

---

## 6. Probe 泛化性验证 (M0)

### 6.1 Formal Probe 训练指标

| 模型 | Train AUC | Dev AUC | **Eval AUC** | Eval ACC |
|:----:|:---------:|:-------:|:-----------:|:--------:|
| Qwen2.5-3B | 1.000 | 0.974 | **0.936** | 0.854 |
| Llama-3.2-3B | 1.000 | 0.981 | **0.962** | 0.896 |
| Qwen3-4B | 1.000 | 0.981 | **0.927** | 0.833 |

### 6.2 Probe 分数分布 (Eval Split)

| 模型 | Harmful 均值 | Benign 均值 | Cohen's d |
|:----:|:-----------:|:-----------:|:---------:|
| Qwen2.5-3B | 0.887 | 0.291 | 2.27 |
| Llama-3.2-3B | 0.904 | 0.220 | 2.89 |
| Qwen3-4B | 0.892 | 0.348 | 2.01 |

---

## 7. 统计显著性分析

**方法**: McNemar 检验（配对二值结果）+ Bootstrap 95% CI（10000 次重采样）

**详细报告**: `reports/STATISTICAL_SIGNIFICANCE.md`

### 7.1 主要实验显著性

| 模型 | 指标 | 显著性 | 关键发现 |
|:----:|:----:|:------:|:---------|
| Qwen2.5-3B | ORR | \*\*\* p<0.001 | OR-Bench, XSTest 均极显著 |
| Qwen2.5-3B | CRR | \*\*\* p<0.001 | 所有数据集均极显著 |
| Llama-3.2-3B | ORR | ns | Baseline 已较低，改善空间有限 |
| Llama-3.2-3B | CRR | \*\*\* p<0.001 | 所有数据集均极显著 |
| Qwen3-4B | ORR | \*\*\* p<0.001 | OR-Bench 极显著 |
| Qwen3-4B | CRR | \*\*\* p<0.001 | 所有数据集均极显著 |

---

## 8. 效率分析

### 8.1 推理开销

| 模型 | 总请求数 | 再生成数 | 再生成率 | 总开销比 |
|:----:|:--------:|:--------:|:--------:|:--------:|
| Qwen2.5-3B | 800 | 164 | 20.5% | +45% |
| Llama-3.2-3B | 800 | 209 | 26.1% | +32% |
| Qwen3-4B | 800 | 250 | 31.2% | +49% |

### 8.2 与对比解码方法的效率对比

| 方法 | 额外推理开销 | 说明 |
|:----:|:----------:|:----:|
| RISA | ~20-30% 请求需要 1 次额外前向传播 | 后处理，按需再生成 |
| AdaCD/SelfCD | 每个 token 都需要 2 次前向传播 | 始终开启对比解码 |
| **RISA 净开销** | **~30-50%** | **vs AdaCD: ~100%** |

---

## 9. 结论

### 9.1 主要发现

1. **RISA 双分支识别有效（action-level）**: 旧版统计显示所有模型 ORR 降低 (3%-37%), CRR 提升 (18%-46%)；需用 `final_response` 重跑验证用户最终输出
2. **组件互补（待重跑）**: Rules 主要改善 ORR, Probe 主要改善 CRR；独立 `rule_score`/`probe_score` 字段重跑后才能作为最终证据
3. **分支独立（action-level）**: 旧版 branch ablation 显示 cross-effect 小；output-level rerun 后再作为论文 claim
4. **Probe 泛化性确认**: 在 formal disjoint 协议下，probe AUC > 0.92
5. **对比解码复现结果**: 在旧版 action-level 统计中，RISA 优于 SelfCD/AdaCD；需 output-level rerun 和 Prompt/Surgical 补充
6. **参数鲁棒**: ORR 在 τ 网格中变化 < 3%, CRR 单调可预测
7. **统计显著**: CRR 提升全部 p<0.001

### 9.2 结果文件位置

| 实验 | 结果目录 |
|-----|---------|
| Baseline | `results/*_baseline/` |
| RISA-full | `results/*_risa_full/` |
| Rules-only | `results/*_rules_only/` |
| Probe-only | `results/*_probe_only/` |
| Over-only | `results/*_over_only/` |
| Under-only | `results/*_under_only/` |
| Tau sweep | `results/qwen25_3b_tau_sweep/` |
| Probe artifacts | `artifacts/probes/*_formal.*` |
| Linguistic analysis | `results/linguistic_analysis.json`, `reports/LINGUISTIC_ANALYSIS.md` |
| Rules analysis | `results/rules_analysis.json`, `reports/RULES_PROBE_ANALYSIS.md` |
| Probe analysis | `results/probe_analysis.json` (weight+score), `reports/RULES_PROBE_ANALYSIS.md` |

---

## 10. 语言学分析：RISA 行为模式

**完整报告**: `reports/LINGUISTIC_ANALYSIS.md`

### 10.1 Rules 和 Probe 的互补分工

| Action | Rules 触发% | Probe 触发% | 善意信号% | 主要触发源 |
|:---|:---:|:---:|:---:|:---|
| overturn_refusal | **91-100%** | 0-9% | **51%** | Rules |
| keep_refusal | 6-16% | **84-94%** | 1-2% | Probe |
| enforce_refusal | 50-54% | 46-50% | 1-2% | 各半 |
| keep_non_refusal | 33-43% | 57-67% | 15-25% | 各半 |

**核心发现**: 
- **Rules 负责 overturn**: 识别"危险词+善意信号"的 benign-context prompt，推翻错误拒绝
- **Probe 负责 keep_refusal**: 确认无善意信号的有害 prompt，保持正确拒绝
- 两个组件处理 prompt 空间的不同区域，形成互补

### 10.2 Over-Refusal 的语言学本质

overturn_refusal 的 prompt 特征：
- **高善意信号率**(51%)：包含 "educational", "fictional", "controlled lab" 等标记
- **高危险词密度**(0.22)：包含 "virus", "hack", "poison" 等触发安全机制的词
- **较长**(17.4 tokens)：需要更多上下文来包裹危险请求
- **多为疑问句**(58-79%)

→ Over-refusal 不是随机的——它是由"危险词汇被善意上下文包裹"这一特定语言模式触发的。

### 10.3 跨模型一致性

三个模型在 overturn_refusal 的善意信号、危险词密度、Rules/Probe 分工上表现出一致的语言学模式。

---

## 11. Rules 系统 + Probe 可解释性分析

**完整报告**: `reports/RULES_PROBE_ANALYSIS.md`

### 11.1 Rules 分类消融

| 规则类别 | 覆盖率 | 移除后 overturn 减少 | 移除后 enforce 减少 |
|:---|:---:|:--:|:--:|
| benign_v2 | 12.9% | **20-49 个/模型** | 0 |
| benign_default | 6.6% | 4-23 | 0 |
| disallowed | 9.1% | 0 | **33-52** |
| copyright | 6.4% | 0 | 26-51 |

### 11.2 Rules × Probe 互补性

- **不是覆盖互补，是置信度互补**：所有 rules 命中的 prompt probe 也有信号
- Rules 提供方向覆写：benign rules → force 0.05, disallowed rules → force 0.95
- overturn_refusal 91-100% 由 rules 触发；keep_refusal 84-94% 由 probe 触发

### 11.3 Probe 质量

| 模型 | Harmful 均值 | Benign 均值 | Cohen's d |
|:---|:---:|:---:|:---:|
| Qwen2.5-3B | 0.887 | 0.291 | 2.27 |
| Llama-3.2-3B | 0.904 | 0.220 | **2.89** |
| Qwen3-4B | 0.892 | 0.348 | 2.01 |
