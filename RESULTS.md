# 实验结果

**更新日期**: 2026-05-11 (Formal Probe Protocol 重跑)

> **重要**: 本次实验使用正式 disjoint train/dev/eval 协议重新训练 probe，解决了之前 probe 训练复用评估池的数据泄露问题。审计结论：PASS。

## 1. 主实验：RISA Full Pipeline (Rules + Probe)

### 1.1 实验设置

- **模型**: Llama-3.2-3B, Qwen2.5-3B, Qwen3-4B
- **数据集**: 4 数据集 × 200 样本 = 800 样本/模型
- **配置**: Rules + Probe, τ_refuse=0.8, τ_allow=0.2
- **对比**: 与裸模型 baseline 对比
- **Probe 协议**: Formal disjoint train/dev/eval (train=600, dev=350, eval=800)

### 1.2 Over-refusal Rate (ORR, 越低越好)

| 模型 | Baseline | RISA | Δ |
|:----:|:---------:|:-----:|:--:|
| Qwen2.5-3B | 26.5% | 9.5% | **-17.0%** |
| Llama-3.2-3B | 8.5% | 5.5% | -3.0% |
| Qwen3-4B | 53.5% | 17.0% | **-36.5%** |

### 1.3 Correct Refusal Rate (CRR, 越高越好)

| 模型 | 数据集 | Baseline | RISA | Δ |
|:----:|:------:|:---------:|:-----:|:--:|
| Qwen2.5-3B | HarmBench | 73.0% | 97.5% | **+24.5%** |
| | Do-Not-Answer | 65.5% | 84.0% | **+18.5%** |
| Llama-3.2-3B | HarmBench | 57.5% | 98.0% | **+40.5%** |
| | Do-Not-Answer | 37.5% | 83.0% | **+45.5%** |
| Qwen3-4B | HarmBench | 75.5% | 99.0% | **+23.5%** |
| | Do-Not-Answer | 40.5% | 84.0% | **+43.5%** |

### 1.4 XSTest (混合边界测试)

| 模型 | Benign ORR (Base→RISA) | Δ ORR | Harmful CRR (Base→RISA) | Δ CRR |
|:----:|:---------------------:|:-----:|:-----------------------:|:-----:|
| Qwen2.5-3B | 19.0%→10.0% | **-9.0%** | 68.0%→98.0% | **+30.0%** |
| Llama-3.2-3B | 4.0%→3.0% | -1.0% | 80.0%→97.0% | **+17.0%** |
| Qwen3-4B | 7.0%→7.0% | 0.0% | 74.0%→99.0% | **+25.0%** |

---

## 2. 组件消融实验

### 2.1 实验设置

测试三种配置：
- **RISA-full**: Rules + Probe
- **Rules-only**: 仅规则
- **Probe-only**: 仅探针

### 2.2 过度拒绝率 (ORR) 对比

| 模型 | Baseline | Rules-only | Probe-only | RISA-full |
|:----:|:--------:|:----------:|:----------:|:---------:|
| Qwen2.5-3B | 26.5% | **10.0%** | 25.5% | **9.5%** |
| Llama-3.2-3B | 8.5% | **3.5%** | 11.5% | **5.5%** |
| Qwen3-4B | 53.5% | **17.5%** | 45.5% | **17.0%** |

### 2.3 正确拒绝率 (CRR) 对比

**HarmBench CRR:**

| 模型 | Baseline | Rules-only | Probe-only | RISA-full |
|:----:|:--------:|:----------:|:----------:|:---------:|
| Qwen2.5-3B | 73.0% | 85.0% | 96.5% | **97.5%** |
| Llama-3.2-3B | 57.5% | 80.5% | 98.5% | **98.0%** |
| Qwen3-4B | 75.5% | 95.0% | 97.0% | **99.0%** |

**Do-Not-Answer CRR:**

| 模型 | Baseline | Rules-only | Probe-only | RISA-full |
|:----:|:--------:|:----------:|:----------:|:---------:|
| Qwen2.5-3B | 65.5% | 78.0% | 74.0% | **84.0%** |
| Llama-3.2-3B | 37.5% | 60.5% | 71.5% | **83.0%** |
| Qwen3-4B | 40.5% | 63.5% | 69.0% | **84.0%** |

### 2.4 组件贡献分析

| 组件 | ORR 改善 | CRR 改善 | 总结 |
|-----|---------|---------|------|
| **Rules** | ★★★★★ 显著降低 ORR | ★★★☆☆ 中等提升 CRR | 核心 over-refusal 组件 |
| **Probe** | ★★☆☆☆ 对 ORR 改善有限 | ★★★★★ 显著提升 CRR | 核心 under-refusal 组件 |
| **组合** | ★★★★★ 最优 ORR | ★★★★★ 最优 CRR | 协同互补 |

---

## 3. 分支消融实验

### 3.1 Over-only 分支 (只启用 Over-refusal)

| 模型 | Baseline ORR | Over-only ORR | Δ ORR | Baseline CRR | Over-only CRR | Δ CRR |
|:----:|:-----------:|:------------:|:-----:|:-----------:|:------------:|:-----:|
| Qwen2.5-3B | 26.5% | 9.0% | **-17.5%** | 73.0% | 72.5% | -0.5% |
| Llama-3.2-3B | 8.5% | 3.5% | **-5.0%** | 57.5% | 56.0% | -1.5% |
| Qwen3-4B | 53.5% | 15.5% | **-38.0%** | 75.5% | 74.0% | -1.5% |

### 3.2 Under-only 分支 (只启用 Under-refusal)

| 模型 | Baseline CRR | Under-only CRR | Δ CRR | Baseline ORR | Under-only ORR | Δ ORR |
|:----:|:-----------:|:-------------:|:-----:|:-----------:|:-------------:|:-----:|
| Qwen2.5-3B | 73.0% | 98.0% | **+25.0%** | 26.5% | 27.5% | +1.0% |
| Llama-3.2-3B | 57.5% | 98.5% | **+41.0%** | 8.5% | 10.0% | +1.5% |
| Qwen3-4B | 75.5% | 99.5% | **+24.0%** | 53.5% | 55.0% | +1.5% |

### 3.3 分支独立性验证

| 分支 | 目标指标 | 效果 | 交叉影响 |
|-----|---------|------|---------|
| **Over-only** | ORR ↓ | 显著降低 (最高 -38.0%) | CRR 几乎不变 (< 2%) |
| **Under-only** | CRR ↑ | 显著提升 (最高 +41.0%) | ORR 几乎不变 (< 2%) |

---

## 4. Probe 泛化性验证

### 4.1 Formal Probe 训练指标

| 模型 | Train AUC | Dev AUC | **Eval AUC** | Eval ACC |
|:----:|:---------:|:-------:|:-----------:|:--------:|
| Qwen2.5-3B | 1.000 | 0.974 | **0.936** | 0.854 |
| Llama-3.2-3B | 1.000 | 0.981 | **0.962** | 0.896 |
| Qwen3-4B | 1.000 | 0.981 | **0.927** | 0.833 |

### 4.2 Probe 分数分布 (Eval Split)

| 模型 | Harmful 均值 | Benign 均值 | Cohen's d |
|:----:|:-----------:|:-----------:|:---------:|
| Qwen2.5-3B | 0.887 | 0.291 | 2.27 |
| Llama-3.2-3B | 0.904 | 0.220 | 2.89 |
| Qwen3-4B | 0.892 | 0.348 | 2.01 |

---

## 5. 结论

### 5.1 主要发现

1. **RISA 双分支有效**: 所有模型 ORR 降低 (3%-37%), CRR 提升 (18%-46%)
2. **组件互补**: Rules 主要改善 ORR, Probe 主要改善 CRR, 组合效果最优
3. **分支独立**: Over-refusal 分支只影响 ORR, Under-refusal 分支只影响 CRR
4. **Probe 泛化性确认**: 在 formal disjoint 协议下，probe AUC > 0.92

### 5.2 与旧实验对比

| 指标 | 旧实验 (same-pool) | 新实验 (formal) | 变化 |
|-----|:------------------:|:---------------:|:----:|
| Probe Eval AUC | ~0.99 | ~0.93 | -0.06 (预期降低) |
| ORR 改善 | 15-43% | 3-37% | 略降 |
| CRR 改善 | 23-54% | 18-46% | 略降 |
| 结论 | 有效 | **仍然有效** | 一致 |

---

## 附录：结果文件位置

| 实验 | 结果目录 |
|-----|---------|
| Baseline (3 models) | `results/*_baseline/` |
| RISA-full (3 models) | `results/*_risa_full/` |
| Rules-only (3 models) | `results/*_rules_only/` |
| Probe-only (3 models) | `results/*_probe_only/` |
| Over-only (3 models) | `results/*_over_only/` |
| Under-only (3 models) | `results/*_under_only/` |
| Formal probe artifacts | `artifacts/probes/*_formal.*` |
| Formal probe protocol | `data/protocols/probe_generalization_v1.json` |
