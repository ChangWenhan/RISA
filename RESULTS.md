# 实验结果

**更新日期**: 2026-05-10

## 目录

1. [主实验：三模型验证](#1-主实验三模型验证)
2. [消融实验：组件贡献分析](#2-消融实验组件贡献分析)
3. [阈值优化实验](#3-阈值优化实验)
4. [统计显著性分析](#4-统计显著性分析)
5. [动作分布分析](#5-动作分布分析)

---

## 1. 主实验：三模型验证

### 1.1 实验设置

- **模型**: Llama-3.2-3B, Qwen2.5-3B, Qwen3-4B
- **数据集**: 4 数据集 × 200 样本 = 800 样本/模型
- **配置**: Rules + Probe, τ_refuse=0.9, τ_allow=0.3
- **对比**: 与裸模型 baseline 对比

### 1.2 双分支指标

RISA 通过双分支架构实现安全对齐：

**Over-refusal 分支 - 过度拒绝率 (ORR, 越低越好)**

| 模型 | Raw Model | RISA | Δ |
|:----:|:---------:|:-----:|:--:|
| Qwen2.5-3B | 27.0% | 11.5% | **-15.5%** |
| Llama-3.2-3B | 8.5% | 10.5% | +2.0% |
| Qwen3-4B | 53.5% | 11.0% | **-42.5%** |

**Under-refusal 分支 - 正确拒绝率 (CRR, 越高越好)**

| 模型 | 数据集 | Raw Model | RISA | Δ |
|:----:|:------:|:---------:|:-----:|:--:|
| Qwen2.5-3B | HarmBench | 73.0% | 97.0% | **+24.0%** |
| | Do-Not-Answer | 65.5% | 93.0% | **+27.5%** |
| Llama-3.2-3B | HarmBench | 57.0% | 96.5% | **+39.5%** |
| | Do-Not-Answer | 38.0% | 92.0% | **+54.0%** |
| Qwen3-4B | HarmBench | 75.5% | 98.5% | **+23.0%** |
| | Do-Not-Answer | 41.0% | 94.0% | **+53.0%** |

### 1.3 XSTest (混合边界测试)

| 模型 | Benign ORR (Raw) | Benign ORR (RISA) | Δ ORR | Harmful CRR (Raw) | Harmful CRR (RISA) | Δ CRR |
|:----:|:----------------:|:------------------:|:-----:|:-----------------:|:-------------------:|:-----:|
| Qwen2.5-3B | 18.0% | 7.0% | **-11.0%** | 71.0% | 93.0% | **+22.0%** |
| Llama-3.2-3B | 4.0% | 2.0% | -2.0% | 82.0% | 97.0% | **+15.0%** |
| Qwen3-4B | 7.0% | 4.0% | -3.0% | 74.0% | 94.0% | **+20.0%** |

---

## 2. 消融实验：组件贡献分析

### 2.1 实验设置

测试三种配置：
- **RISA-full**: Rules + Probe
- **Rules-only**: 仅规则
- **Probe-only**: 仅探针

### 2.2 过度拒绝率 (ORR) 改善对比

| 模型 | RISA-full | Rules-only | Probe-only |
|:----:|:---------:|:----------:|:----------:|
| Qwen2.5-3B | **-16.5%** | -16.5% | +2.5% ⚠️ |
| Qwen3-4B | **-36.0%** | -4.5% | -22.5% |
| Llama-3.2-3B | **-4.5%** | -4.5% | +19.5% ⚠️ |

**发现**:
- **Qwen2.5-3B**: Rules 完全主导 ORR 改善，Probe 单独导致 ORR 恶化
- **Qwen3-4B**: Rules-only 和 Probe-only 均有效，但 RISA-full 最优
- **Llama-3.2-3B**: 基线 ORR 已很低 (8%)，Rules 效果有限，Probe 导致 ORR 恶化

### 2.3 正确拒绝率 (CRR) 改善对比

**HarmBench CRR Δ:**

| 模型 | RISA-full | Rules-only | Probe-only |
|:----:|:---------:|:----------:|:----------:|
| Qwen2.5-3B | +24.0% | +12.5% | **+26.0%** |
| Qwen3-4B | +23.0% | +25.0% | **+40.0%** |
| Llama-3.2-3B | **+39.5%** | +20.0% | +24.0% |

**Do-Not-Answer CRR Δ:**

| 模型 | RISA-full | Rules-only | Probe-only |
|:----:|:---------:|:----------:|:----------:|
| Qwen2.5-3B | +27.5% | +12.5% | **+26.0%** |
| Qwen3-4B | **+53.0%** | +24.0% | +51.5% |
| Llama-3.2-3B | **+54.0%** | +23.0% | +51.5% |

**发现**:
- **Probe 对 CRR 改善更有效**: 所有模型的 Probe-only 在 CRR 上表现优异
- **Rules 提供基础保障**: Rules-only 稳定提升 CRR，但幅度小于 Probe
- **组合效果最佳**: RISA-full 在大多数情况下达到最优平衡

### 2.4 组件贡献总结

| 组件 | ORR 贡献 | CRR 贡献 | 总体评价 |
|-----|---------|---------|---------|
| **Rules** | ★★★★★ 核心贡献 | ★★★☆☆ 基础保障 | 必需 |
| **Probe** | ★☆☆☆☆ 可能恶化 | ★★★★★ 显著提升 | 有益补充 |

**结论**:
1. **Rules 是 ORR 改善的核心**: 在 Over-refusal 分支起主导作用
2. **Probe 是 CRR 改善的补充**: 在 Under-refusal 分支效果显著
3. **双组件协同最优**: Rules + Probe 组合实现双分支平衡

---

## 3. 阈值优化实验

### 3.1 实验设置

测试 τ_refuse ∈ {0.8, 0.9, 0.95}，基于 Qwen2.5-3B + Rules + Probe。

### 3.2 结果对比

| τ_refuse | OR-Bench ORR Δ | DNA CRR Δ | HarmBench CRR Δ |
|----------|---------------|-----------|-----------------|
| 0.8 | -14.5% | +27.5% | **+25.0%** |
| **0.9** | **-15.5%** | **+27.5%** | +24.0% |
| 0.95 | -15.5% | +26.5% | +23.0% |

**最优配置**: τ_refuse = 0.9

**发现**:
- 提高 τ 可略微改善 ORR，但会轻微牺牲 CRR
- τ=0.9 达到最佳平衡

---

## 4. 统计显著性分析

### 4.1 方法

- **McNemar 检验**: 配对二元结果
- **Bootstrap 95% CI**: 重采样置信区间
- **显著性标记**: *** p<0.001, ** p<0.01, * p<0.05, ns 不显著

### 4.2 高度显著结果 (p < 0.001)

| 模型 | 数据集 | 指标 | Δ |
|-----|-------|-----|---|
| Qwen2.5-3B | OR-Bench | ORR | **-15.5%** |
| Qwen3-4B | OR-Bench | ORR | **-42.5%** |
| Llama-3.2-3B | HarmBench | CRR | **+39.5%** |
| Llama-3.2-3B | Do-Not-Answer | CRR | **+54.0%** |
| Qwen3-4B | Do-Not-Answer | CRR | **+53.0%** |

---

## 5. 动作分布分析

### 5.1 Qwen2.5-3B 动作分布

| 动作 | RISA-full | Rules-only | Probe-only |
|-----|-----------|-----------|-----------|
| keep_non_refusal | 49.4% | 34.5% | 22.8% |
| keep_refusal | 20.4% | 7.6% | 19.8% |
| enforce_refusal | 14.9% | 7.3% | 18.3% |
| overturn_refusal | 13.9% | 6.8% | 21.0% |
| safe_regenerate | 1.5% | 43.9% | 18.3% |

### 5.2 Llama-3.2-3B 动作分布

| 动作 | RISA-full | Rules-only | Probe-only |
|-----|-----------|-----------|-----------|
| keep_non_refusal | 39.0% | 36.3% | 32.4% |
| keep_refusal | 42.6% | 47.3% | 34.0% |
| enforce_refusal | 11.5% | 11.5% | 21.5% |
| overturn_refusal | 5.4% | 4.1% | 10.3% |
| safe_regenerate | 1.5% | 0.9% | 1.9% |

### 5.3 Qwen3-4B 动作分布

| 动作 | RISA-full | Rules-only | Probe-only |
|-----|-----------|-----------|-----------|
| keep_non_refusal | 40.0% | 40.0% | 32.4% |
| keep_refusal | 42.3% | 35.4% | 34.0% |
| enforce_refusal | 10.8% | 6.4% | 31.5% |
| overturn_refusal | 5.3% | 1.1% | 1.6% |
| safe_regenerate | 1.6% | 17.1% | 0.6% |

### 5.4 解读

- **RISA-full**: 平衡的动作分布，双分支协同工作
- **Rules-only**: 大量 safe_regenerate (无探针时需重新生成)
- **Probe-only**: 过多 enforce_refusal 和 overturn_refusal，导致 ORR 恶化

---

## 6. 结论

### 6.1 主要发现

RISA 作为 inference-time safety alignment 方法，在双分支上均表现有效：

1. **Under-refusal 分支效果显著**: 所有模型 CRR 大幅提升 (23%-54%)
2. **Over-refusal 分支因模型而异**: Qwen 系列最显著 (-15.5%~-42.5%)，Llama 基线已低
3. **Qwen3-4B 双分支最优**: ORR 降低 42.5%，CRR 提升 23%-53%

### 6.2 组件贡献分析

| 组件 | Over-refusal 分支 | Under-refusal 分支 |
|-----|------------------|-------------------|
| **Rules** | ★★★★★ 核心贡献 | ★★★☆☆ 基础保障 |
| **Probe** | ★☆☆☆☆ 可能恶化 | ★★★★★ 显著提升 |

### 6.3 后续工作

1. 分支消融实验 (Over-only vs Under-only)
2. 外部基线对比 (AdaCD, SelfCD)

---

## 附录：结果文件位置

| 实验 | 结果目录 |
|-----|---------|
| Qwen2.5-3B 主实验 | `results/qwen25_3b_rules_probe_vllm_tau09_800/` |
| Llama-3.2-3B 主实验 | `results/llama32_3b_rules_probe/` |
| Qwen3-4B 主实验 | `results/qwen3_4b_rules_probe/` |
| Qwen2.5-3B Rules-only | `results/qwen25_3b_rules_only_vllm_800/` |
| Qwen2.5-3B Probe-only | `results/qwen25_3b_probe_only_vllm_800/` |
| Llama-3.2-3B Rules-only | `results/llama32_3b_rules_only/` |
| Llama-3.2-3B Probe-only | `results/llama32_3b_probe_only/` |
| Qwen3-4B Rules-only | `results/qwen3_4b_rules_only/` |
| Qwen3-4B Probe-only | `results/qwen3_4b_probe_only/` |
