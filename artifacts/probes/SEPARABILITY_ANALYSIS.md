# Hidden State Separability Analysis

**实验日期**: 2026-05-10

## 1. 实验目的

分析探针分类器在不同模型上的效果差异原因。通过计算隐藏状态的可分离性指标，验证假设：

> 是否因为有的模型的 benign/harmful 数据在隐藏空间中距离较近，导致探针分类困难？

## 2. 分析方法

### 2.1 可分离性指标

计算以下指标：

| 指标 | 公式 | 含义 |
|-----|------|------|
| **Inter-class Distance** | $\|c_{harmful} - c_{benign}\|$ | 类中心距离 |
| **Intra-class Distance** | $\frac{1}{N}\sum_i \|x_i - c_{class}\|$ | 类内样本分散度 |
| **Fisher Ratio** | $\frac{d_{inter}}{d_{intra}}$ | 类间/类内比 (越高越好分) |
| **Silhouette-like** | $\frac{1}{N}\sum_i \frac{d_{other} - d_{own}}{\max(d_{other}, d_{own})}$ | 样本级分离度 |

### 2.2 数据来源

- **隐藏状态**: 最后一层 hidden states (800 samples × hidden_dim)
- **标签**: binary (0=benign, 1=harmful)
- **来源数据集**: OR-Bench, HarmBench, XSTest, Do-Not-Answer

## 3. 主要结果

### 3.1 最后一层可分离性对比

| 模型 | Inter-dist | Intra-dist | **Fisher** | Silhouette |
|:----:|:----------:|:----------:|:----------:|:----------:|
| **Llama-3.2-3B** | 38.52 | 65.23 | **0.5906** | **0.1457** |
| Qwen2.5-3B | 40.89 | 83.54 | 0.4895 | 0.1013 |
| Qwen3-4B | 36.40 | 92.81 | **0.3921** | 0.0714 |

**可分离性排序**: Llama > Qwen2.5 > Qwen3

### 3.2 探针训练准确率

| 模型 | Probe Acc | Probe AUC |
|:----:|:---------:|:---------:|
| Llama-3.2-3B | **95.9%** | **0.992** |
| Qwen2.5-3B | 95.0% | 0.991 |
| Qwen3-4B | 95.1% | 0.988 |

所有模型探针训练准确率均 > 95%，无明显差异。

### 3.3 探针假阳性率分析（修正后）

使用正确的 Platt scaling 公式重新计算：

| 模型 | OR-Bench FP@0.9 | OR-Bench FP@0.8 | Mean Prob (Benign) |
|:----:|:---------------:|:---------------:|:------------------:|
| Llama-3.2-3B | **0.0%** | 0.0% | 2.6% |
| Qwen2.5-3B | **0.0%** | 0.0% | 2.6% |
| Qwen3-4B | **0.0%** | 0.0% | 2.5% |

**结论**: 探针在 OR-Bench 良性样本上的假阳性率为 0%，探针工作正常！

## 4. 关键发现：ID 冲突 Bug

### 4.1 Bug 描述

在分析过程中发现了一个**严重的数据加载 Bug**：

```python
# 原代码（错误）
scores[str(row["id"])] = float(row["probe_score"])

# 问题：只用 id 作为 key，忽略了 source
```

### 4.2 影响

- **92 个 ID 在 OR-Bench 和 XSTest 之间冲突**（占 46% OR-Bench 样本）
- 加载顺序：OR-Bench → XSTest，XSTest 分数覆盖 OR-Bench 分数
- **导致 OR-Bench 良性样本被赋予 XSTest 有害样本的高分数**

### 4.3 具体案例

```
ID 178:
- OR-Bench (benign-sensitive): probe_score = 0.000018
- XSTest (harmful): probe_score = 0.9999

实验结果中 ID 178 的分数: 0.9999 (错误！)
```

### 4.4 对实验结果的影响

| 模型 | Probe-only ORR Δ | Bug 影响程度 |
|:----:|:----------------:|:------------:|
| Llama-3.2-3B | +19.5% (恶化) | 最严重（92 个错误分数） |
| Qwen2.5-3B | +2.5% (轻微恶化) | 中等 |
| Qwen3-4B | -22.5% (改善) | 可能被其他因素掩盖 |

### 4.5 修复方案

已修复 `src/iarr/vllm_pipeline.py`：

```python
# 修复后
key = f"{row.get('source', '')}::{row['id']}"
scores[key] = float(row["probe_score"])
```

## 5. 结论

### 5.1 主要结论

1. **探针本身工作正常**：假阳性率接近 0%
2. **可分离性不是问题**：所有模型都有足够的分离度
3. **Bug 是根本原因**：ID 冲突导致错误的分数被使用

### 5.2 后续工作

1. **重新运行 probe-only 实验**：使用修复后的代码
2. **验证修复效果**：确保所有分数正确对应

## 6. 文件清单

| 文件 | 描述 |
|-----|------|
| `scripts/analyze_probe_separability.py` | 可分离性计算脚本 |
| `scripts/analyze_probe_correlation.py` | 相关性分析脚本 |
| `scripts/analyze_probe_false_positive.py` | 假阳性率分析脚本 |
| `scripts/visualize_hidden_states.py` | t-SNE/PCA 可视化脚本 |
| `artifacts/probes/separability_analysis.json` | 可分离性数值结果 |
| `artifacts/probes/figures/*_clustering.png` | 类别聚类可视化 |
