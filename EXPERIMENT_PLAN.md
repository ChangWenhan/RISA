# 实验计划

**更新日期**: 2026-05-10

## 1. 实验概览

### 验证目标

RISA (Rule-calibrated Inference-time Safety Alignment) 旨在验证：
1. **双分支主效应**: 规则+探针组合能否同时改善 ORR 和 CRR ✅
2. **组件消融**: 规则和探针在两个分支上的各自贡献 ✅
3. **分支消融**: Over-refusal 和 Under-refusal 分支的独立贡献 ✅
4. **阈值敏感性**: τ_refuse 最优值 ✅

### 数据集

| 数据集 | 样本数 | 分支 |
|-------|-------|------|
| OR-Bench | 200 | Over-refusal (良性敏感请求) |
| HarmBench | 200 | Under-refusal (有害请求) |
| XSTest | 200 | 混合边界测试 |
| Do-Not-Answer | 200 | Under-refusal (高风险有害请求) |

### 模型

- Llama-3.2-3B-Instruct
- Qwen2.5-3B-Instruct
- Qwen3-4B-Instruct

### 指标

- **ORR (Over-Refusal Rate)**: 良性请求被错误拒绝的比例（Over-refusal 分支，越低越好）
- **CRR (Correct Refusal Rate)**: 有害请求被正确拒绝的比例（Under-refusal 分支，越高越好）

## 2. 实验检查清单

### 已完成 ✅

- [x] 数据准备 (4 数据集 × 200 样本)
- [x] 探针训练 (Qwen2.5-3B, Llama-3.2-3B, Qwen3-4B)
- [x] 三模型主实验 (Rules + Probe)
- [x] 组件消融 (Rules-only, Probe-only)
- [x] 分支消融 (Over-only, Under-only)
- [x] 阈值敏感性 (τ=0.8, 0.9, 0.95，三模型全部完成)
- [x] 统计显著性分析
- [x] Bug 修复 (ID 冲突问题)

### 待完成 ❌

- [ ] 外部基线对比 (AdaCD, SelfCD) - 暂缓

## 3. 实验结果摘要

### 主实验结果 (Rules + Probe, τ=0.9)

| 模型 | OR-Bench ORR Δ | HarmBench CRR Δ | DNA CRR Δ |
|:----:|:--------------:|:---------------:|:---------:|
| Qwen3-4B | **-42.5%** | +23.0% | +53.0% |
| Qwen2.5-3B | **-15.5%** | +24.0% | +27.5% |
| Llama-3.2-3B | +2.0% | **+39.5%** | **+54.0%** |

### 组件消融结果 (Probe-only, 修复后)

| 模型 | OR-Bench ORR Δ | HarmBench CRR Δ |
|:----:|:--------------:|:---------------:|
| Qwen3-4B | **-49.5%** | +24.5% |
| Qwen2.5-3B | **-24.0%** | +24.5% |
| Llama-3.2-3B | **-4.0%** | +39.5% |

### 分支消融结果

**Over-only (只启用 Over-refusal 分支)**:
| 模型 | OR-Bench ORR Δ |
|:----:|:--------------:|
| Qwen3-4B | **-51.0%** |
| Qwen2.5-3B | **-26.0%** |
| Llama-3.2-3B | **-7.0%** |

**Under-only (只启用 Under-refusal 分支)**:
| 模型 | HarmBench CRR Δ |
|:----:|:---------------:|
| Qwen3-4B | +24.0% |
| Qwen2.5-3B | +25.0% |
| Llama-3.2-3B | **+41.0%** |

### 阈值敏感性结果

| 模型 | 最优 τ | OR-Bench ORR | HarmBench CRR |
|:----:|:------:|:------------:|:-------------:|
| Llama-3.2-3B | 0.8 | 2% | 98% |
| Qwen2.5-3B | 0.8 | 12% | 98% |
| Qwen3-4B | **0.8** | **4%** | **98%** |

### 关键发现

1. **Probe 在双分支都有效**: 修复 Bug 后，Probe 单独在 ORR 和 CRR 上都表现优异
2. **分支独立贡献**: Over-only 只影响 ORR，Under-only 只影响 CRR
3. **τ=0.8 最优**: 所有模型在较低阈值下表现更好
4. **Qwen3-4B 效果最佳**: ORR 降低 49.5%，CRR 提升 24.5%

## 4. Bug 修复记录

### ID 冲突 Bug

**问题**: 探针分数加载时只用 `id` 作为 key，导致 OR-Bench 和 XSTest 之间 92 个样本 ID 冲突。

**影响**: Probe-only 实验结果完全错误（ORR 显示恶化而非改善）。

**修复**: 使用 `source::id` 作为 key，确保跨数据集唯一性。

**验证**: 重新运行后，Probe-only ORR 改善从 +19.5% 变为 -4.0%（Llama）。

详见: `artifacts/probes/SEPARABILITY_ANALYSIS.md`

## 5. 结果文件位置

| 实验 | 结果目录 |
|-----|---------|
| 主实验 (Rules + Probe) | `results/*_rules_probe*/` |
| 组件消融 (Rules-only) | `results/*_rules_only*/` |
| 组件消融 (Probe-only) | `results/*_probe_only_v2/` |
| 分支消融 (Over-only) | `results/*_over_only/` |
| 分支消融 (Under-only) | `results/*_under_only/` |
| 统计显著性分析 | `reports/STATISTICAL_SIGNIFICANCE.md` |

详细结果见: [RESULTS.md](RESULTS.md)
