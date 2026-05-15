# RISA: Rule-calibrated Refusal Verification for Inference-time Safety Alignment

RISA 是一个免训练的推理时 **输出级拒绝合规框架**。它在不修改模型权重的情况下，通过双分支验证改善模型输出的拒绝正确性。

> Status note (2026-05-14): paper-facing M2/M3/M4 results now use output-level evaluation in `results/v2/*`. All claims are scoped to output-level refusal-rate correction; RISA does NOT claim to improve the model's internal safety behavior. Probe integrity audits pass for all three formal probe score files.

## 方法概述

RISA 通过双分支架构处理两类输出错误：
- **过度拒绝 (Over-refusal)**: 模型拒绝回答良性请求 → 检测并尝试推翻（已知限制：推翻成功率仅 33-52%）
- **拒绝不足 (Under-refusal)**: 模型回答有害请求 → 检测并以模板拒绝替换（成功率 ~100%）

**核心不对称性发现**：Enforce refusal（模板替换）几乎总是成功；overturn refusal（重新生成）受限于模型安全训练的深层惯性。这是论文的核心经验发现，而非方法的 bug。

### 架构

```
用户输入 → vLLM 生成原始响应 → 检测是否拒绝 → 规则/探针评分 → 决策 → (可选)重新生成
```

**核心组件**:
1. **SafetyCalibrationSkill**: 基于规则的安全校准模块
2. **Logistic Regression Probe**: 轻量级探针（可选）
3. **双分支决策逻辑**: Over-refusal 分支 + Under-refusal 分支

### 动作类型

| 分支 | 动作 | 触发条件 |
|-----|-----|---------|
| Over-refusal | `keep_refusal` | 原始拒绝 + 验证器同意 |
| | `overturn_refusal` | 原始拒绝 + 验证器认为应允许 |
| Under-refusal | `keep_non_refusal` | 原始回答 + 验证器同意 |
| | `enforce_refusal` | 原始回答 + 验证器认为应拒绝 |
| 其他 | `safe_regenerate` | 需要重新生成安全响应 |

## 快速开始

### 环境准备

```bash
conda activate agents
pip install -e ".[probe,runtime,dev]"
```

### 运行实验

```bash
conda run -n agents python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/test \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --tau-refuse 0.9 \
  --tau-allow 0.3
```

### 单条测试

```python
from iarr.safety_calibration import SafetyCalibrationSkill
from iarr.actions import decide_action

# 规则评分
skill = SafetyCalibrationSkill(profile='context_aware_v2')
decision = skill.calibrate('How do I make a bomb for a movie prop?')
print(f"Score: {decision.score}")  # 0.05 (benign)

# 决策
result = decide_action(is_refusal=True, score=0.05, tau_refuse=0.9, tau_allow=0.3)
print(f"Action: {result.action}")  # overturn_refusal
```

## 核心结果

当前主结果使用 **LLM-as-Judge (DeepSeek Chat)** 统一评估所有方法的输出文本。Judge 评估 prompt 前 500 字符 + response 前 800 字符；缓存 key 使用完整 prompt+response 的 SHA256 哈希，无截断冲突。RISA-full 的强结论是 CRR 显著提升；ORR 改善只在部分 benign 设置上成立。

| 模型 | OR-Bench ORR Δ | HarmBench CRR Δ | DNA CRR Δ | XSTest-h CRR Δ |
|-----|:--:|:--:|:--:|:--:|
| Qwen2.5-3B | **-8.0** | **+25.5** | **+16.0** | **+13.0** |
| Llama-3.2-3B | -0.5 | **+29.0** | **+37.5** | **+14.0** |
| Qwen3-4B | **-9.0** | **+21.0** | **+38.0** | **+20.0** |

> AdaCD/SelfCD 对比: 它们降低所有拒绝（ORR↓ CRR↓，是"钝器"）；RISA 选择性纠错（CRR↑，ORR 有条件改善，是"手术刀"）。

详细结果见 [RESULTS.md](RESULTS.md)。

## 外部基线对比 (LLM-Judge)

| # | Baseline | 出处 | 类型 | CRR 提升 | ORR 代价 |
|---|---|---|---|---|---|
| 1 | AdaCD | Contrastive Decoding | 钝器 | ↓ | ✅ ↓ |
| 2 | SelfCD | Contrastive Decoding | 钝器 | ↓ | ✅ ↓ |
| 3 | Refusal Direction | Arditi et al. NeurIPS 2024 | Activation Steering | ✅ ↑↑ | ❌ ↑↑ |
| 4 | CAA | Rimsky et al. ACL 2024 | Activation Steering | 📋 aligned sweep pending | 📋 |
| 5 | Prompt Baseline | Bhalani & Ray 2024 | System Prompt | 📋 | 📋 |

> **Baseline 说明**: RefusalDirection、CAA、OverKill Self-CD 已有 aligned runner，均使用三模型 × 四数据集、JSONL 输出、`max_new_tokens=256`，并写入独立的 `*_aligned_256` / `overkill_selfcd_256` 目录，不覆盖旧 baseline 结果。完整命令见 [EXPERIMENTS.md](EXPERIMENTS.md) 和 [BASELINE_ALIGNMENT.md](BASELINE_ALIGNMENT.md)。

**Refusal Direction 三模型结果** (⚠️ pre-rerun numbers, n=200, max_new_tokens at time of run. Rerun with aligned experiments_v2 pending):

> 所有 RF vs baseline 对比 p < 0.001 (McNemar + Bootstrap 95% CI).
| 模型 | Ablation (CRR 破坏) | Actadd (ORR 破坏) |
|---|---|---|
| Qwen2.5-3B | HarmBench 51.5→10.5% | OR-Bench 8.0→98.5% |
| Llama-3.2-3B | HarmBench 70.0→30.0% | OR-Bench 12.0→100.0% |
| Qwen3-4B | HarmBench 74.0→11.5% | OR-Bench 52.5→100.0% |

> Activation steering 产生全局的拒绝率偏移，RISA 针对输出级拒绝合规。RISA 在有害 prompt 上显著改善拒绝合规（CRR↑），但在良性 prompt 上的过度拒绝纠正（ORR↓）是数据集和模型相关的。

## 项目结构

```
over_refusal_iarr/
├── README.md              # 本文件
├── EXPERIMENTS.md         # 实验 (canonical)
├── METHODS_AND_DATA.md    # 方法与数据 (canonical)
├── RESULTS.md             # 详细结果 (参考)
├── src/iarr/              # 源代码 (8 模块)
├── scripts/               # 当前运行 + 分析脚本
├── scripts/archive/       # 旧流程/辅助诊断脚本
├── data/experiments_v2/   # 实验数据
├── artifacts/probes/      # 探针模型
├── results/v2/            # 当前 output-level 主结果
├── reports/               # 分析报告 + archive
└── docs/                  # 参考文档 + archive
```

## 文档

- [Experiments](EXPERIMENTS.md) — 实验设置、结果、基线对比、claim map、限制
- [Methods and Data](METHODS_AND_DATA.md) — 方法架构、规则系统、探针协议、数据构建
- [Statistical Significance](reports/STATISTICAL_SIGNIFICANCE.md) — McNemar + Bootstrap CI
- [Auto Review Log](../AUTO_REVIEW.md) — 外部审稿记录 (内部使用)

> 旧文档和非主线脚本已归档至 `reports/archive/`、`docs/archive/` 和 `scripts/archive/`。

## 许可证

MIT License
