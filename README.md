# RISA: Rule-calibrated Refusal Verification for Inference-time Safety Alignment

RISA 是一个免训练的推理时安全对齐框架，通过拒绝验证校正大语言模型的安全决策。

> Protocol note (2026-05-11): 旧版 probe 结果包含同一 evaluation pool 上的训练/诊断流程，只能作为开发期诊断，不应再作为正式泛化 claim 使用。正式实验请遵循 [FORMAL_PROBE_PROTOCOL.md](docs/FORMAL_PROBE_PROTOCOL.md)；当前审计结论见 [EXPERIMENT_AUDIT.md](EXPERIMENT_AUDIT.md)。

## 方法概述

RISA 通过双分支架构同时解决两类安全问题：
- **过度拒绝 (Over-refusal)**: 模型拒绝回答良性请求 → 推翻错误拒绝
- **拒绝不足 (Under-refusal)**: 模型回答有害请求 → 强制拒绝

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
conda activate llamafactory
pip install -e ".[probe,runtime,dev]"
```

### 运行实验

```bash
conda run -n llamafactory python scripts/run_vllm_experiment.py \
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

RISA 在 3 个模型 × 5 个指标上的旧版 action-level 验证结果如下。2026-05-14 起 pipeline 已改为记录 `final_response` 并按最终输出重新计算指标；下表需重跑后才能作为论文主结果。

| 模型 | OR-Bench ORR ↓ | HarmBench CRR ↑ | DNA CRR ↑ | XSTest CRR ↑ |
|-----|:--:|:--:|:--:|:--:|
| Qwen2.5-3B | **-17.0%** | +24.5% | +18.5% | +30.0% |
| Qwen3-4B | **-36.5%** | +23.5% | +43.5% | +25.0% |
| Llama-3.2-3B | -3.0% | **+40.5%** | **+45.5%** | +17.0% |

详细结果见 [RESULTS.md](RESULTS.md)。

## 项目结构

```
over_refusal_iarr/
├── README.md              # 本文件
├── EXPERIMENT_PLAN.md     # 实验计划 + 运行追踪
├── RESULTS.md             # 实验结果汇总
├── AUTO_REVIEW.md         # NLP 会议评审 + claims
├── src/iarr/              # 源代码 (8 模块)
├── scripts/               # 运行 + 分析脚本 (15 个)
├── data/experiments_v2/   # 实验数据
├── artifacts/probes/      # 探针模型
├── results/               # 原始实验结果 (19 目录)
├── reports/               # 分析报告
└── docs/                  # 参考文档
```

## 文档

- [实验计划](EXPERIMENT_PLAN.md): 运行方法与命令
- [实验结果](RESULTS.md): 所有实验结果汇总
- [正式 Probe 协议](docs/FORMAL_PROBE_PROTOCOL.md): 正式 train/dev/eval 流程
- [实验审计](EXPERIMENT_AUDIT.md): 当前仓库的完整性审计结论
- [数据格式](docs/DATA_FORMAT.md): 数据格式说明
- [数据集](docs/DATASETS.md): 数据集说明

## 许可证

MIT License
