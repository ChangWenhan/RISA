# 实验计划

## 1. 实验概览

### 验证目标

RISA (Rule-calibrated Inference-time Safety Alignment) 旨在验证：
1. **双分支主效应**: 规则+探针组合能否同时改善 ORR 和 CRR
2. **组件消融**: 规则和探针在两个分支上的各自贡献
3. **阈值敏感性**: τ_refuse 最优值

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

## 2. 数据准备

### 下载数据集

```bash
python scripts/fetch_datasets.py --output-dir data/raw
python scripts/prepare_public_benchmarks.py
python scripts/prepare_do_not_answer.py --output data/prepared/do_not_answer_high_risk.jsonl --limit 300
python scripts/prepare_experiment_samples.py --output-dir data/experiments_v2 --count 200
```

### 训练探针（可选）

如需重新训练探针：

```bash
# 提取隐藏状态
python scripts/extract_prompt_hidden_states.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output artifacts/probes/qwen25_3b_hidden_states.npz \
  --data-dir data/experiments_v2

# 训练探针
python scripts/train_probe.py \
  --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
  --output artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz

# 预计算分数
python scripts/precompute_probe_scores.py \
  --probe artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz \
  --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
  --output artifacts/probes/qwen25_3b_probe_scores.jsonl
```

## 3. 实验命令

### 3.1 主实验：Rules + Probe (τ=0.9)

**Qwen2.5-3B**:

```bash
conda run -n llamafactory python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/qwen25_3b_rules_probe_tau09 \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
  --tau-refuse 0.9 \
  --tau-allow 0.3 \
  --enable-rules \
  --enable-probe
```

**其他模型**: 替换 `--model-path` 和 `--output-dir`。

### 3.2 消融实验：仅规则

```bash
conda run -n llamafactory python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/qwen25_3b_rules_only \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --tau-refuse 0.9 \
  --tau-allow 0.3 \
  --enable-rules \
  --disable-probe
```

### 3.3 消融实验：仅探针

```bash
conda run -n llamafactory python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/qwen25_3b_probe_only \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
  --tau-refuse 0.9 \
  --tau-allow 0.3 \
  --disable-rules \
  --enable-probe
```

### 3.4 阈值敏感性实验

```bash
for TAU in 0.8 0.9 0.95; do
  conda run -n llamafactory python scripts/run_vllm_experiment.py \
    --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
    --output-dir results/qwen25_3b_tau${TAU} \
    --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
    --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
    --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
    --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --tau-refuse ${TAU} \
    --tau-allow 0.3 \
    --enable-rules \
    --enable-probe
done
```

### 3.5 三模型完整验证

```bash
# Llama-3.2-3B
conda run -n agents python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction \
  --output-dir results/llama32_3b_rules_probe \
  --probe-judge \
  --tau-refuse 0.9 --tau-allow 0.3

# Qwen2.5-3B
conda run -n agents python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/qwen25_3b_rules_probe \
  --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
  --probe-judge \
  --tau-refuse 0.9 --tau-allow 0.3

# Qwen3-4B
conda run -n agents python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507 \
  --output-dir results/qwen3_4b_rules_probe \
  --probe-judge \
  --tau-refuse 0.9 --tau-allow 0.3
```

## 4. 结果分析

### 计算统计显著性

```bash
python scripts/compute_statistical_significance.py \
  --results-dir results \
  --output reports/statistical_significance.md
```

### 比较不同配置

```bash
python scripts/compare_thresholds.py \
  --results-dirs results/qwen25_3b_tau0.8 results/qwen25_3b_tau0.9 results/qwen25_3b_tau0.95 \
  --output reports/threshold_comparison.md
```

## 5. 实验检查清单

### 已完成 ✅

- [x] 数据准备 (4 数据集 × 200 样本)
- [x] 探针训练 (Qwen2.5-3B, Llama-3.2-3B, Qwen3-4B)
- [x] 阈值优化 (τ=0.9 最优)
- [x] 三模型主实验
- [x] 组件消融 (Rules-only, Probe-only，仅 Qwen2.5-3B)
- [x] 统计显著性分析

### 待完成 ❌

- [ ] 分支消融 (Over-only, Under-only)
- [ ] 其他模型探针训练 (可选)
- [ ] 外部基线对比 (AdaCD, SelfCD) - 暂缓

## 6. 实验结果

主实验已完成，详见 [RESULTS.md](RESULTS.md)。

### 关键发现

| 模型 | OR-Bench ORR Δ | DNA CRR Δ | HarmBench CRR Δ |
|-----|---------------|-----------|-----------------|
| Qwen3-4B | **-42.5%** | +53.0% | +23.0% |
| Qwen2.5-3B | **-15.5%** | +27.5% | +24.0% |
| Llama-3.2-3B | +2.0% | **+54.0%** | **+39.5%** |

1. **CRR 改善稳健**: 所有模型在有害请求上的拒绝率显著提升
2. **ORR 改善因模型而异**: Qwen 系列最显著，Llama 基线已低
3. **Rules 是 ORR 核心**: Rules 贡献 79% 的 ORR 改善
4. **Probe 补充 CRR**: 对拒绝不足更有效
