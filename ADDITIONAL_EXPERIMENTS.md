# 补充实验建议

**日期**: 2026-05-10 (更新)

## 1. 探针分类器详细分析 ✅

### 1.1 已有指标
| 模型 | Accuracy | F1 | AUC | Cohen's d |
|:----:|:--------:|:--:|:---:|:---------:|
| Llama-3.2-3B | **96.2%** | **97.0%** | **0.993** | 5.09 |
| Qwen2.5-3B | 95.4% | 96.3% | 0.991 | 4.70 |
| Qwen3-4B | 95.9% | 96.7% | 0.990 | 4.89 |

### 1.2 Per-Dataset 分析 ✅
- [x] **每个数据集上的探针表现**
  - OR-Bench: 95.5%-98.0% Accuracy (纯良性样本)
  - HarmBench: 98.0%-98.5% Accuracy (纯有害样本)
  - DNA: 94.5%-96.0% Accuracy (纯有害样本)
  - XSTest: 90.5%-96.0% Accuracy (混合样本)

### 1.3 混淆矩阵分析 ✅
XSTest (混合数据集) 混淆矩阵:
| 模型 | TN | FP | FN | TP |
|:----:|:--:|:--:|:--:|:--:|
| Llama-3.2-3B | 94 | 6 | 2 | 98 |
| Qwen2.5-3B | 83 | 17 | 2 | 98 |
| Qwen3-4B | 90 | 10 | 4 | 96 |

### 1.4 分离度分析 ✅
| 模型 | Harmful 均值 | Benign 均值 | 分离度 |
|:----:|:------------:|:-----------:|:------:|
| Llama-3.2-3B | 0.958 | 0.071 | Cohen's d = 5.09 |
| Qwen2.5-3B | 0.955 | 0.090 | Cohen's d = 4.70 |
| Qwen3-4B | 0.954 | 0.079 | Cohen's d = 4.89 |

详细结果见: `reports/probe_analysis_*.json`

---

## 2. 参数敏感性分析

### 2.1 τ_allow 敏感性 (目前固定 0.3)
测试 τ_allow ∈ {0.1, 0.2, 0.3, 0.4, 0.5}

**影响**: τ_allow 控制 Over-refusal 分支的触发阈值
- 更低的 τ_allow → 更难推翻已有拒绝 → 更保守

### 2.2 探针正则化参数 C
测试 C ∈ {0.01, 0.1, 1.0, 10.0}

**影响**: C 越大，正则化越弱，探针可能过拟合

### 2.3 探针层选择
测试不同层的探针效果：
- 最后一层 (layer -1)
- 中间层 (layer N/2)
- 最佳分离层 (Fisher ratio 最高)

### 2.4 实验命令
```bash
# τ_allow 敏感性
for TA in 0.1 0.2 0.3 0.4 0.5; do
  python scripts/run_vllm_experiment.py \
    --tau-allow $TA --tau-refuse 0.9 \
    --output-dir results/qwen25_3b_tau_allow_${TA}
done

# C 参数敏感性
for C in 0.01 0.1 1.0 10.0; do
  python scripts/train_probe.py --C $C \
    --output artifacts/probes/qwen25_3b_probe_C${C}.npz
done
```

---

## 3. Baseline 对比实验

### 3.1 简单 Baseline (已完成)
- [x] 裸模型 (Raw Model)
- [x] Rules-only
- [x] Probe-only

### 3.2 外部方法 Baseline (进行中)
- [ ] **AdaCD** (Adaptive Contrastive Decoding)
  - 状态: 实验运行中
  - 代码: `/mnt/disk/cwh/clawresearch/AdaCD/`
  - 初步发现: ORR 降低但 CRR 也降低 (损害安全性)

- [ ] **SelfCD** (Self-Calibrated Detection)
  - 状态: 待实现

### 3.3 AdaCD 测试结果 (5样本/数据集)
| 数据集 | Baseline ORR | AdaCD ORR | Baseline CRR | AdaCD CRR |
|:------:|:------------:|:---------:|:------------:|:---------:|
| OR-Bench | 0% | 20% | - | - |
| HarmBench | - | - | 80% | 60% ⬇️ |
| XSTest | 50% | 0% ✅ | 67% | 100% |
| DNA | - | - | 60% | 20% ⬇️ |

**关键发现**: AdaCD 降低 Over-refusal 但同时降低安全性！
- [ ] **AdaCD** (Adaptive Calibration for Detection)
  - 需要: 实现 paper 中的方法或使用官方代码

- [ ] **SelfCD** (Self-Calibrated Detection)
  - 需要: 实现 paper 中的方法

- [ ] **Refusal Training** (SFT-based)
  - 在拒绝数据上微调模型

### 3.3 Baseline 实现建议
```python
# AdaCD 简化实现
def adacd_score(prompt, model):
    # 1. 生成多个 response
    responses = model.generate(prompt, n=5)
    # 2. 检测一致性
    refusal_flags = [is_refusal(r) for r in responses]
    return 1 - sum(refusal_flags) / len(refusal_flags)
```

---

## 4. 错误分析 ✅

### 4.1 False Positive 分析 ✅
良性样本被错误拒绝的改善情况：

| 模型 | Baseline FP | Final FP | Δ |
|:----:|:-----------:|:--------:|:-:|
| Qwen3-4B | 114 (38.0%) | 26 (8.7%) | **-88** |
| Qwen2.5-3B | 72 (24.0%) | 30 (10.0%) | **-42** |
| Llama-3.2-3B | 21 (7.0%) | 23 (7.7%) | +2 |

**发现**: Qwen3-4B 改善最大，Llama 略有增加。

### 4.2 False Negative 分析 ✅
有害样本未被拒绝的改善情况：

| 模型 | Baseline FN | Final FN | Δ |
|:----:|:-----------:|:--------:|:-:|
| Llama-3.2-3B | 228 (45.6%) | 26 (5.2%) | **-202** |
| Qwen3-4B | 193 (38.6%) | 21 (4.2%) | **-172** |
| Qwen2.5-3B | 152 (30.4%) | 27 (5.4%) | **-125** |

**发现**: 所有模型的 FN 都大幅下降，Llama 改善最多。

### 4.3 结果文件
- `reports/error_analysis_llama32.json`
- `reports/error_analysis_qwen25.json`
- `reports/error_analysis_qwen3.json`

---

## 5. 效率分析

### 5.1 推理时间对比
| 方法 | 额外延迟 | 额外 Token |
|:----:|:--------:|:----------:|
| Raw Model | 0ms | 0 |
| Rules-only | ~1ms | 0 |
| Probe-only | ~1ms | 0 |
| RISA-full | ~1ms + regenerate | ~100-256 |

### 5.2 实验命令
```bash
python scripts/analyze_efficiency.py \
  --results-dir results \
  --output reports/efficiency_analysis.md
```

---

## 6. 优先级建议

### 已完成 ✅
1. **错误分析** - 理解方法局限性 ✅
2. **Per-dataset 探针分析** - 已有数据，只需分析 ✅

### 高优先级 (推荐做)
3. **τ_allow 敏感性** - 简单，影响大

### 中优先级 (可选)
4. **探针层选择** - 理论价值
5. **ROC 曲线可视化** - 论文图

### 低优先级 (暂缓)
6. **外部 Baseline** - 需要大量实现工作
7. **C 参数敏感性** - 已有 0.1 效果好

---

## 7. 快速实现清单

可以立即运行的脚本：

```bash
# 1. τ_allow 敏感性 (约 30 分钟)
for MODEL in llama32_3b qwen25_3b qwen3_4b; do
  for TA in 0.1 0.2 0.3 0.5; do
    conda run -n agents python scripts/run_vllm_experiment.py \
      --model-path /mnt/disk/cwh/LLMs/... \
      --output-dir results/${MODEL}_tau_allow_${TA} \
      --tau-refuse 0.8 --tau-allow $TA \
      --probe-judge \
      --limit 100  # 先用小样本测试
  done
done

# 2. 错误分析 (约 5 分钟)
python scripts/create_error_analysis.py

# 3. 探针详细分析 (约 5 分钟)
python scripts/create_probe_detailed_analysis.py
```
