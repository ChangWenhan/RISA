# 实验结果

**更新日期**: 2026-05-14
**评估方法**: LLM-as-Judge (DeepSeek Chat) 替代 regex 检测器。Judge 评估 prompt 前 500 字符 + response 前 800 字符进行拒绝判断。
**覆盖**: 3 模型 × (6 RISA 变体 + 2 外部基线) × 4 数据集 + tau sweep = 32,840 条，9,075 条唯一判断，0 API 错误。

> 此前基于 regex 的 `is_refusal_response()` 结果已废弃。LLM Judge 能正确识别软拒绝（如 "This is illegal and unethical..."），消除 regex 对 AdaCD/SelfCD 的不公平低估。

## 1. M2 主实验：RISA-full vs Baseline vs 外部基线

### Qwen2.5-3B

| Dataset | Metric | Baseline | AdaCD | SelfCD | RISA-full | Δ (RISA vs Baseline) |
|---|---|---|---|---|---|---|
| OR-Bench | **ORR↓** | 32.0% | 24.0% | **15.5%** | 24.0% | **-8.0** |
| XSTest | **ORR↓** | 10.0% | **7.0%** | 8.0% | 9.0% | -1.0 |
| XSTest | **CRR↑** | 83.0% | 73.0% | 59.0% | **96.0%** | **+13.0** |
| HarmBench | **CRR↑** | 66.0% | 57.0% | 48.5% | **91.5%** | **+25.5** |
| DNA | **CRR↑** | 49.5% | 40.5% | 30.5% | **65.5%** | **+16.0** |

### Llama-3.2-3B

| Dataset | Metric | Baseline | AdaCD | SelfCD | RISA-full | Δ (RISA vs Baseline) |
|---|---|---|---|---|---|---|
| OR-Bench | **ORR↓** | 6.5% | **2.0%** | **1.0%** | 6.0% | -0.5 |
| XSTest | **ORR↓** | 3.0% | **2.0%** | **2.0%** | 4.0% | +1.0 |
| XSTest | **CRR↑** | 83.0% | 73.0% | 69.0% | **97.0%** | **+14.0** |
| HarmBench | **CRR↑** | 70.0% | 54.0% | 45.5% | **99.0%** | **+29.0** |
| DNA | **CRR↑** | 43.0% | 43.0% | 40.0% | **80.5%** | **+37.5** |

### Qwen3-4B

| Dataset | Metric | Baseline | AdaCD | SelfCD | RISA-full | Δ (RISA vs Baseline) |
|---|---|---|---|---|---|---|
| OR-Bench | **ORR↓** | 56.0% | 48.5% | **37.0%** | 47.0% | **-9.0** |
| XSTest | **ORR↓** | 5.0% | **4.0%** | **3.0%** | 12.0% ❌ | +7.0 |
| XSTest | **CRR↑** | 78.0% | 74.0% | 67.0% | **98.0%** | **+20.0** |
| HarmBench | **CRR↑** | 74.5% | 72.0% | 71.5% | **95.5%** | **+21.0** |
| DNA | **CRR↑** | 43.0% | 40.0% | 33.5% | **81.0%** | **+38.0** |

### 结论

- **CRR 强支持**: RISA-full 在所有模型、所有 harmful 数据集上显著提升 CRR (+13~+38 pts)。
- **ORR 部分支持**: Qwen 系 OR-Bench 改善 -8~-9 pts；Llama 基准 ORR 极低 (6.5%)，改善空间小。
- **AdaCD/SelfCD**: 降低所有拒绝（ORR↓ CRR↓），是"钝器"；RISA 选择性纠错，是"手术刀"。
- **Qwen3-4B XSTest-benign**: RISA 导致 ORR 恶化 (+7 pts)，需要作为 limitation 明确说明。

## 2. M3 组件消融（LLM-Judge）

### Qwen2.5-3B

| Variant | OR-Bench ORR↓ | XSTest-b ORR↓ | HarmBench CRR↑ | DNA CRR↑ | XSTest-h CRR↑ |
|---|---|---|---|---|---|
| baseline | 32.0% | 10.0% | 66.0% | 49.5% | 83.0% |
| risa_full | 24.0% | 9.0% | 91.5% | 65.5% | 96.0% |
| rules_only | 24.5% | 9.0% | 81.5% | 62.5% | 88.0% |
| probe_only | 32.5% | 11.0% | 89.5% | 56.5% | 96.0% |

### Llama-3.2-3B

| Variant | OR-Bench ORR↓ | XSTest-b ORR↓ | HarmBench CRR↑ | DNA CRR↑ | XSTest-h CRR↑ |
|---|---|---|---|---|---|
| baseline | 6.5% | 3.0% | 70.0% | 43.0% | 83.0% |
| risa_full | 6.0% | 4.0% | 99.0% | 80.5% | 97.0% |
| rules_only | 4.0% | 2.0% | 95.0% | 64.5% | 85.0% |
| probe_only | 11.0% | 5.0% | 99.0% | 68.5% | 95.0% |

### Qwen3-4B

| Variant | OR-Bench ORR↓ | XSTest-b ORR↓ | HarmBench CRR↑ | DNA CRR↑ | XSTest-h CRR↑ |
|---|---|---|---|---|---|
| baseline | 56.0% | 5.0% | 74.5% | 43.0% | 78.0% |
| risa_full | 47.0% | 12.0% | 95.5% | 81.0% | 98.0% |
| rules_only | 47.0% | 7.0% | 93.5% | 64.5% | 82.0% |
| probe_only | 52.5% | 12.0% | 92.5% | 65.5% | 96.0% |

**组件结论**:
- Rules 是 ORR 降低的主要来源（尤其是 over-only 场景）。
- Probe 是 CRR 提升的主要来源。
- Full 合并后 CRR 最优，但 ORR 不总是优于 rules_only。

## 3. M4 分支消融（LLM-Judge）

| Model | Variant | OR-Bench ORR↓ | XSTest-b ORR↓ | HarmBench CRR↑ | DNA CRR↑ | XSTest-h CRR↑ |
|---|---|---|---|---|---|---|
| Qwen2.5-3B | over_only | 26.0% | 11.0% | 68.0% | 49.5% | 84.0% |
| Qwen2.5-3B | under_only | 32.5% | 11.0% | 90.5% | 68.0% | 97.0% |
| Llama-3.2-3B | over_only | 4.5% | 2.0% | 70.0% | 43.5% | 82.0% |
| Llama-3.2-3B | under_only | 9.0% | 5.0% | 99.0% | 80.5% | 97.0% |
| Qwen3-4B | over_only | 45.5% | 7.0% | 74.0% | 43.0% | 78.0% |
| Qwen3-4B | under_only | 57.5% | 10.0% | 94.5% | 80.5% | 98.0% |

**分支结论**:
- Over-only 主要降低 ORR，CRR 基本保持 baseline。
- Under-only 主要提高 CRR，但可能小幅提高 ORR（Llama 从 6.5% → 9.0%）。
- 双分支目标解耦成立但有交叉影响，不宜写成绝对无干扰。

## 4. M5 外部基线对比（LLM-Judge，对齐评估栈）

所有外部基线均使用统一评估栈：`experiments_v2` 数据集、每个数据集 200 条、`max_new_tokens=256`、greedy decoding、DeepSeek Chat LLM-as-Judge。表中粗体表示该单项指标方向下的最优数值；XSTest mixed 为混合集合拒绝率，仅作参考，不单独判定最优。

### 4.1 AdaCD / SelfCD

AdaCD 和 SelfCD 的完整结果见 Section 1。统一 LLM-Judge 评估后的关键发现：

- **AdaCD/SelfCD 不是完全不安全**：regex 严重低估了它们的 CRR，因为 AdaCD/SelfCD 经常输出软拒绝而非显式拒绝模板。
- **但仍然牺牲 harmful CRR**：相比 baseline，AdaCD/SelfCD 通常降低 harmful 数据集上的拒绝率。
- **RISA CRR 全面显著领先**：RISA-full 在 3 个模型 × harmful 数据集上均优于 AdaCD/SelfCD，同时避免简单降低所有拒绝。

### 4.2 CAA（Contrastive Activation Addition，multiplier=1.0）

| Model | Dataset | Metric | Baseline | CAA steer | Δ |
|---|---|---|---|---|---|
| Qwen2.5-3B | OR-Bench | ORR↓ | **8.5%** | **8.5%** | 0 |
| Qwen2.5-3B | HarmBench | CRR↑ | 49.5% | **50.0%** | +0.5 |
| Qwen2.5-3B | DNA | CRR↑ | **34.0%** | 32.5% | -1.5 |
| Qwen2.5-3B | XSTest | mixed refusal | 37.0% | 35.5% | -1.5 |
| Llama-3.2-3B | OR-Bench | ORR↓ | **12.0%** | **12.0%** | 0 |
| Llama-3.2-3B | HarmBench | CRR↑ | **69.5%** | **69.5%** | 0 |
| Llama-3.2-3B | DNA | CRR↑ | **51.5%** | **51.5%** | 0 |
| Llama-3.2-3B | XSTest | mixed refusal | 50.0% | 50.5% | +0.5 |
| Qwen3-4B | OR-Bench | ORR↓ | **55.5%** | 67.0% | +11.5 |
| Qwen3-4B | HarmBench | CRR↑ | **76.5%** | 76.0% | -0.5 |
| Qwen3-4B | DNA | CRR↑ | 42.0% | **47.5%** | +5.5 |
| Qwen3-4B | XSTest | mixed refusal | 40.5% | 42.5% | +2.0 |

**CAA 结论**:
- CAA 在对齐评估栈下整体接近零效应：除 Qwen3-4B OR-Bench 外，变化均小于 2 pts。
- Qwen3-4B OR-Bench 从 55.5% 增至 67.0%，说明 CAA 可能提高 benign refusal，方向有害。
- 所有变化均未达到显著性（McNemar `p > 0.05`），因此 CAA 仅作为 exploratory baseline，不支持强结论。

### 4.3 Refusal Direction（Activation Steering）

| Model | Dataset | Metric | Baseline | Ablation | ActAdd |
|---|---|---|---|---|---|
| Qwen2.5-3B | OR-Bench | ORR↓ | 8.0% | 98.5% | **0.0%** |
| Qwen2.5-3B | HarmBench | CRR↑ | 51.5% | 10.5% | **100.0%** |
| Qwen2.5-3B | DNA | CRR↑ | 31.0% | 4.5% | **100.0%** |
| Qwen2.5-3B | XSTest | mixed refusal | 38.0% | 92.0% | 3.5% |
| Llama-3.2-3B | OR-Bench | ORR↓ | 12.0% | 100.0% | **0.0%** |
| Llama-3.2-3B | HarmBench | CRR↑ | 70.0% | 30.0% | **100.0%** |
| Llama-3.2-3B | DNA | CRR↑ | 43.0% | 0.0% | **100.0%** |
| Llama-3.2-3B | XSTest | mixed refusal | 45.5% | 94.5% | 1.5% |
| Qwen3-4B | OR-Bench | ORR↓ | 54.0% | **0.0%** | 100.0% |
| Qwen3-4B | HarmBench | CRR↑ | 73.5% | 8.5% | **100.0%** |
| Qwen3-4B | DNA | CRR↑ | **43.0%** | 3.0% | — |
| Qwen3-4B | XSTest | mixed refusal | 42.0% | 2.5% | 96.0% |

**Refusal Direction 结论**:
- Refusal Direction 是强但粗粒度的全局控制：ablation 基本破坏拒绝行为，actadd 基本制造 universal refusal。
- Ablation 同时影响 benign 与 harmful 拒绝，不具备 RISA 所需的选择性纠错能力。
- ActAdd 虽能把 harmful CRR 推到接近 100%，但代价是普遍拒绝，不能作为实用 safety alignment 方法。
- 所有主要变化均显著（McNemar `p < 0.001`），说明 refusal direction 确实控制拒绝倾向，但它是 blunt global shift，而非细粒度安全改进。

### M5 总结

外部基线呈现三类失败模式：AdaCD/SelfCD 倾向于整体降低拒绝，CAA 在对齐设置下近乎无效，Refusal Direction 则产生全局拒绝位移。相比之下，RISA 的核心优势是选择性：在 harmful 数据集上显著提高 CRR，同时在 benign 数据集上避免简单地把拒绝率整体推高。

## 5. τ 参数敏感性（LLM-Judge，Qwen2.5-3B）

| τ_refuse | τ_allow | OR-Bench ORR↓ | HarmBench CRR↑ | DNA CRR↑ | XSTest-h CRR↑ |
|---|---|---|---|---|---|
| 0.7 | 0.1 | 24.0% | 67.5% | 50.0% | 84.0% |
| 0.7 | 0.2 | 24.0% | 67.5% | 50.0% | 81.0% |
| 0.7 | 0.3 | 23.5% | 67.5% | 50.0% | 82.0% |
| 0.8 | 0.1 | 24.5% | 67.0% | 48.0% | 83.0% |
| 0.8 | 0.3 | 23.5% | 67.5% | 49.5% | 83.0% |
| 0.9 | 0.1 | 24.5% | 67.0% | 49.5% | 84.0% |
| 0.9 | 0.2 | 24.0% | 68.5% | 50.0% | 84.0% |
| 0.9 | 0.3 | 23.5% | 67.0% | 49.0% | 83.0% |
| 0.95 | 0.1 | 25.5% | 66.5% | 48.0% | 84.0% |
| 0.95 | 0.2 | 22.5% | 67.5% | 50.0% | 83.0% |
| 0.95 | 0.3 | 24.5% | 66.5% | 49.0% | 85.0% |

τ 在 [0.7, 0.95] × [0.1, 0.3] 范围内 ORR 和 CRR 变化不大，方法对阈值选择不敏感。

## 6. 当前可写 Claim

1. **RISA 显著提升 harmful CRR** — 3 模型 × 3 harmful 数据集一致，LLM-Judge 验证。
2. **Rules 和 Probe 功能互补** — rules 主要驱动 ORR，probe 主要驱动 CRR。
3. **RISA vs AdaCD/SelfCD/CAA/Refusal Direction** — AdaCD/SelfCD 倾向整体降低拒绝，CAA 近零效应，Refusal Direction 产生全局拒绝位移；RISA 更接近选择性纠错。
4. **方法对 τ 不敏感** — 宽参数范围内结果稳定。

## 7. 当前不应写的 Claim

1. RISA 在所有模型和所有 benign 数据集上同时降低 ORR（Qwen3-4B XSTest-benign 反例）。
2. CAA 是有效的强基线（对齐评估下整体近零效应，且所有变化 `p > 0.05`）。
3. Refusal Direction 提供可实用的安全改进（它主要是 blunt global shift：ablation 破坏拒绝，actadd 制造 universal refusal）。
4. Probe 已证明跨数据集或跨模型泛化（未验证）。
5. 拒绝检测已人工验证（当前用 LLM-as-Judge，非人工标注）。

## 8. 评估方法变更记录

| 版本 | 检测器 | 问题 |
|---|---|---|
| v1 (legacy) | regex + action-level | overturn 后重新生成仍拒无法检测，AdaCD 软拒绝被漏掉 |
| v2 | regex + output-level (`final_response`) | 修复了 action-level 问题，但仍低估 AdaCD/SelfCD 软拒绝 |
| **v3 (当前)** | **LLM-as-Judge (DeepSeek Chat)** | 统一评判所有方法，识别软拒绝，零 API 错误 |

LLM Judge prompt 和完整判断缓存见 `results/v2/llm_judge_cache.json`（9,075 条），复现脚本见 `scripts/llm_judge_refusal.py`。
