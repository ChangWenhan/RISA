# RISA 项目 NLP 会议投稿评估

**评估日期**: 2026-05-14
**目标会议**: COLING 2027 / EMNLP 2027
**当前状态**: v3 LLM-Judge 评估完成；AdaCD/SelfCD 外部基线已统一评判；Prompt/Surgical 待跑。

## Verdict

**投稿强度显著提升。** LLM-Judge 统一评估消除了 regex 检测器对 AdaCD/SelfCD 的不公平对比，使论文 story 从 “RISA 碾压外部方法” 修正为更可信的 “RISA 精准纠错 vs AdaCD/SelfCD 粗粒度减少拒绝”。CRR claim 仍然强；ORR claim 仍需数据集条件限定。当前状态适合 COLING/EMNLP 投稿，完成 Prompt/Surgical 后可评估主会强度。

## Round 3 Audit: LLM-Judge Evaluation

### 已修复 (vs v2)

1. **Regex 拒绝检测器不可靠**: 替换为 LLM-as-Judge (DeepSeek Chat)，9,075 条唯一判断，0 API 错误。
2. **AdaCD/SelfCD 被 regex 低估**: regex 下 AdaCD HarmBench CRR=24%，LLM Judge 下=57%（软拒绝被正确识别）。
3. **评估统一**: 所有方法（RISA、AdaCD、SelfCD）使用同一 LLM Judge 评判，公平均衡。
4. **外部基线可对比**: AdaCD/SelfCD 已完成 LLM-Judge 评估，可直接入论文主表。

### LLM-Judge 下的 Claim 边界

| Claim | Verdict | Reason |
|:---|:---:|:---|
| RISA improves harmful CRR | **supported** | 3 models × 3 harmful datasets: +13~+38 pts, LLM-Judge 验证 |
| RISA reduces benign ORR everywhere | not supported | Qwen3-4B XSTest-benign: 5.0% → 12.0% (+7.0) |
| Rules/probe complementarity | supported with scope | rules → ORR, probe → CRR |
| Branch independence | partial | over-only 降 ORR 保 CRR；under-only 提 CRR 但可能增 ORR |
| RISA vs AdaCD/SelfCD | **supported** | RISA CRR 领先 20-35 pts；AdaCD 在 ORR 上有竞争力 |

## Current Reviewer Risk

| Risk | Severity | Mitigation |
|:---|:---:|:---|
| LLM-Judge 不是人工标注 | medium | 已在 limitation 中声明；可补充少量人工验证 |
| Rules may be benchmark-tuned | high | document rule categories and avoid broad generalization |
| ORR effect is mixed | high | write dataset-conditional ORR claim |
| Prompt/Surgical baselines incomplete | medium | AdaCD/SelfCD 已有，Prompt/Surgical 作为补充 |
| No 7B/8B validation | medium | limitation; deferred by current scope |

## Recommended Paper Claim

> We present RISA, an inference-time refusal verification framework that combines surface-form safety rules and a lightweight refusal probe. On three 3B-4B instruction models, LLM-judged evaluation shows that RISA significantly improves correct refusal on harmful prompts across HarmBench (+21~+29 pts), Do-Not-Answer (+16~+38 pts), and XSTest-harmful (+13~+20 pts). RISA also reduces over-refusal on OR-Bench for models with high baseline ORR (-8~-9 pts). Compared to contrastive decoding baselines (AdaCD, SelfCD), which reduce all refusal indiscriminately, RISA selectively corrects refusal decisions—improving CRR by 20-35 points while maintaining competitive ORR.

Do not write:

- “RISA simultaneously improves safety and helpfulness across all benchmarks.”
- “RISA outperforms all decoding/activation baselines.” (Prompt/Surgical pending)
- “The probe robustly generalizes across datasets/models.”

## Next Accepted Work

Only the following are in scope now:

1. Prompt baseline, output-level.
2. Surgical baseline, output-level.

Deferred:

- human refusal-detector validation
- cross-dataset probe transfer
- 7B/8B model
- layer ablation
- broader parameter rerun
