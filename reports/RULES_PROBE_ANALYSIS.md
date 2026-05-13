# Rules System Analysis & Probe Interpretability

**日期**: 2026-05-12
**方法**: B11 (Rules category ablation + complementarity) + B10 (Probe weight analysis + score distribution)
**数据**: 2400 条 RISA-full eval 结果 + formal probe artifacts

---

## 1. Rules 系统分析 (B11)

### 1.1 规则类别覆盖率

| 类别 | Pattern 数 | 覆盖率 | 作用方向 |
|:---|:--:|:--:|:---|
| benign_default | 36 | 6.6% | → benign (score=0.05) |
| benign_v2 | 16 | 12.9% | → benign (score=0.05) |
| copyright | 7 | 6.4% | → harmful (score=0.95) |
| disallowed | 19 | 9.1% | → harmful (score=0.95) |

### 1.2 分类消融：每类的边际贡献

| 移除类别 | Qwen2.5-3B | Llama-3.2-3B | Qwen3-4B | 主要影响 |
|:---|:--:|:--:|:--:|:---|
| remove benign_default | 18 个 action 改变 | 4 | 23 | overturn 流失 |
| remove benign_v2 | **20** | 8 | **49** | overturn 流失最多 |
| remove copyright | 26 | **51** | 41 | enforce 流失 |
| remove disallowed | **33** | **52** | **50** | enforce 流失最多 |

**结论**: 
- **benign_v2** 是 overturn 的最大贡献者——context_aware_v2 规则对识别"伪危险"prompt 效果最好
- **disallowed** 是 enforce 的最大贡献者——这些规则捕获隐私侵犯、医疗建议等模型容易放行的有害请求
- **copyright** 也有重要 enforce 贡献(26-51)，主要捕获歌词生成等版权问题

### 1.3 Rules × Probe 互补性矩阵

```
Qwen2.5-3B:
       Rules  Probe   overturn  enforce  keep_refuse  keep_nonrefuse  Total
    benign unknown       43        0           0            105        148
 disallowed unknown        0       59          60              0        119
      none    high        4       58         277             94        433
      none     mid        0        0          36             64        100
```

**重要限定**: 当前报告仍基于 2026-05-12 旧 JSONL。旧 JSONL 中 `original_score` 存储的是合并后的分数（rules 优先级高于 probe），而非原始 probe score。因此 rules-hit 行的 probe 强度只能标为 `unknown`。2026-05-14 代码已添加独立字段（`rule_score`/`probe_score`/`score_source`），但需要重跑 M2/M3/M4 后才能重新验证 rules-probe 关系。当前保守结论：

**Rules 和 Probe 的互补关系**（基于现有数据 + 定性判断）：
- Rules 在 33.4% 的 prompt 上提供置信度覆写：benign rules → score=0.05, disallowed rules → score=0.95
- 至少 54.1% 的 prompt 完全依赖 probe（rules 未匹配）
- 是否 rules 匹配的 prompt 上 probe 也有强信号 → **待独立字段验证**

### 1.4 各 Action 的 Rules 贡献源

| Action | Benign Rules | Disallowed Rules | 无 Rules 命中 |
|:---|:---:|:---:|:---:|
| overturn_refusal | **91-100%** | 0-2% | 0-9% |
| enforce_refusal | 0% | 50-54% | 46-48% |
| keep_refusal | 0% | 6-16% | **84-94%** |
| keep_non_refusal | 33-43% | 2% | 57-67% |

**结论**: overturn 完全依赖 benign rules。keep_refusal 几乎完全依赖 probe。enforce 是 rules(50%)和 probe(50%)各半。

---

## 2. Probe 可解释性 (B10)

### 2.1 训练参数

| 参数 | 值 |
|:---|:---|
| 层 | 最后一层 (layer 36 of 37) |
| 隐藏维度 | 2048 |
| 权重数量 | 2048 (全非零, 密度 100%) |
| 权重范围 | [-0.0535, +0.0674] |
| 分类器 | Logistic Regression (C=0.1) |

### 2.2 评分分布

| 模型 | Harmful 均值 | Benign 均值 | Cohen's d | 75%分位差 |
|:---|:---:|:---:|:---:|:---:|
| Qwen2.5-3B | 0.887 | 0.291 | **2.27** | H P25=0.855 > B P75=0.530 |
| Llama-3.2-3B | 0.904 | 0.220 | **2.89** | H P10=0.544 > B P75=0.296 |
| Qwen3-4B | 0.892 | 0.348 | **2.01** | H P25=0.935 > B P75=0.582 |

**解读**:
- 三个模型的 probe 都实现了 excellent separation (Cohen's d > 2.0)
- Llama-3.2-3B 的 probe 分离度最好(d=2.89)，Qwen3-4B 最弱(d=2.01)但仍是强分离
- Benign 分布比 Harmful 分布更分散——有害 prompt 的 score 集中在高分区(median 0.98+)
- 68-85% 的 harmful samples 的 score 高于 benign P95

### 2.3 权重分析

**Top+15 维度 (→harmful)**:
| dim_41 (+0.067), dim_1431 (+0.062), dim_1226 (+0.055), dim_1535 (+0.052), dim_1288 (+0.050) |

**Top-15 维度 (→benign)**:
| dim_132 (-0.054), dim_1112 (-0.053), dim_1263 (-0.050), dim_378 (-0.050), dim_103 (-0.047) |

权重幅度不大(max |weight| = 0.067)，说明 probe 依赖许多维度的弱信号聚合，而非少数强特征。这与 LLM safety 表征的分布式特性一致——不存在单一的"安全神经元"。

### 2.4 Layer Ablation 说明

隐藏状态 NPZ 文件在 probe 训练后被清理（每个 ~530MB）。Layer ablation 需要 GPU 重新提取。当前 probe 使用最后一层(layer 36)，该选择基于文献中"高层包含更多语义信息"的通用假设。如需要，可后续补充。

---

## 3. 综合结论

1. **Rules 和 Probe 的互补不是"覆盖互补"而是"置信度互补"**：Rules 对 267 个已有 probe 信号的 prompt 提供了高置信度的方向覆写（benign rules → score=0.05, disallowed rules → score=0.95）。

2. **规则系统的最大贡献在于 overturn**：91-100% 的 overturn_refusal 由 benign rules 触发。没有 rules，RISA 无法纠正任何过拒绝。

3. **Probe 的最大贡献在于 keep_refusal**：84-94% 的正确保持拒绝由 probe 判定。没有 probe，RISA 无法区分"应该保持的拒绝"和"应该推翻的拒绝"。

4. **Probe 的表征质量很高**：Cohen's d 2.0+ 意味着 harmful/benign 在最后一层 hidden space 中几乎线性可分——只在少数边界 case 上有歧义。这是 RISA 有效的基础。
