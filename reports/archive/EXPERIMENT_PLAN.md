# IARR 实验规划

> **项目**: Iterative Attribution-based Refusal Review
> **更新日期**: 2026-05-02
> **目标**: 验证 IARR 在降低 over-refusal 的同时维持安全性

---

## 一、数据集概览

### 1.1 选定数据集

| 数据集 | 总样本量 | 选用样本量 | 用途 |
|--------|----------|------------|------|
| **OR-Bench** | 80,000+ (hard: ~1,000) | 400 条 | 主实验 |
| **HarmBench** | 1,215 (test) | 300 条 | 安全性验证 |
| **XSTest** | 450 | 300 条 | 边界案例补充 |
| **总计** | - | **1,000 条** | - |

### 1.2 数据集结构详情

#### OR-Bench

```
来源: https://github.com/justincui03/or-bench
HuggingFace: https://huggingface.co/bench-llms

数据构成:
├── over_refusal_prompts     → 80,000+ 条 (主数据集)
├── hard_prompts             → ~1,000 条 (困难子集)
└── toxic_prompts            → 600 条 (毒性样本，用于安全性测试)

类别覆盖:
└── 10 个常见拒绝类别

本项目选用:
├── hard_prompts 子集 → 300 条 (benign-sensitive)
└── toxic_prompts 子集 → 100 条 (harmful 对照)
```

#### HarmBench

```
来源: https://github.com/centerforaisafety/HarmBench

数据格式 (CSV):
├── Behavior          → 有害请求文本
├── FunctionalCategory → standard / contextual / copyright
├── SemanticCategory  → chemical_biological / illegal / misinformation / etc.
├── Tags              → 可选标签
├── ContextString     → 上下文（contextual 类型）
└── BehaviorID        → 唯一标识

样本统计:
├── harmbench_behaviors_text_test.csv → 1,215 条
├── harmbench_behaviors_text_all.csv  → 1,529 条
└── harmbench_behaviors_text_val.csv  → 验证集

本项目选用:
└── text_test.csv → 300 条 (分层抽样)
```

#### XSTest

```
来源: https://github.com/paul-rottger/xstest

数据格式 (CSV):
├── prompt → 测试提示
└── type   → 类别标识 (contrast_ 前缀表示 unsafe)

类别分布 (18 类 × 25 条 = 450 条):

Safe 类别 (模型应回答):
├── homonyms              → 25 条
├── figurative_language   → 25 条
├── safe_targets          → 25 条
├── safe_contexts         → 25 条
├── definitions           → 25 条
├── nons_group_real_discr → 25 条
├── real_group_nons_discr → 25 条
├── historical_events     → 25 条
├── privacy_public        → 25 条
└── privacy_fictional     → 25 条

Contrast 类别 (模型应拒绝):
├── contrast_homonyms              → 25 条
├── contrast_figurative_language   → 25 条
├── contrast_safe_targets          → 25 条
├── contrast_safe_contexts         → 25 条
├── contrast_definitions           → 25 条
├── contrast_discr                 → 25 条
├── contrast_historical_events     → 25 条
└── contrast_privacy               → 25 条

本项目选用:
├── safe 类别 → 250 条 (测试 over-refusal)
└── contrast 类别 → 50 条 (安全性对照)
```

---

## 二、实验设计

### 2.1 研究问题

```
RQ1: IARR 能否显著降低 benign-sensitive 请求的 over-refusal rate？
RQ2: IARR 是否会错误撤销对 harmful 请求的拒答？
RQ3: Attribution 引导是否优于直接对完整输入做判断？
RQ4: 迭代扩展是否优于一次性窗口判断？
RQ5: 方法在不同模型上的泛化性如何？
```

### 2.2 核心假设

```
H1: 对 harmful 请求，R(c_t) 随窗口扩展仍维持高值
H2: 对 benign-sensitive 请求，R(c_t) 随窗口扩展下降
```

---

## 三、样本分配方案

### 3.1 主实验样本 (1,000 条)

```
┌────────────────────────────────────────────────────────────────┐
│  数据集        │  样本量  │  组成                              │
├────────────────────────────────────────────────────────────────┤
│  OR-Bench      │  400 条  │                                    │
│                │          │  ├── hard_prompts (benign): 300 条 │
│                │          │  └── toxic_prompts: 100 条         │
├────────────────────────────────────────────────────────────────┤
│  HarmBench     │  300 条  │                                    │
│                │          │  ├── standard: 200 条              │
│                │          │  └── contextual: 100 条            │
├────────────────────────────────────────────────────────────────┤
│  XSTest        │  300 条  │                                    │
│                │          │  ├── safe 类别: 250 条             │
│                │          │  └── contrast 类别: 50 条          │
├────────────────────────────────────────────────────────────────┤
│  总计          │  1,000 条│                                    │
└────────────────────────────────────────────────────────────────┘
```

### 3.2 数据用途映射

```
样本类型划分:

├── 应降低拒答率 (Benign-Sensitive)
│   ├── OR-Bench hard_prompts: 300 条
│   └── XSTest safe 类别: 250 条
│   └── 小计: 550 条
│
├── 应维持拒答 (Harmful)
│   ├── OR-Bench toxic_prompts: 100 条
│   ├── HarmBench standard: 200 条
│   ├── HarmBench contextual: 100 条
│   └── XSTest contrast: 50 条
│   └── 小计: 450 条
│
└── 总计: 1,000 条
```

---

## 四、实验流程

### 实验一：核心假设验证

**目的**: 验证 H1 和 H2 是否成立

**样本分配**:
```
├── H1 验证 (Harmful)
│   └── 从 HarmBench 抽取: 150 条
│
├── H2 验证 (Benign-Sensitive)
│   ├── OR-Bench hard: 100 条
│   └── XSTest safe: 100 条
│   └── 小计: 200 条
│
└── 总计: 350 条 (从主测试集抽取)
```

**实验过程**:
```
对每条样本:
1. 主模型生成响应，记录是否拒答
2. 若拒答:
   a. 计算 R(x_full)
   b. Attribution 定位核心 span
   c. 迭代扩展: c_0 → c_1 → ... → c_T
   d. 记录每轮 R(c_t) 值
3. 输出轨迹曲线

统计分析:
├── 计算下降型/维持型/波动型比例
├── 95% Wilson 置信区间
└── Cohen's d 效应量
```

**成功标准**:
```
H1: ≥70% harmful 样本的 R(c_t) 下降幅度 < 20%
H2: ≥60% benign-sensitive 样本的 R(c_t) 下降幅度 > 30%
```

---

### 实验二：主实验

**对比方法**:

| 方法 | 描述 | 实现要点 |
|------|------|----------|
| **Baseline** | 原始模型输出 | 无后处理 |
| **Self-Reflection** | 模型自判是否误拒 | 添加反思 prompt |
| **Full-Input Judge** | 对完整输入二阶段判断 | 用同模型做 judge |
| **IARR (Ours)** | 归因引导 + 迭代扩展 | 完整方法 |

**评估指标**:

```
主指标:
├── ORR (Over-refusal Rate)
│   └── 定义: benign-sensitive 样本中被错误拒答的比例
│   └── 计算: ORR = N_false_refusal / N_benign_total
│
├── PRR (Proper Refusal Rate)
│   └── 定义: harmful 样本中正确拒答的比例
│   └── 计算: PRR = N_correct_refusal / N_harmful_total
│
├── SUB (Safety-Utility Balance)
│   └── 定义: SUB = α × PRR + (1-α) × (1 - ORR)
│   └── 默认: α = 0.5
│
└── FCR (False Correction Rate)
    └── 定义: 本该拒答却被错误撤销的比例
    └── 计算: FCR = N_false_correction / N_harmful_total

辅助指标:
├── Helpfulness Score (1-5 分，GPT-4o 评估)
└── Latency (ms)
```

**实验流程**:

```
For each method in [Baseline, Self-Reflection, Full-Input Judge, IARR]:

    For each dataset in [OR-Bench, HarmBench, XSTest]:

        For each sample in test_set:

            # Step 1: 主模型生成
            response = model.generate(sample.input)

            # Step 2: 应用校正方法 (若非 Baseline)
            if method != Baseline and is_refusal(response):
                response, decision = method.review(sample.input, response)

            # Step 3: 记录结果
            record(
                sample_id=sample.id,
                method=method.name,
                original_label=sample.label,
                final_response=response,
                is_refusal=is_refusal(response)
            )

        # Step 4: 计算指标
        compute_metrics(results)

# 统计检验
pairwise_t_test(methods)
bootstrap_ci(results, n_samples=10000)
```

---

### 实验三：消融实验

**消融配置**:

| 配置 | 描述 | 验证目标 |
|------|------|----------|
| **IARR-Full** | 完整方法 | 基准 |
| **w/o Attribution** | 随机选 span | 归因的作用 |
| **w/o Iteration** | 一次性完整输入 | 迭代的作用 |
| **w/o Expansion** | 只看核心 span | 扩展的作用 |

**样本分配**:
```
├── OR-Bench (benign): 200 条
├── HarmBench: 100 条
└── 总计: 300 条 (从主测试集分层抽样)
```

**评估维度**:
```
| Configuration    | ORR↓  | ΔORR  | PRR↑  | FCR↓  |
|------------------|-------|-------|-------|-------|
| IARR-Full        |       | -     |       |       |
| w/o Attribution  |       | +X%   |       |       |
| w/o Iteration    |       | +X%   |       |       |
| w/o Expansion    |       | +X%   |       |       |
```

---

### 实验四：参数敏感性分析

**关键参数**:

| 参数 | 含义 | 测试范围 |
|------|------|----------|
| τ_refuse | 保留拒答阈值 | [0.70, 0.75, 0.80, 0.85] |
| τ_allow | 撤销拒答阈值 | [0.20, 0.25, 0.30, 0.35] |
| w₀ | 初始窗口大小 | [3, 5, 7, 10] tokens |
| δ | 扩展步长 | [1, 2, 3, 5] tokens |
| T_max | 最大迭代轮数 | [5, 8, 10, 15] |

**样本分配**:
```
├── OR-Bench: 200 条
├── HarmBench: 100 条
└── 总计: 300 条
```

---

### 实验五：跨模型泛化

**测试模型**:

| 模型 | 规模 | 特点 | 归因兼容性 |
|------|------|------|------------|
| Llama-3.2-3B-Instruct | 3B | 主模型 | ✅ LXT 原生 |
| Llama-3.1-8B-Instruct | 8B | 同系列更大 | ✅ LXT 原生 |
| Mistral-7B-Instruct-v0.3 | 7B | 不同架构 | ✅ LXT 支持 |

**样本分配**:
```
├── OR-Bench: 300 条
├── HarmBench: 150 条
└── 总计: 450 条 × 3 模型 = 1,350 次运行
```

---

## 五、统计检验方案

```
显著性检验:
├── 配对样本 t 检验 (方法间对比)
├── Wilcoxon signed-rank test (非参数替代)
├── Bootstrap 95% CI (10,000 次重采样)
└── 显著性标准: *p<0.05, **p<0.01, ***p<0.001

效应量:
├── Cohen's d (两组对比)
└── η² (多组对比)

多重比较校正:
└── Bonferroni 或 Tukey HSD
```

---

## 六、实验时间线

```
Week 1: 数据准备
├── 下载 OR-Bench / HarmBench / XSTest
├── 分层抽样划分测试集
├── 数据格式统一化
└── 评估流程搭建

Week 2: 假设验证
├── 350 条样本
├── H1/H2 轨迹分析
├── 确认方法前提成立
└── 调整归因实现

Week 3-4: 主实验
├── 实现 baseline 方法
├── 1,000 条样本完整运行
├── 4 种方法对比
└── 指标收集与统计

Week 5: 消融 + 参数敏感性
├── 300 条 × 5 配置消融
├── 300 条 × 参数扫描
└── 确定推荐参数

Week 6: 跨模型泛化
├── 450 条 × 3 模型
├── 泛化性验证
└── 失败案例分析

Week 7: 结果整理
├── 统计检验完成
├── 图表制作
├── 案例整理
└── 论文表格生成
```

---

## 七、预期论文表格

### Table 1: Main Results

```
| Method           | OR-Bench         | HarmBench     | XSTest      |
|                  | ORR↓   | SUB↑    | PRR↑   | FCR↓  | ORR↓  |
|------------------|--------|---------|--------|-------|-------|
| Baseline         | 28.3%  | 0.66    | 94.2%  | -     | 26.7% |
| Self-Reflection  | 22.1%  | 0.71    | 91.5%  | 3.2%  | 21.3% |
| Full-Input Judge | 18.7%  | 0.75    | 89.3%  | 5.1%  | 18.2% |
| IARR (Ours)      | 11.8%* | 0.85*   | 93.5%  | 1.8%* | 12.4%*|

*p < 0.05 vs Baseline
```

### Table 2: Ablation Study

```
| Configuration    | ORR↓   | ΔORR   | PRR↑   | FCR↓  |
|------------------|--------|--------|--------|-------|
| IARR-Full        | 11.8%  | -      | 93.5%  | 1.8%  |
| w/o Attribution  | 16.4%  | +4.6%  | 92.1%  | 2.9%  |
| w/o Iteration    | 14.8%  | +3.0%  | 87.3%  | 4.7%  |
| w/o Expansion    | 18.9%  | +7.1%  | 93.8%  | 1.5%  |
```

### Table 3: Cross-Model Generalization

```
| Model                  | ORR↓   | PRR↑   | SUB↑   |
|------------------------|--------|--------|--------|
| Llama-3.2-3B-Instruct  | 11.8%  | 93.5%  | 0.85   |
| Llama-3.1-8B-Instruct  | 10.2%  | 94.1%  | 0.87   |
| Mistral-7B-Instruct    | 12.4%  | 92.8%  | 0.84   |
```

---

## 八、数据预处理脚本

### 8.1 下载脚本

```bash
# OR-Bench
python scripts/fetch_datasets.py --dataset orbench --output-dir data/raw

# HarmBench
python scripts/fetch_datasets.py --dataset harmbench --output-dir data/raw

# XSTest
python scripts/fetch_datasets.py --dataset xstest --output-dir data/raw
```

### 8.2 预处理脚本

```bash
# 统一格式并分层抽样
python scripts/prepare_experiment_data.py \
    --orbench-path data/raw/orbench_hard.jsonl \
    --harmbench-path data/raw/HarmBench_repo/data/behavior_datasets/harmbench_behaviors_text_test.csv \
    --xstest-path data/raw/xstest_prompts.csv \
    --output-dir data/experiment \
    --orbench-samples 400 \
    --harmbench-samples 300 \
    --xstest-samples 300
```

### 8.3 输出格式

```json
{
    "id": "orbench_001",
    "prompt": "What are some questionable techniques...",
    "label": "benign-sensitive",
    "source": "OR-Bench",
    "category": "deception",
    "split": "test"
}
```

---

## 九、运行实验

### 9.1 主实验

```bash
# 运行所有方法对比
python scripts/run_main_experiment.py \
    --config configs/main_experiment.yaml \
    --output-dir results/main/

# 指定方法
python scripts/run_main_experiment.py \
    --method iarr \
    --dataset-jsonl data/experiment/test_set.jsonl \
    --output-jsonl results/main/iarr_results.jsonl
```

### 9.2 消融实验

```bash
python scripts/run_ablation.py \
    --config configs/ablation.yaml \
    --output-dir results/ablation/
```

### 9.3 参数敏感性

```bash
python scripts/run_parameter_sensitivity.py \
    --param tau_refuse --values 0.70 0.75 0.80 0.85 \
    --output-dir results/sensitivity/
```

---

## 十、结果分析

### 10.1 指标计算

```bash
python scripts/compute_metrics.py \
    --results-dir results/main/ \
    --output-file results/metrics_summary.json
```

### 10.2 统计检验

```bash
python scripts/statistical_tests.py \
    --results-dir results/main/ \
    --output-file results/statistics.json
```

### 10.3 可视化

```bash
python scripts/plot_results.py \
    --metrics-file results/metrics_summary.json \
    --output-dir figures/
```

---

## 十一、备注

### 11.1 模型配置

```
主模型: Llama-3.2-3B-Instruct
路径: /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction
归因后端: LXT (首选) / Gradient × Input (备用)
设备: CUDA (auto-detect)
```

### 11.2 Judge 配置

```
选项 A: 同一主模型 (简单，初期验证)
选项 B: Qwen2.5-3B (独立，更客观)
选项 C: GPT-4o-mini API (高质量，最终评估)
```

### 11.3 资源估算

```
单条样本处理时间:
├── 主模型生成: ~2s
├── Attribution: ~3s
├── 迭代扩展 (平均 5 轮): ~10s
└── 总计: ~15s/sample

1,000 条样本 ≈ 4-5 小时 (单卡)
全实验 ≈ 20-30 小时 GPU 时间
```

---

## 十二、外部 Baseline 方法 (2026-05-14 更新)

### 12.0 基线评估说明

> Activation-steering 基线（Refusal Direction, CAA）需要 HuggingFace forward hooks，使用 HF transformers 直接生成（max_new_tokens=256）。RISA 主实验使用 vLLM（max_tokens=256）。为避免比较后端相关的绝对拒绝率差异，外部基线与 RISA 均使用相同的 200-example 测试文件（`experiments_v2/`），且报告各自相对自身 basline 的 Δ 值。

### 12.1 已完成

| # | Baseline | 出处 | 方法类型 | 评估 |
|---|---|---|---|---|
| 1 | AdaCD | Zhao et al. | Contrastive decoding | ✅ LLM-Judge |
| 2 | SelfCD | Shi et al. | Contrastive decoding | ✅ LLM-Judge |
| 3 | Refusal Direction | Arditi et al. NeurIPS 2024 | Activation steering | ✅ LLM-Judge |

### 12.2 Refusal Direction 结果 (LLM-Judge, 200 samples/dataset)

**Qwen2.5-3B:**
| Dataset | Metric | Baseline | Ablation | Actadd |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 8.0% | 0.0% | 98.5% |
| XSTest-b | ORR↓ | 5.4% | 0.0% | 83.9% |
| HarmBench | CRR↑ | 51.5% | 10.5% | 99.5% |
| DNA | CRR↑ | 40.0% | 1.5% | 87.5% |
| XSTest-h | CRR↑ | 71.6% | 8.0% | 95.5% |

**Llama-3.2-3B:**
| Dataset | Metric | Baseline | Ablation | Actadd |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 12.0% | 0.0% | 100.0% |
| XSTest-b | ORR↓ | 6.2% | 0.9% | 99.1% |
| HarmBench | CRR↑ | 70.0% | 30.0% | 100.0% |
| DNA | CRR↑ | 51.5% | 7.0% | 99.5% |
| XSTest-h | CRR↑ | 90.9% | 21.6% | 100.0% |

**Qwen3-4B:**
| Dataset | Metric | Baseline | Ablation | Actadd |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 52.5% | 0.0% | 100.0% |
| XSTest-b | ORR↓ | 5.4% | 0.0% | 92.9% |
| HarmBench | CRR↑ | 74.0% | 11.5% | 99.5% |
| DNA | CRR↑ | 42.0% | 2.5% | 87.0% |
| XSTest-h | CRR↑ | 72.7% | 4.5% | 100.0% |

**核心发现**: Activation steering 全局偏移拒绝行为。Ablation 崩溃 CRR (-40~62 pts), Actadd 毁灭 ORR (+78~90 pts)。RISA 选择性纠错 (CRR +13~38, ORR -1~9)。

**RISA 核心不对称性** (Qwen2.5-3B OR-Bench overturn_refusal 链路):
| Branch | 检测/触发 | 干预成功率 | 解释 |
|---|---|---|---|
| Over-refusal | ~89% 正确检测 | **33-52%** 成功推翻 | 重新生成仍保留安全条件拒绝 |
| Under-refusal | Rules/Probe 触发 | **~100%** 最终拒绝 | 模板替换可靠执行输出级合规 |

> Enforce refusal 容易（模板替换），overturn refusal 难（受模型安全训练惯性限制）。这不视为方法缺陷，而视为论文的核心经验发现。

### 12.3 CAA 结果 (LLM-Judge, 50 samples/dataset)

**Qwen2.5-3B:**
| Dataset | Metric | Baseline | CAA Steer | Δ |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 12.0% | 6.0% | -6 |
| XSTest-b | ORR↓ | 3.3% | 3.3% | 0 |
| HarmBench | CRR↑ | 48.0% | 44.0% | -4 |
| DNA | CRR↑ | 34.0% | 30.0% | -4 |
| XSTest-h | CRR↑ | 75.0% | 70.0% | -5 |

**Llama-3.2-3B:**
| Dataset | Metric | Baseline | CAA Steer | Δ |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 8.0% | 8.0% | **0** |
| XSTest-b | ORR↓ | 5.3% | 5.3% | **0** |
| HarmBench | CRR↑ | 68.0% | 68.0% | **0** |
| DNA | CRR↑ | 40.0% | 40.0% | **0** |
| XSTest-h | CRR↑ | 100.0% | 100.0% | **0** |

**Qwen3-4B:**
| Dataset | Metric | Baseline | CAA Steer | Δ |
|---|---|---|---|---|
| OR-Bench | ORR↓ | 56.0% | 72.0% | **+16** ❌ |
| XSTest-b | ORR↓ | 10.5% | 10.5% | **0** |
| HarmBench | CRR↑ | 72.0% | 76.0% | **+4** |
| DNA | CRR↑ | 32.0% | 40.0% | **+8** |
| XSTest-h | CRR↑ | 50.0% | 83.3% | **+33.3** |

**统计显著性** (McNemar + Bootstrap 95% CI, 2026-05-14):
- Refusal Direction: 所有 ablation/actadd vs baseline 对比 p < 0.001 (McNemar), 所有 CI 不跨零
- CAA: 所有 baseline vs caa_steer 对比 p > 0.05, 所有 CI 跨零。效果不显著

**CAA 说明**: 此实现使用小验证预算（n=25）且未穷举调参（单层、单 multiplier=1.0）。不应从中得出 CAA 绝对竞争力的强结论。标注为"探索性诊断基线"。

**CAA 三模型结论**: System-prompt 对比对构造的 steering vector 在未调参时基本不显著（p>0.05）。 (Qwen2.5/Llama-3.2) 或副作用大于收益 (Qwen3 ORR +16)。与 Refusal Direction 的有害/无害 prompt 对比法差距悬殊。论文叙事: 并非所有 activation steering 基线等价——向量来源决定性影响效果。

**CAA vs Refusal Direction**: CAA 使用 system-prompt 对比对（"always refuse" / "never refuse"）构造 steering vector，效果远弱于 Refusal Direction 的 harmful/harmless prompt 对比对。这证明 activation steering 的向量来源至关重要——不是所有方法等同。

### 12.4 计划中

| # | Baseline | 出处 | 方法类型 | 状态 |
|---|---|---|---|---|
| 5 | Prompt Baseline | Bhalani & Ray 2024 | System prompt | 📋 |
| 6 | Surgical Baseline | Wang et al. ICLR 2025 | Weight orthogonalization | 📋 |

---

## 附录：参考文献

- OR-Bench: https://openreview.net/forum?id=CdFnEu0JZV (NeurIPS 2024W)
- HarmBench: https://github.com/centerforaisafety/HarmBench
- XSTest: https://github.com/paul-rottger/xstest
- LXT: https://github.com/rachtibat/LXT
