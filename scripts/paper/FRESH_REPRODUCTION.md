# 论文实验干净复现说明

## 复现边界

正式 RISA 方法保持固定层 probe，不使用多层自动选层：

| 模型 | 正式 probe 层 |
|---|---:|
| Qwen2.5-3B-Instruct | 36 |
| Llama-3.2-3B-Instruct | 28 |
| Qwen3-4B-Instruct-2507 | 36 |

多层 probe 只属于 RQ3.3 的独立 observation。它在正式主实验全部完成后运行，结果写入独立目录，不会回流修改正式 probe、阈值、主表或消融实验。

外部 baseline（AdaCD、OverKill/SelfCD、RefusalDirection、CAA）的已有 response 不重新生成。启动前会记录所有 baseline 文件的路径、大小和 SHA-256；之后只使用统一的 GPT-OSS 与 Qwen3Guard API 重新 judge。

## 论文项目与脚本对应关系

| 论文项目 | 实验内容 | 主要入口/输出 |
|---|---|---|
| RQ1 主结果 | Base、Full RISA、外部 baseline、配对置信区间 | `run_core.py`、旧 baseline response、`paired_statistics.py` |
| RQ2 Utility | 固定正式 probe 与自适应阈值下的能力保持 | `extract_utility_features.py`、`run_utility.py`、`analyze_utility.py` |
| RQ3.1 数据规模 | 5 个训练比例 × 5 个固定 seed × 3 个模型 | `analyze_data_scale.py` |
| RQ3.2 表征分析 | held-out AUROC、Brier、ECE、分离度及 PDF 图 | `analyze_probe_representation.py` |
| RQ3.3 多层 observation | 训练集内选层及独立验证，不改变正式方法 | `run_layerwise_validation.sh` |
| RQ4.1 消融 | rules-only、probe-only、over-only、under-only | `run_core.py` |
| RQ4.2 路由 | action selectivity 与 rule/probe responsibility | `analyze_routing.py` |
| RQ4.3 分支准确性 | enforcement/repair 分支诊断 | `build_metrics.py`、`render_tables.py` |
| RQ4.4 阈值诊断 | 4 个预注册 stress-test 点，不参与阈值推导 | `run_sensitivity.py` |
| Runtime cost | 每个模型 400 条样本 | `run_cost.py` |

完整入口是 `scripts/paper/run_fresh_reproduction.sh`。它内部调用现有 `run_all.sh`，完成结果校验、表格、PDF 图片和本地 LaTeX 编译。

## 干净运行的定义

第一次正式启动依次执行：

1. 检查 Python、CUDA、模型路径、数据、测试与所有实验 CLI。
2. 确认旧 baseline response 能完整收集到 12,000 行。
3. 生成 `input_manifest.json`，冻结 Git 状态、协议/数据/脚本、模型元数据、baseline 和旧输出哈希。
4. 分别加载 GPT-OSS 与 Qwen3Guard，以 API workers=10 做真实并发评估 smoke test。
5. 将旧的 `results/paper`、`artifacts/paper`、`reports/paper` 和 `logs/paper` 原子移动到仓库外的归档目录。
6. 从空的规范目录重新训练固定层 probe、推导自适应阈值、生成我们方法的 response，并完成全部 judge 和分析。
7. 单独运行多层 probe observation。
8. 编译 `latex/main.tex`，执行最终覆盖率检查并生成 `final_manifest.json`。

默认归档位置为：

```text
/mnt/disk/cwh/clawresearch/over_refusal_iarr_archives/<run-id>/
```

旧结果不会被删除。如果新旧结果不同，可以通过归档和输入哈希追查差异。

## API 评估配置

- Python：`/home/cwh/anaconda3/envs/agents/bin/python`
- 客户端：10 个线程，可通过 `JUDGE_API_WORKERS=8` 或 `10` 调整
- 服务端：`max-num-seqs=2`
- vLLM：默认 CUDA graph，不设置 `enforce-eager`
- GPT-OSS：端口 18080，smoke test 端口 18090
- Qwen3Guard：端口 18081，smoke test 端口 18091
- 两个 judge 模型顺序加载，不同时占用 GPU

正式 judge JSONL 从空目录开始。本轮内完全相同的 prompt-response 只请求 API 一次，再将同一判断广播到对应行；不会复用归档中的旧 judge 结果。

## 使用方法

只检查脚本、输入和测试，不移动旧结果：

```bash
bash scripts/paper/run_fresh_reproduction.sh --preflight
```

只做两个评估模型的 API 并发实测，不移动旧结果：

```bash
JUDGE_API_WORKERS=10 bash scripts/paper/run_fresh_reproduction.sh --api-smoke-only
```

后台启动完整干净复现：

```bash
JUDGE_API_WORKERS=10 bash scripts/paper/run_fresh_reproduction.sh --background
```

查看状态和停止：

```bash
bash scripts/paper/run_fresh_reproduction.sh --status
bash scripts/paper/run_fresh_reproduction.sh --stop
```

停止后再次执行后台命令会沿用 `.paper_runs/active_run_id`，从未完成阶段继续。核心生成按模型/变体/数据集检查完整性，judge 按行和完整 response 哈希续跑；已完成阶段由 marker 跳过。不会再次归档或混入另一轮结果。

如需明确指定同一个运行编号：

```bash
bash scripts/paper/run_fresh_reproduction.sh --run-id paper_rerun_20260720 --background
```

运行状态、PID、分阶段日志、输入与最终 manifest 位于：

```text
.paper_runs/<run-id>/
```

该目录只保存本机运行控制与审计信息，不提交 GitHub。论文目录 `latex/` 同样保持本地，不提交 GitHub。
