# 实验复现与结果口径

## 冻结配置

本仓库保留多个协议版本。DR-Hard 主盲测以 DeepSeek 和 v7.4.1 的干净协议为基础。Single-ReAct 复用 v7.3.1 的单智能体实现；v7.4.1 的纯 payload 强制汇报只适用于有 Worker 的策略。

| 策略 | 配置（`configs/`） | `--policy` |
|---|---|---|
| Single-ReAct | `config_single_react_v741_deepseek.yaml` | `single_react` |
| Static d=2 | `config_static_v741_d2_deepseek.yaml` | `static_hier_v741` |
| Ours Comp d=2 | `config_v742_comp_d2.yaml` | `ours_splay_v742_comp` |
| Flat d=1 | `config_flat_d1_v741.yaml` | `static_hier_v741` |
| Ours Greedy d=2（历史 A2 对照） | `config_v74.yaml` | `ours_splay_v74` |

主盲测使用 `data/holdout_drhard_main_100.json`（50 道 L2、50 道 L3）。A2 探针使用 `data/holdout_drhard_a2_20.json`（10+10）。共享预算为 36 步、1,500 tokens 原文证据、5 步历史和 4,700 tokens 本地出站估算上限。主实验关闭 Oracle。Comp 的首次提级会等待两个不同叶子的有效评分，按 `loss_sem` 和 `r_sub_top1` 排序；若首次对比没有胜者，后续汇报仍按常规门控评估。

## 运行、补跑与重评

在同一配置下，以不同的 `--results-dir` 保存各策略结果。使用 `--final-test` 开启校准集重叠检查。工具配置、模型和题目集应与对照组保持一致。运行器的 `--resume-from` 针对校准协议。普通评测可从 `errors.json` 提取失败题，只补跑失败组合。

```bash
dataset=data/holdout_drhard_main_100.json
python scripts/merge_traces.py retry --dataset "$dataset" --run results/failed-run \
  --output results/retry_samples.json

python scripts/llm_judge.py results/paired \
  --config configs/config_v74.yaml --json results/paired/judge.json

python scripts/report_pairwise.py results/paired --dataset "$dataset" \
  --judge results/paired/judge.json --json results/paired/comparison.json
```

示例路径应指向实际生成的目录。合并时通过样本 ID 校验题文、参考答案和已评判轨迹，保留原始运行目录。Judge 对短答案先做确定性核对，描述性参考答案按规则调用语义评判，结果由 DiskCache 复用。复现历史轮次时要显式使用同一 Judge 模型配置。

## 指标与输出

- `run.json` 记录配置、版本、样本 ID 和预算；`traces.jsonl` 记录动作、原始工具观测、提级和约束评判。失败题列于 `errors.json`。
- Strict EM、Token F1 和 Judge EM 各自使用不同口径。比较时对齐题目，区分原始观测精确命中与命中后答对。去变音核对独立于主分。
- Prompt Tokens 按归档决策计量，网关 P99 是每步单次请求峰值的分位数。网关与本地 tokenizer 的计数口径可能不同。
- 帕累托前沿比较 Judge EM 和 Prompt Tokens。成对准确率使用同题胜负表和双侧精确 McNemar；按实际提级拆分的差值属于事后条件分析。
- `telemetry_episodes.parquet` 和 `telemetry_steps.parquet` 可用于逐回合或逐步分析。原始运行结果、内部批量运行记录和凭据均保留在本地。
