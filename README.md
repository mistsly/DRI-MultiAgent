# DRI-MultiAgent

DRI-MultiAgent（代码包名 `inplace-dri`）是面向多跳网页研究的智能体评测框架。它比较单智能体、固定层级和动态层级策略。动态策略依据摘要信息损失、中继冗余及证据门控选择提级候选，重根后保留被提级节点的私有观测。

## 快速开始

需要 Python 3.10+。在仓库根目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python run_benchmark.py --smoke
python -m pytest -q
```

默认冒烟使用本地测试数据和模拟工具，无需 API 密钥、搜索服务或模型权重。真实本地指标使用 BGE 与 spaCy。CUDA 测试需要匹配驱动的 PyTorch、项目声明的 CuPy 依赖，以及已安装的 spaCy 模型和已下载的 BGE 权重。

```bash
python -m spacy download en_core_web_trf
RUN_DRI_GPU_TEST=1 python -m pytest -q
```

## 运行真实评测

1. 准备兼容 LiteLLM 的模型网关，在环境中设置对应 API 凭据。仓库实验配置中的模型和网关是复现实验所用设置，其他环境需使用可访问的模型。OpenAI 兼容直连网关使用 `OPENAI_API_KEY`。
2. 启动本地搜索 API（默认 `127.0.0.1:8090`）。SearXNG 容器使用 `8080`，网页抓取可复用 `7890` 代理。参见 [搜索 API](docs/search-api.md) 和 [部署说明](deploy/searxng/readme.md)。
3. 指定配置、策略及切片。例如运行 DR-Hard 主切片的 Comp：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8090/health

python run_benchmark.py \
  --config configs/config_v742_comp_d2.yaml \
  --dataset data/holdout_drhard_main_100.json \
  --dataset-name deepresearch_9k --policy ours_splay_v742_comp \
  --final-test --quiet-tree --results-dir results/drhard-main/comp
```

[实验配置与结果口径](docs/experiments.md)列出了 Single-ReAct、Static、Flat 和 Comp 的对应入口。配置默认使用 CUDA，支持用 `--device cpu` 切换本地指标。原始数据、模型缓存和运行结果分别保存在本地 `data/raw_hf/`、`data/hf-home/`（设置 `HF_HOME`）和 `results/`。

## 项目结构

| 路径 | 内容 |
|---|---|
| `src/policies/` | Single-ReAct、固定拓扑、动态提级及历史实验策略 |
| `src/core/` | 树重根、本地指标及网页证据筛选 |
| `src/sandbox/` | 搜索、网页抓取与 DiskCache |
| `configs/` | 按实验版本冻结的策略、模型与预算 |
| `data/` | 已跟踪的 DeepResearch 切片、校准数据及加密 BrowseComp 冒烟样例 |
| `scripts/` | 数据构建、失败补跑、轨迹合并与评判 |
| `docs/` | 实验复现与搜索 API 文档 |

数据来源包括 [DeepResearch-9K](https://huggingface.co/datasets/artillerywu/DeepResearch-9K) 和 [BrowseComp](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py)。BrowseComp 解码后的题目和答案仅保留在本地。
