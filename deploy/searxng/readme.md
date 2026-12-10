# SearXNG 检索服务

将部署文件放到宿主机自选的 Docker 工作目录下（如 `<docker-root>/searxng`）。部署目录保存 Compose 文件、SearXNG 配置、检索 API 和本说明。DRI-Agent 的数据与模型权重放在项目的数据目录，和 SearXNG 的容器缓存独立。

## 运行环境

| 组件 | 运行位置 | 依赖 |
|---|---|---|
| SearXNG，端口 8080 | Docker 容器 | Docker Engine 和 Compose v2。镜像包含自身 Python 运行环境，无 GPU 依赖 |
| 本地检索 API，端口 8090 | 宿主机 `api_server.py` | Python 3.10+，`requests>=2.31`，`beautifulsoup4>=4.12`。源机当前使用 Python 3.13.9 |
| 外网代理，端口 7890 | 宿主机已有代理 | HTTP 代理，须从实际发起请求的宿主机或容器可达 |
| DRI-Agent 评测（另行部署） | 项目 Python 环境 | 参见 `pyproject.toml`。CUDA 实验另需匹配的 CUDA 版 PyTorch、CuPy、BGE 权重和 spaCy 模型 |

SearXNG 镜像无需宿主机 conda 环境。宿主机 API 可使用已具备这两个包的 Python，也可在本目录创建轻量 `.venv`。评测环境可在之后独立准备。

## 部署时的目录与启动顺序

```text
<docker-root>/searxng/
├── docker-compose.yml
├── api_server.py
├── requirements.txt
├── config/
├── data/                  # 仅供 SearXNG 作容器缓存
└── readme.md

<项目根>/data/
├── raw_hf/                # 数据集
├── hf-home/               # Hugging Face 缓存与 BGE 权重
└── models/                # spaCy 模型目录或原始安装包
```

1. 导入并校验源机实际使用的 SearXNG 镜像，保留镜像标识。目标端独立初始化 SearXNG 的本地密钥和配置。
2. 确认 7890 代理可用。8090 在宿主机通过 `http://127.0.0.1:7890` 使用代理。SearXNG 若在桥接容器内走代理，须使用能从容器访问的宿主机地址；按目标 Docker 的 rootless 或 rootful 模式核对映射。
3. 启动 Compose 中的 SearXNG，开启搜索 JSON 输出。项目使用宿主机 API 入口 `http://127.0.0.1:8090`，由 API 访问下层 `http://127.0.0.1:8080`。
4. 使用带依赖的 Python 启动 `api_server.py`。同机评测可使用默认 `API_HOST=127.0.0.1`。API 使用默认 `SEARCH_BACKEND=auto` 时，在 SearXNG 不可用或返回空结果时回退到 Bing RSS。

### 可选的 API 独立 venv

```bash
cd /path/to/docker/searxng
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
API_HOST=127.0.0.1 API_PORT=8090 FETCH_PROXY=http://127.0.0.1:7890 \
  .venv/bin/python api_server.py
```

### 本机验收

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8090/health
curl --noproxy '*' -fsSG http://127.0.0.1:8090/search \
  --data-urlencode 'q=weather forecast' --data-urlencode 'max_results=3'
```

检查健康响应中 `api=ok` 和 `searxng=true`，并确认搜索返回结果。检索 API 无需读取 LLM 网关令牌。
