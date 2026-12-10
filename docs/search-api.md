# 本地搜索 API 接口文档

宿主机侧的 `api_server.py` 提供 REST 接口，优先调用 Docker 中的 SearXNG，无结果或失败时可以回退到 Bing RSS。Docker 和宿主机 Python 的依赖分别见 [部署说明](../deploy/searxng/readme.md)。

默认同机端口为 `127.0.0.1:8090`（API）、`127.0.0.1:8080`（SearXNG）和 `127.0.0.1:7890`（可用代理）。

所有响应均为 UTF-8 JSON，`Content-Type: application/json; charset=utf-8`。

## 通用约定

| 项 | 值 |
|---|---|
| Base URL | `http://127.0.0.1:8090` |
| 编码 | UTF-8 JSON |
| POST 请求体 | JSON 对象；同名参数覆盖 URL 查询参数 |
| 参数校验 | 非法参数返回 `400`，上游失败返回 `502` |

## `GET /health`

返回 API 与 SearXNG 的健康状态。

响应示例：

```json
{
  "api": "ok",
  "searxng": true,
  "searxng_base": "http://127.0.0.1:8080",
  "search_backend": "auto",
  "fallback": "bing_rss",
  "detail": "HTTP 200"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `api` | string | 固定为 `ok` |
| `searxng` | boolean | SearXNG 是否可达 |
| `searxng_base` | string | SearXNG 地址 |
| `search_backend` | string | `auto` / `searxng` / `bing` |
| `fallback` | string/null | `auto` 模式下的回退后端 |
| `detail` | string | SearXNG 探测详情 |

状态码：`200` 表示 API 可用；仅当 `SEARCH_BACKEND=searxng` 且 SearXNG 不可达时返回 `503`。

## `GET /search`

搜索并返回结构化结果。

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `q` | string | 是 | — | 查询词，去除首尾空白后不能为空 |
| `max_results` | int | 否 | `5` | 返回条数，自动裁剪到 `1~50` |

请求示例：

```bash
curl --noproxy '*' -G \
  --data-urlencode 'q=OpenAI' \
  --data 'max_results=5' \
  'http://127.0.0.1:8090/search'
```

响应示例：

```json
{
  "query": "OpenAI",
  "count": 2,
  "backend": "searxng",
  "results": [
    {
      "title": "OpenAI | Research & Deployment",
      "url": "https://openai.com/",
      "content": "Our latest research ...",
      "engine": "google cse",
      "date": "2026-11-18T11:03:00",
      "sitelinks": []
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `query` | string | 原始查询词 |
| `count` | int | 实际返回条数 |
| `backend` | string | `searxng` 或 `bing_rss` |
| `results` | array | 结果列表，元素见下表 |
| `fallback_reason` | string | 仅回退时出现，记录 SearXNG 失败原因 |

`results[]` 元素：

| 字段 | 类型 | 说明 |
|---|---|---|
| `title` | string | 标题 |
| `url` | string | 链接 |
| `content` | string | 摘要或正文片段 |
| `engine` | string | 来源引擎，如 `google cse`、`bing` |
| `date` | string | 发布日期，缺失时为空字符串 |
| `sitelinks` | array | 站内链接列表，元素为 `{title, link}`，可能为空 |

## `POST /search`

与 `GET /search` 等价，参数放在 JSON 请求体中。

```bash
curl --noproxy '*' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"q":"OpenAI","max_results":3}' \
  'http://127.0.0.1:8090/search'
```

响应结构与 `GET /search` 相同。

## `GET /fetch`

抓取网页正文，剔除脚本、样式、导航等标签后返回纯文本，最多 6000 字符。

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `url` | string | 是 | — | 合法 `http(s)` 地址 |
| `mode` | string | 否 | `auto` | `direct` / `proxy` / `auto` |
| `timeout` | int | 否 | `8` | 超时秒数，裁剪到 `1~30` |

`mode` 说明：

- `direct`：直连，不走系统代理。
- `proxy`：走 `http://127.0.0.1:7890` 代理。
- `auto`：先直连，失败或超时后自动切代理。

请求示例：

```bash
curl --noproxy '*' -G \
  --data-urlencode 'url=https://example.com' \
  --data 'mode=auto' \
  'http://127.0.0.1:8090/fetch'
```

响应示例：

```json
{
  "url": "https://example.com",
  "via": "direct",
  "content": "Example Domain ..."
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `url` | string | 请求地址 |
| `via` | string | `direct` / `proxy` / `proxy_fallback` |
| `content` | string | 提取出的正文，最多 6000 字符 |

## `POST /fetch`

与 `GET /fetch` 等价。

```bash
curl --noproxy '*' -X POST \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com","mode":"auto"}' \
  'http://127.0.0.1:8090/fetch'
```

## `GET /`

返回端点清单，便于自查。

```json
{"endpoints": ["GET /health", "GET /search?q=<关键词>&max_results=5", "..."]}
```

## 错误响应

统一格式：

```json
{"error": "错误描述"}
```

| 状态码 | 场景 |
|---|---|
| `400` | 缺少 `q` / `url`，参数不是整数，`mode` 非法，POST 体不是 JSON 对象 |
| `404` | 路径不存在 |
| `502` | SearXNG、Bing 或网页抓取失败 |
| `503` | 仅 `SEARCH_BACKEND=searxng` 时 SearXNG 不可达 |

## 环境变量

启动 `api_server.py` 时可配置：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SEARXNG_BASE` | `http://127.0.0.1:8080` | SearXNG 地址 |
| `FETCH_PROXY` | `http://127.0.0.1:7890` | `fetch` 的代理地址 |
| `API_HOST` | `127.0.0.1` | API 监听地址 |
| `API_PORT` | `8090` | API 监听端口 |
| `SEARCH_BACKEND` | `auto` | `auto` 自动回退；`searxng` 只用 SearXNG；`bing` 只用 Bing RSS |

## Python 调用示例

```python
import requests

BASE = "http://127.0.0.1:8090"

hits = requests.get(
    f"{BASE}/search",
    params={"q": "Python asyncio tutorial", "max_results": 3},
    proxies={"http": None, "https": None},
    timeout=20,
).json()

for item in hits["results"]:
    print(item["title"], item["url"])

page = requests.get(
    f"{BASE}/fetch",
    params={"url": hits["results"][0]["url"], "mode": "auto"},
    proxies={"http": None, "https": None},
    timeout=30,
).json()
print(page["via"], len(page["content"]))
```

## 在 DRI agent 中启用

项目 `src/sandbox/web_env.py` 已支持 `SEARCH_API_BASE`。在宿主机运行：

```bash
SEARCH_API_BASE=http://127.0.0.1:8090 python run_benchmark.py --smoke --live
```

默认配置通过 `sandbox.search_api_base` 启用本 API，环境变量 `SEARCH_API_BASE` 可以覆盖。将地址置空后可使用 `SERPER_API_KEY`。查询缓存和摘要索引按搜索服务隔离，网页正文缓存可继续复用。DRI 使用 `/search`，网页正文继续由项目沙盒下载。

若评测进程位于容器内，应按实际 Docker 网络验证容器到 API 的连接。桥接容器与宿主机的回环地址相互独立。

## 注意事项

- API 无内置鉴权。同机评测使用默认回环监听。
- 旧 Serper 查询和摘要 cache 仅在 Serper 路径下使用，无需清理原有 DiskCache。
- 终端执行 `curl` 时建议加 `--noproxy '*'`，避免系统代理把本地请求转发出去。
