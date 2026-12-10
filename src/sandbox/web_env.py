"""Read-only public web tools with asynchronous I/O and persistent results."""

import asyncio
import ipaddress
import os
import re
import socket
import ssl
import urllib.parse
import xml.etree.ElementTree
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse

import httpcore
import httpx
import tiktoken
import trafilatura
from diskcache import Cache

_Cached = TypeVar("_Cached")

_SERPER_URL = "https://google.serper.dev/search"
_MAX_PAGE_BYTES = 8 * 1024**2
_SERPER_ITEM = re.compile(r"^- \*\*(.*?)\*\* — ([^\n]*)\n  (\S+)[ \t]*$", re.MULTILINE)

# v2 free-search / free-read stack: all egress is via the local SOCKS/HTTP proxy.
_FREE_PROXY = "http://127.0.0.1:7890"
_WIKI_API = "https://en.wikipedia.org/w/api.php"
_WIKI_UA = "InPlaceDRI-ResearchBot/1.0 (https://example.org; research@example.org)"
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Sec-Ch-Ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Linux"',
    "Upgrade-Insecure-Requests": "1",
}
_WIKI_PAGE = re.compile(
    r"^https?://(?:[a-z]+\.)*wikipedia\.org/wiki/(.+)$", re.IGNORECASE
)
_NAT64_PREFIXES = (
    ipaddress.IPv6Network("64:ff9b::/96"),
    ipaddress.IPv6Network("64:ff9b:1::/48"),
)


class WebToolError(RuntimeError):
    """A recoverable tool failure that can be shown to a research agent."""

    cache_hit: bool | None = None


def _is_http_url(value: object) -> bool:
    try:
        parsed = urlparse(str(value))
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


_SEARCH_BACKENDS = frozenset({"serper", "searxng", "bing_rss", "multi_free"})


def _search_backend(value: object, default: str) -> str:
    name = str(value or "").strip().lower()
    return name if name in _SEARCH_BACKENDS else default


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped or ip.sixtofour or any(ip in prefix for prefix in _NAT64_PREFIXES):
            return False
        if ip.is_site_local or ip.scope_id:
            return False
    return ip.is_global and not ip.is_multicast


async def _public_endpoints(host: str, port: int) -> list[str]:
    try:
        records = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise httpcore.ConnectError("Public hostname resolution failed") from exc
    addresses = list(dict.fromkeys(endpoint[0] for *_, endpoint in records))
    if not addresses or any(not _is_public(address) for address in addresses):
        raise httpcore.ConnectError("Hostname must resolve exclusively to public addresses")
    return addresses


class _PublicNetworkBackend(httpcore.AnyIOBackend):
    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            endpoints = await asyncio.wait_for(_public_endpoints(host, port), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise httpcore.ConnectTimeout("Public hostname resolution timed out") from exc

        # Connect to the checked address. HTTPCore retains the original
        # hostname for connection pooling, TLS validation, and HTTP headers.
        last_error = None
        for address in endpoints:
            try:
                return await super().connect_tcp(
                    address, port, timeout, local_address, socket_options
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_error = exc
        raise httpcore.ConnectError("Could not connect to the public hostname") from last_error


class _PublicHTTPTransport(httpx.AsyncHTTPTransport):
    def __init__(self) -> None:
        # HTTPX handles request translation and exception mapping. Supply a
        # HTTPCore pool with a public-address-only connection backend.
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl.create_default_context(),
            max_connections=64,
            max_keepalive_connections=16,
            http2=True,
            network_backend=_PublicNetworkBackend(),
        )


def _public_url(value: str | httpx.URL) -> httpx.URL:
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, ValueError) as exc:
        raise WebToolError("Invalid webpage URL") from exc
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or url.port not in {None, 80 if url.scheme == "http" else 443}
    ):
        raise WebToolError("Webpages require public HTTP(S) URLs on their standard ports")
    try:
        address = ipaddress.ip_address(url.host)
    except ValueError:
        address = None
    if address is not None and not _is_public(url.host):
        raise WebToolError("Webpage addresses must be public")
    return url.copy_with(fragment=None)


async def _check_page_request(request: httpx.Request) -> None:
    # The hook runs for every hop when HTTPX follows redirects.
    _public_url(request.url)


class WebEnvironment:
    """Own the cache and HTTP clients for one benchmark invocation."""

    def __init__(
        self,
        cache_dir: str | Path = "./.cache_sandbox",
        cache_size_gb: float = 10,
        serper_top_k: int = 10,
        max_webpage_tokens: int = 12000,
        *,
        tokenizer_encoding: str = "cl100k_base",
        webpage_timeout: float = 25.0,
        race_webpage_proxy: bool = False,
        search_api_base: str = "",
        search_provider: str = "",
        free_search_v2: bool = False,
    ) -> None:
        if min(cache_size_gb, serper_top_k, max_webpage_tokens) <= 0:
            raise ValueError("Cache size, search depth, and webpage token limit must be positive")
        if not 0 < webpage_timeout < float("inf"):
            raise ValueError("Webpage timeout must be positive and finite")
        self._webpage_timeout = webpage_timeout
        self._race_webpage_proxy = race_webpage_proxy
        self._free_search_v2 = free_search_v2
        self._cache_dir = cache_dir
        self._cache_size = int(cache_size_gb * 1024**3)
        self._serper_top_k = serper_top_k
        local_base = os.getenv("SEARCH_API_BASE", search_api_base).strip().rstrip("/")
        provider = os.getenv("SEARCH_PROVIDER", search_provider).strip().lower()
        if provider == "serper":
            local_base = ""
        elif provider == "auto":
            local_base = "" if os.getenv("SERPER_API_KEY") else local_base
        self._search_api_base = local_base
        self._search_provider = provider or ("local" if local_base else "serper")
        self._backend_by_query: dict[str, str] = {}
        self._snippet_prefix = (
            ("search-api-snippet-v2", self._search_api_base)
            if self._search_api_base else ("serper-snippet-v1",)
        )
        self._max_webpage_tokens = max_webpage_tokens
        self._tokenizer_encoding = tokenizer_encoding
        self._pending: dict[tuple, asyncio.Task] = {}
        self._cache: Cache | None = None
        self._cache_worker: ThreadPoolExecutor | None = None
        self._pages: httpx.AsyncClient | None = None
        self._search: httpx.AsyncClient | None = None
        self._proxy_pages: httpx.AsyncClient | None = None
        self._free: httpx.AsyncClient | None = None
        self._opened = False

    def _open_cache(self) -> None:
        self._tokenizer = tiktoken.get_encoding(self._tokenizer_encoding)
        self._cache = Cache(self._cache_dir, size_limit=self._cache_size)

        # Memoize completed strings only. DiskCache's synchronous decorator
        # cannot await an HTTP request or persist a coroutine.
        @self._cache.memoize(name="inplace-dri.web.v1", ignore={1})
        def store(key: tuple, value):
            return value

        self._store = store
        if not self._search_api_base and ("serper-snippets-index-v1",) not in self._cache:
            for key in self._cache.iterkeys():
                if (
                    isinstance(key, tuple) and len(key) == 3 and key[0] == "inplace-dri.web.v1"
                    and isinstance(key[1], tuple) and key[1] and key[1][0] == "search"
                ):
                    self._index_snippets(self._cache.get(key) or "")
            self._cache.set(("serper-snippets-index-v1",), True)

    def _index_snippets(self, content: str) -> None:
        for title, snippet, link in _SERPER_ITEM.findall(content):
            if not title.strip() or not snippet.strip():
                continue
            try:
                url = _public_url(link)
            except WebToolError:
                continue
            self._cache.set((*self._snippet_prefix, str(url)), (title.strip(), snippet.strip()))

    def _snippet_for(self, target: httpx.URL) -> tuple[str, str] | None:
        return self._cache.get((*self._snippet_prefix, str(target)))

    async def __aenter__(self) -> "WebEnvironment":
        if self._cache_worker is not None:
            raise RuntimeError("WebEnvironment is already open")
        self._cache_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="web-cache")
        try:
            await self._cache_call(self._open_cache)
            self._pages = httpx.AsyncClient(
                transport=_PublicHTTPTransport(),
                http2=True,
                timeout=self._webpage_timeout,
                follow_redirects=True,
                max_redirects=8,
                trust_env=False,
                event_hooks={"request": [_check_page_request]},
                headers={"Accept-Encoding": "identity"},
            )
            if self._race_webpage_proxy:
                proxy = next((os.getenv(name) for name in (
                    "https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY",
                ) if os.getenv(name)), None)
                if proxy is None:
                    raise ValueError("Webpage proxy racing requires an HTTP(S) proxy in the environment")
                self._proxy_pages = httpx.AsyncClient(
                    proxy=proxy, trust_env=False, timeout=self._webpage_timeout,
                    # Pool keys use checked IPs. Avoid sharing a TLS connection across hostnames.
                    limits=httpx.Limits(max_connections=64, max_keepalive_connections=0),
                    headers={"Accept-Encoding": "identity"},
                )
            self._search = httpx.AsyncClient(
                http2=True, timeout=15.0, follow_redirects=False, trust_env=False,
            )
            if self._free_search_v2:
                self._free = httpx.AsyncClient(
                    proxy=_FREE_PROXY, trust_env=False, http2=True, follow_redirects=True,
                    timeout=20.0, limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
                )
        except BaseException:
            await self._close()
            raise
        self._opened = True
        return self

    async def __aexit__(self, *_exc) -> None:
        self._opened = False
        try:
            if self._pending:
                # Finish in-flight fetches before closing their clients.
                await asyncio.gather(*self._pending.values(), return_exceptions=True)
        finally:
            await self._close()

    async def _close(self) -> None:
        try:
            await asyncio.gather(
                *(client.aclose() for client in (self._pages, self._search, self._proxy_pages, self._free) if client is not None)
            )
        finally:
            # DiskCache connections are thread-local. Close on the owner thread,
            # also after a partial or cancelled initialization.
            try:
                await self._cache_call(self._close_cache)
            finally:
                if self._cache_worker is not None:
                    self._cache_worker.shutdown(wait=False)
                    self._cache_worker = None
                self._pages = self._search = self._proxy_pages = self._free = None

    def _close_cache(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    async def _cache_call(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._cache_worker, fn, *args)

    def _cached_value(self, key: tuple):
        return self._cache.get(self._store.__cache_key__(key, ""))

    async def _cached(
        self, key: tuple, fetch: Callable[[], Awaitable[_Cached]], *, legacy_key: tuple | None = None,
    ) -> tuple[_Cached, bool]:
        if not self._opened:
            raise RuntimeError("Use WebEnvironment as an async context manager")
        task = self._pending.get(key)
        if task is None:
            async def load() -> tuple[_Cached, bool]:
                try:
                    value = await self._cache_call(self._cached_value, key)
                    if value is not None:
                        return value, True
                    if legacy_key is not None:
                        value = await self._cache_call(self._cached_value, legacy_key)
                        if value is not None:
                            return await self._cache_call(self._store, key, value), True
                    try:
                        value = await fetch()
                    except WebToolError as error:
                        error.cache_hit = False
                        raise
                    return await self._cache_call(self._store, key, value), False
                finally:
                    self._pending.pop(key, None)

            task = asyncio.create_task(load())
            # A cancelled waiter does not cancel other users of this fetch.
            task.add_done_callback(_consume_result)
            self._pending[key] = task
        return await asyncio.shield(task)

    async def search_web(self, query: str) -> str:
        content, _, _ = await self.search_web_with_meta(query)
        return content

    async def search_web_with_cache(self, query: str) -> tuple[str, bool]:
        content, hit, _ = await self.search_web_with_meta(query)
        return content, hit

    async def search_web_with_meta(self, query: str) -> tuple[str, bool, str]:
        query = query.strip()
        if not query:
            raise WebToolError("Search requires a nonempty query")
        normalized = query.lower()
        if self._free_search_v2:
            # v2 cache namespace: old Serper/local-only results cannot pollute
            # the new multi-source aggregated search.
            key = ("v2_search:", self._serper_top_k, normalized)
            legacy_key = None
        elif self._search_api_base:
            key = ("search-api-v2", self._search_api_base, self._serper_top_k, normalized)
            legacy_key = None
        else:
            key = ("search", self._serper_top_k, normalized)
            legacy_key = ("search", self._serper_top_k, query) if query != normalized else None
        content, hit = await self._cached(
            key, lambda: self._fetch_search(query), legacy_key=legacy_key,
        )
        backend = await self._cache_call(self._get_search_backend, key)
        if backend is None:
            backend = self._backend_by_query.get(normalized)
        if backend is None:
            backend = "multi_free" if self._free_search_v2 else (
                "searxng" if self._search_api_base else "serper"
            )
        if not hit:
            await self._cache_call(self._store_search_backend, key, backend)
        return content, hit, _search_backend(
            backend, "multi_free" if self._free_search_v2 else ("searxng" if self._search_api_base else "serper")
        )

    @staticmethod
    def _search_backend_key(key: tuple) -> tuple:
        return ("search-backend-v1", *key)

    def _get_search_backend(self, key: tuple) -> str | None:
        if self._cache is None:
            return None
        return self._cache.get(self._search_backend_key(key))

    def _store_search_backend(self, key: tuple, backend: str) -> None:
        if self._cache is not None:
            self._cache.set(self._search_backend_key(key), backend)

    @staticmethod
    def _format_search_result(
        title: str, snippet: str, url: str, date: object = None,
        sitelinks: object = None,
    ) -> str:
        lines = [f"- **{title}** — {snippet}", f"  {url}"]
        if date:
            lines.append(f"  Date: {str(date).strip()}")
        if sitelinks:
            links = []
            for link in sitelinks if isinstance(sitelinks, list) else [sitelinks]:
                if isinstance(link, dict):
                    label = str(link.get("title") or link.get("name") or "").strip()
                    href = str(link.get("link") or link.get("url") or "").strip()
                    if href:
                        links.append(f"{label} ({href})" if label else href)
                elif isinstance(link, str) and link.strip():
                    links.append(link.strip())
            if links:
                lines.append("  Sitelinks: " + "; ".join(links))
        return "\n".join(lines)

    async def _wiki_search(self, query: str) -> list[tuple[str, str, str]]:
        """Wikipedia MediaWiki search via the local proxy (free, no blocking)."""
        if self._free is None:
            return []
        try:
            response = await asyncio.wait_for(
                self._free.get(
                    _WIKI_API,
                    params={
                        "action": "query", "list": "search", "srsearch": query,
                        "utf8": 1, "format": "json", "srlimit": 4,
                    },
                    headers={"User-Agent": _WIKI_UA},
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            items = response.json().get("query", {}).get("search", [])
        except Exception:
            return []
        results = []
        for item in items[:4]:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            snippet = re.sub(r"<[^>]+>", "", str(item.get("snippet") or "")).strip()
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            results.append((title, snippet, url))
        return results

    async def _bing_rss_search(self, query: str) -> list[tuple[str, str, str]]:
        """Bing web RSS via the local proxy as a last-resort free web source."""
        if self._free is None:
            return []
        try:
            response = await asyncio.wait_for(
                self._free.get(
                    "https://www.bing.com/search",
                    params={"q": query, "format": "rss", "count": 8},
                    headers=_BROWSER_HEADERS,
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            root = xml.etree.ElementTree.fromstring(response.content)
        except Exception:
            return []
        results = []
        for item in root.findall(".//item")[:8]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            snippet = (item.findtext("description") or "").strip()
            if _is_http_url(link):
                results.append((title, snippet, link))
        return results

    async def _local_api_search(self, query: str) -> list[tuple[str, str, str]]:
        """Existing local SearXNG/Bing- RSS aggregator at SEARCH_API_BASE."""
        base_url = self._search_api_base
        if not base_url or self._search is None:
            return []
        try:
            response = await asyncio.wait_for(
                self._search.get(
                    f"{base_url}/search",
                    params={"q": query, "max_results": self._serper_top_k},
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception:
            return []
        results = []
        for item in (payload.get("results") or [])[: self._serper_top_k] if isinstance(payload, dict) else []:
            if isinstance(item, dict) and _is_http_url(item.get("url")):
                results.append((
                    " ".join(str(item.get("title") or "").split()),
                    " ".join(str(item.get("content") or item.get("snippet") or "").split()),
                    str(item["url"]),
                ))
        return results

    async def _fetch_search_v2(self, query: str) -> str:
        groups = await asyncio.gather(
            self._wiki_search(query),
            self._local_api_search(query),
            self._bing_rss_search(query),
            return_exceptions=True,
        )
        merged: list[tuple[str, str, str]] = []
        seen: set[str] = set()
        for group in groups:
            if not isinstance(group, list):
                continue
            for title, snippet, url in group:
                normalized = url.split("?")[0].rstrip("/").casefold()
                if normalized in seen:
                    continue
                seen.add(normalized)
                merged.append((title, snippet, url))
                if len(merged) >= self._serper_top_k:
                    break
            if len(merged) >= self._serper_top_k:
                break
        if not merged:
            raise WebToolError("All free search sources returned no usable results")
        content = "\n".join(
            self._format_search_result(title, snippet, url) for title, snippet, url in merged
        )
        await self._cache_call(self._index_snippets, content)
        return content

    async def _fetch_search(self, query: str) -> str:
        if self._free_search_v2:
            return await self._fetch_search_v2(query)
        return await self._fetch_search_legacy(query)

    async def _fetch_search_legacy(self, query: str) -> str:
        base_url = self._search_api_base
        if base_url:
            try:
                response = await asyncio.wait_for(
                    self._search.get(
                        f"{base_url}/search",
                        params={"q": query, "max_results": self._serper_top_k},
                    ),
                    timeout=15.0,
                )
                response.raise_for_status()
                payload = response.json()
            except httpx.HTTPStatusError as exc:
                raise WebToolError(f"Search API returned HTTP {exc.response.status_code}") from exc
            except (asyncio.TimeoutError, httpx.HTTPError, ValueError) as exc:
                raise WebToolError(f"Search API failed ({type(exc).__name__})") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                raise WebToolError("Search API returned an invalid result")
            backend = _search_backend(payload.get("backend"), "searxng")
            self._backend_by_query[query.strip().lower()] = backend
            results = []
            for item in payload["results"][: self._serper_top_k]:
                if isinstance(item, dict) and _is_http_url(item.get("url")):
                    title = " ".join(str(item.get("title") or "").split())
                    snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())
                    results.append(self._format_search_result(
                        title, snippet, item["url"],
                        item.get("date") or item.get("publishedDate"),
                        item.get("sitelinks"),
                    ))
            if not results:
                raise WebToolError("Search returned no usable result links")
            content = "\n".join(results)
            await self._cache_call(self._index_snippets, content)
            return content
        api_key = os.getenv("SERPER_API_KEY")
        if not api_key:
            raise WebToolError("Set SERPER_API_KEY to use search_web")
        try:
            response = await asyncio.wait_for(
                self._search.post(
                    _SERPER_URL,
                    headers={"X-API-KEY": api_key},
                    json={"q": query, "num": self._serper_top_k},
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise WebToolError(f"Serper returned HTTP {exc.response.status_code}") from exc
        except (asyncio.TimeoutError, httpx.HTTPError, ValueError) as exc:
            raise WebToolError(f"Serper search failed ({type(exc).__name__})") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("organic", []), list):
            raise WebToolError("Serper returned an invalid result")
        self._backend_by_query[query.strip().lower()] = "serper"
        results = []
        for item in payload.get("organic", [])[: self._serper_top_k]:
            if isinstance(item, dict) and _is_http_url(item.get("link")):
                title = " ".join(str(item.get("title") or "").split())
                snippet = " ".join(str(item.get("snippet") or "").split())
                results.append(self._format_search_result(
                    title, snippet, item["link"], item.get("date"), item.get("sitelinks"),
                ))
        if not results:
            raise WebToolError("Search returned no usable result links")
        content = "\n".join(results)
        await self._cache_call(self._index_snippets, content)
        return content

    async def read_webpage(self, url: str) -> str:
        content, _ = await self.read_webpage_with_route(url)
        return content

    async def read_webpage_with_route(self, url: str) -> tuple[str, str]:
        content, route, _ = await self.read_webpage_with_cache(url)
        return content, route

    async def read_webpage_with_cache(self, url: str) -> tuple[str, str, bool]:
        target = _public_url(url)
        key = (
            ("v2b_read:", self._tokenizer_encoding, self._max_webpage_tokens, str(target))
            if self._free_search_v2 else
            ("page-v2", self._tokenizer_encoding, self._max_webpage_tokens,
             self._webpage_timeout, self._race_webpage_proxy, str(target))
        )
        try:
            (content, route), hit = await self._cached(key, lambda: self._fetch_page(target))
        except WebToolError:
            match = await self._cache_call(self._snippet_for, target)
            if match is None:
                raise
            title, snippet = match
            return (
                "Webpage full-text unavailable (timeout/blocked). "
                f"Fallback to cached search snippet: {title} - {snippet}",
                "snippet",
                False,
            )
        return content, route, hit

    @staticmethod
    async def _read_response(response: httpx.Response) -> bytes:
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
            raise WebToolError("Webpage returned an unsupported content encoding")
        body = bytearray()
        async for chunk in response.aiter_raw(chunk_size=65536):
            if len(body) + len(chunk) > _MAX_PAGE_BYTES:
                raise WebToolError("Webpage exceeds the download size limit")
            body.extend(chunk)
        return bytes(body)

    async def _download_page(self, target: httpx.URL) -> tuple[bytes, str]:
        async with self._pages.stream("GET", target) as response:
            return await self._read_response(response), str(response.url)

    async def _download_proxy_page(self, target: httpx.URL) -> tuple[bytes, str]:
        for _ in range(9):
            port = 443 if target.scheme == "https" else 80
            addresses = await _public_endpoints(target.host, port)
            # Use a checked address as the proxy destination, while TLS and
            # the HTTP Host header continue to identify the original origin.
            address = next((ip for ip in addresses if ":" not in ip), addresses[0])
            hostname = target.raw_host.decode("ascii")

            async def origin_tls(event: str, params: dict) -> None:
                if event == "proxy.start_tls.started":
                    params["server_hostname"] = hostname

            async with self._proxy_pages.stream(
                "GET", target.copy_with(host=address), headers={"Host": target.netloc.decode("ascii")},
                extensions={"trace": origin_tls},
            ) as response:
                if not response.has_redirect_location:
                    return await self._read_response(response), str(target)
                target = _public_url(target.join(response.headers["location"]))
        raise WebToolError("Webpage exceeded the redirect limit")

    async def _fetch_route(
        self, target: httpx.URL, download: Callable[[httpx.URL], Awaitable[tuple[bytes, str]]],
    ) -> str:
        try:
            html, final_url = await asyncio.wait_for(download(target), timeout=self._webpage_timeout)
            return await asyncio.to_thread(self._extract_markdown, html, final_url)
        except httpx.HTTPStatusError as exc:
            raise WebToolError(f"Webpage returned HTTP {exc.response.status_code}") from exc
        except (asyncio.TimeoutError, httpx.HTTPError, httpcore.ConnectError, ValueError) as exc:
            raise WebToolError(f"Webpage read failed ({type(exc).__name__})") from exc

    async def _wiki_extract(self, target: httpx.URL) -> str | None:
        match = _WIKI_PAGE.match(str(target))
        if not match or self._free is None:
            return None
        title = urllib.parse.unquote(match.group(1))
        try:
            response = await asyncio.wait_for(
                self._free.get(
                    _WIKI_API,
                    params={
                        "action": "query", "prop": "extracts", "explaintext": 1,
                        "redirects": 1, "titles": title, "format": "json",
                    },
                    headers={"User-Agent": _WIKI_UA},
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            pages = response.json().get("query", {}).get("pages", {})
            text = next(
                (page.get("extract") or "" for page in pages.values()),
                "",
            ).strip()
            return text or None
        except Exception:
            return None

    async def _jina_reader(self, target: httpx.URL) -> str | None:
        if self._free is None:
            return None
        try:
            response = await asyncio.wait_for(
                self._free.get(
                    f"https://r.jina.ai/{target}",
                    headers={"User-Agent": _WIKI_UA, "Accept": "text/plain"},
                ),
                timeout=15.0,
            )
            response.raise_for_status()
            text = response.text.strip()
            return text if len(text) >= 100 else None
        except Exception:
            return None

    async def _fetch_page_v2(self, target: httpx.URL) -> tuple[str, str]:
        # Channel A: Wikipedia official extracts API -- never scrape wiki HTML.
        wiki = await self._wiki_extract(target)
        if wiki:
            tokens = self._tokenizer.encode_ordinary(wiki)
            if len(tokens) > self._max_webpage_tokens:
                wiki = self._tokenizer.decode(tokens[: self._max_webpage_tokens])
            return wiki, "wikipedia_api"

        # Channel B: browser-fingerprinted HTTPS fetch through the proxy.
        html = b""
        final_url = str(target)
        if self._free is not None:
            try:
                async with self._free.stream("GET", target, headers=_BROWSER_HEADERS) as response:
                    html, final_url = await self._read_response(response), str(response.url)
            except Exception:
                html = b""
        if html:
            try:
                return await asyncio.to_thread(self._extract_markdown, html, final_url), "browser_proxy"
            except WebToolError:
                pass

        # Channel C: free Jina Reader, then cached snippet fallback (in caller).
        jina = await self._jina_reader(target)
        if jina:
            tokens = self._tokenizer.encode_ordinary(jina)
            if len(tokens) > self._max_webpage_tokens:
                jina = self._tokenizer.decode(tokens[: self._max_webpage_tokens])
            return jina, "jina_reader"
        raise WebToolError("All free webpage channels failed")

    async def _fetch_page(self, target: httpx.URL) -> tuple[str, str]:
        if self._free_search_v2:
            return await self._fetch_page_v2(target)
        return await self._fetch_page_legacy(target)

    async def _fetch_page_legacy(self, target: httpx.URL) -> tuple[str, str]:
        if self._proxy_pages is None:
            return await self._fetch_route(target, self._download_page), "direct"
        routes = {"direct": self._download_page, "proxy": self._download_proxy_page}

        async def attempt(route: str) -> tuple[str, str]:
            try:
                return route, await self._fetch_route(target, routes[route])
            except WebToolError as error:
                failures[route] = str(error)
                return route, ""

        failures = {}
        tasks = [asyncio.create_task(attempt(route)) for route in routes]
        try:
            for task in asyncio.as_completed(tasks):
                route, text = await task
                if text:
                    return text, route
            raise WebToolError("; ".join(f"{route}: {failures[route]}" for route in routes))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _extract_markdown(self, html: bytes, final_url: str) -> str:
        text = trafilatura.extract(html, url=final_url, output_format="markdown", include_links=True)
        if not text:
            raise WebToolError("Webpage contained no extractable text")
        tokens = self._tokenizer.encode_ordinary(text)
        if len(tokens) > self._max_webpage_tokens:
            text = self._tokenizer.decode(tokens[: self._max_webpage_tokens])
        return text


def _consume_result(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()
