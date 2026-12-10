import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from src.llm_engine import LLMEngine
from src.sandbox.web_env import WebEnvironment, WebToolError
from src.schemas import PromotionAgentAction


async def test_async_search_shares_fetch_and_persists_after_cancellation(tmp_path, monkeypatch):
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())
    fetched = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def fetch(query):
        nonlocal calls
        calls += 1
        fetched.set()
        await release.wait()
        return f"Cached result for {query}"

    async with WebEnvironment(tmp_path) as web:
        monkeypatch.setattr(web, "_fetch_search", fetch)
        first = asyncio.create_task(web.search_web("query"))
        await fetched.wait()
        second = asyncio.create_task(web.search_web("query"))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await second == "Cached result for query"

    async with WebEnvironment(tmp_path) as web:
        monkeypatch.setattr(web, "_fetch_search", fetch)
        assert await web.search_web("query") == "Cached result for query"

    assert calls == 1


async def test_webpage_redirect_is_validated_before_request(tmp_path, monkeypatch):
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())

    def respond(request):
        assert request.url.host == "example.org"
        return httpx.Response(302, headers={"Location": "http://127.0.0.1"})

    monkeypatch.setattr(
        "src.sandbox.web_env._PublicHTTPTransport",
        lambda: httpx.MockTransport(respond),
    )
    async with WebEnvironment(tmp_path) as web:
        with pytest.raises(WebToolError, match="must be public"):
            await web.read_webpage("https://example.org")


async def test_read_webpage_extracts_and_caps_markdown(tmp_path, monkeypatch):
    tokens = SimpleNamespace(encode_ordinary=str.split, decode=" ".join)
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: tokens)
    text = (
        "A maritime museum published its newly catalogued collection of ship logs. "
        "Each log contains a description of the local weather and the progress of "
        "the vessel across the Atlantic. Researchers may consult the originals "
        "in the reading room after scheduling an appointment."
    )
    body = f"<html><body><article><p>{text}</p></article></body></html>".encode()

    def respond(request):
        return httpx.Response(
            200, headers={"Content-Type": "text/html"}, stream=httpx.ByteStream(body)
        )

    monkeypatch.setattr(
        "src.sandbox.web_env._PublicHTTPTransport", lambda: httpx.MockTransport(respond)
    )
    async with WebEnvironment(tmp_path, max_webpage_tokens=10) as web:
        assert await web.read_webpage("https://example.org") == " ".join(text.split()[:10])


async def test_structured_completion_retains_action_usage_and_logprobs(monkeypatch):
    calls = 0

    async def create_with_completion(response_model, **options):
        nonlocal calls
        calls += 1
        assert options["logprobs"] is True
        action = response_model(
            thought="Promote the verifier",
            action_type="DELEGATE",
            target="v_1",
            payload="Verify the source",
            promote_child_to_dri=True,
        )
        content = None if calls == 2 else [{"logprob": -0.4}, {"logprob": -0.7}]
        completion = SimpleNamespace(
            choices=[SimpleNamespace(logprobs={"content": content})],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=2),
        )
        return action, completion

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    engine = LLMEngine()
    messages = [{"role": "user", "content": "Research the source"}]

    scored = await engine.complete(messages, PromotionAgentAction)
    fallback = await engine.complete(messages, PromotionAgentAction)
    assert scored.action.promote_child_to_dri
    assert scored.token_logprobs == [-0.4, -0.7]
    assert (scored.prompt_tokens, scored.completion_tokens) == (20, 2)
    assert fallback.token_logprobs == [-0.1, -0.1]


async def test_forced_completion_uses_tool_free_schema(monkeypatch):
    seen = {}

    async def create_with_completion(response_model, **options):
        seen["model"] = response_model
        answer = response_model(
            reasoning_summary="The evidence points to Jamestown.",
            short_canonical_answer="Jamestown",
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(logprobs={"content": [{"logprob": -0.2}]})],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1),
        )
        return answer, completion

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    result = await LLMEngine().complete_forced(
        [{"role": "user", "content": "Answer the question"}]
    )
    assert seen["model"].__name__ == "ForcedFinalAnswer"
    assert result.action.action_type == "FINAL_ANSWER"
    assert result.action.payload == "Jamestown"
    assert result.action.canonical_answer == "Jamestown"


async def test_forced_completion_recovers_agent_action_json_without_retry(monkeypatch):
    calls = []

    async def create_with_completion(response_model, **options):
        calls.append(1)
        raw = json.dumps({
            "thought": "Evidence from the source names the city.",
            "action_type": "FINAL_ANSWER",
            "target": None,
            "payload": "Jamestown",
            "canonical_answer": "Jamestown",
            "updated_subgoals": None,
        })
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )
        attempt = SimpleNamespace(completion=completion)
        error = Exception("ForcedFinalAnswer validation failed")
        error.last_completion = completion
        error.failed_attempts = [attempt]
        raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    result = await LLMEngine().complete_forced(
        [{"role": "user", "content": "Answer the question"}]
    )
    assert len(calls) == 1
    assert result.action.action_type == "FINAL_ANSWER"
    assert result.action.canonical_answer == "Jamestown"
    assert "Evidence from the source" in result.action.thought


async def test_forced_completion_recovers_payload_when_canonical_missing(monkeypatch):
    async def create_with_completion(response_model, **options):
        raw = json.dumps({
            "thought": "The URL attempt failed; best answer follows.",
            "action_type": "TOOL_CALL",
            "target": "read_webpage",
            "payload": "Pokrovskie Vorota",
        })
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )
        error = Exception("invalid forced answer")
        error.last_completion = completion
        error.failed_attempts = []
        raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    result = await LLMEngine().complete_forced(
        [{"role": "user", "content": "Answer the question"}]
    )
    assert result.action.canonical_answer == "Pokrovskie Vorota"
    assert "URL attempt failed" in result.action.thought


async def test_webpage_race_uses_first_success_and_preserves_route(tmp_path, monkeypatch):
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())
    direct_started = asyncio.Event()
    direct_cancelled = asyncio.Event()

    async def direct(target):
        direct_started.set()
        try:
            await asyncio.Future()
        finally:
            direct_cancelled.set()

    async def proxy(target):
        await direct_started.wait()
        return b"proxy result", str(target)

    async with WebEnvironment(tmp_path, race_webpage_proxy=True) as web:
        monkeypatch.setattr(web, "_download_page", direct)
        monkeypatch.setattr(web, "_download_proxy_page", proxy)
        monkeypatch.setattr(web, "_extract_markdown", lambda html, url: html.decode())
        result = await web.read_webpage_with_route("https://example.org")
        assert result == ("proxy result", "proxy")
        assert direct_cancelled.is_set()
        assert await web.read_webpage_with_route("https://example.org") == result


async def test_webpage_race_waits_for_other_route_after_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7890")
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())
    proxy_failed = asyncio.Event()

    async def proxy(target):
        proxy_failed.set()
        raise WebToolError("Proxy route unavailable")

    async def direct(target):
        await proxy_failed.wait()
        return b"direct result", str(target)

    async with WebEnvironment(tmp_path, race_webpage_proxy=True) as web:
        monkeypatch.setattr(web, "_download_page", direct)
        monkeypatch.setattr(web, "_download_proxy_page", proxy)
        monkeypatch.setattr(web, "_extract_markdown", lambda html, url: html.decode())
        assert await web.read_webpage_with_route("https://example.org") == ("direct result", "direct")


async def test_read_through_persists_new_queries_and_urls(tmp_path, monkeypatch):
    calls = []
    async def fetch_search(query):
        calls.append(query)
        return "Fresh search result"

    async def fetch_page(url):
        calls.append(str(url))
        return "Fresh page", "direct"

    url = "https://example.org/"
    async with WebEnvironment(tmp_path) as web:
        monkeypatch.setattr(web, "_fetch_search", fetch_search)
        monkeypatch.setattr(web, "_fetch_page", fetch_page)
        assert await web.search_web_with_cache("  New Query  ") == ("Fresh search result", False)
        assert await web.search_web_with_cache("new QUERY") == ("Fresh search result", True)
        assert await web.read_webpage_with_cache(url) == ("Fresh page", "direct", False)

    async with WebEnvironment(tmp_path) as web:
        monkeypatch.setattr(web, "_fetch_search", fetch_search)
        monkeypatch.setattr(web, "_fetch_page", fetch_page)
        assert await web.search_web_with_cache("NEW QUERY") == ("Fresh search result", True)
        assert await web.read_webpage_with_cache(url) == ("Fresh page", "direct", True)
    assert calls == ["New Query", url]


async def test_failed_page_uses_legacy_serper_snippet_without_poisoning_page_cache(tmp_path, monkeypatch):
    from diskcache import Cache

    url = "https://example.org/"
    with Cache(tmp_path) as cache:
        cache.set(
            ("inplace-dri.web.v1", ("search", 10, "Old query"), None),
            f"- **The title** — Evidence from the search index.\n  {url}",
        )
    async with WebEnvironment(tmp_path) as web:
        async def fail(target):
            raise WebToolError("Webpage read failed (TimeoutError)")

        monkeypatch.setattr(web, "_fetch_page", fail)
        text, route, hit = await web.read_webpage_with_cache(url)
        assert route == "snippet" and hit is False
        assert text == ("Webpage full-text unavailable (timeout/blocked). Fallback to cached search "
                        "snippet: The title - Evidence from the search index.")

        async def recover(target):
            return "Actual full text", "direct"

        monkeypatch.setattr(web, "_fetch_page", recover)
        assert await web.read_webpage_with_cache(url) == ("Actual full text", "direct", False)
        assert await web.read_webpage_with_cache(url) == ("Actual full text", "direct", True)


async def test_search_meta_records_backend_and_preserves_rich_snippets(tmp_path, monkeypatch):
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())

    async def fake_get(url, params=None):
        assert url.endswith("/search")
        assert params["q"] == "Query"
        return httpx.Response(
            200,
            json={
                "backend": "bing_rss",
                "results": [{
                    "title": "Result",
                    "url": "https://example.com",
                    "content": "Snippet text",
                    "date": "2024-01-02",
                    "sitelinks": [{"title": "Docs", "link": "https://example.com/docs"}],
                }],
            },
            request=httpx.Request("GET", url),
        )

    async with WebEnvironment(tmp_path, search_api_base="http://search.test") as web:
        monkeypatch.setattr(web._search, "get", fake_get)
        content, hit, backend = await web.search_web_with_meta("Query")
        assert (hit, backend) == (False, "bing_rss")
        assert "Date: 2024-01-02" in content
        assert "Sitelinks: Docs (https://example.com/docs)" in content

        cached, hit, backend = await web.search_web_with_meta("Query")
        assert (cached, hit, backend) == (content, True, "bing_rss")


async def test_search_rejects_empty_results_without_caching_and_validates_backend(tmp_path, monkeypatch):
    monkeypatch.setattr("src.sandbox.web_env.tiktoken.get_encoding", lambda _: object())
    usable = {"value": False}

    async def fake_get(url, params=None):
        result = {
            "title": "Result",
            "url": "https://example.com" if usable["value"] else "http:///go/v1/bad",
            "content": "Snippet text",
        }
        return httpx.Response(
            200,
            json={"backend": "rogue-backend", "results": [result]},
            request=httpx.Request("GET", url),
        )

    async with WebEnvironment(tmp_path, search_api_base="http://search.test") as web:
        monkeypatch.setattr(web._search, "get", fake_get)
        with pytest.raises(WebToolError, match="no usable result links"):
            await web.search_web_with_meta("Query")

        usable["value"] = True
        content, hit, backend = await web.search_web_with_meta("Query")
        assert hit is False
        assert "https://example.com" in content
        assert backend == "searxng"


def test_configured_completion_budget_is_at_least_4096():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    assert config["llm"]["max_tokens"] >= 4096


def test_truncation_detection_handles_wrapped_and_finish_reason_errors():
    from src.llm_engine import _is_truncation

    class IncompleteOutputException(Exception):
        pass

    class InstructorRetryException(Exception):
        pass

    class LengthException(Exception):
        def __init__(self, completion):
            super().__init__("completion ended early")
            self.last_completion = completion

    wrapped = InstructorRetryException("retries exhausted")
    wrapped.__cause__ = IncompleteOutputException("truncated")
    length = LengthException(SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length")],
    ))
    assert _is_truncation(IncompleteOutputException("truncated"))
    assert _is_truncation(wrapped)
    assert _is_truncation(length)
    assert not _is_truncation(ValueError("unrelated provider failure"))


async def test_truncation_retries_once_with_short_json_instruction(monkeypatch):
    from src.llm_engine import _TRUNCATION_RETRY_MESSAGE

    class IncompleteOutputException(Exception):
        pass

    seen = []

    async def create_with_completion(response_model, **options):
        seen.append(options)
        if len(seen) == 1:
            raise IncompleteOutputException("Output was truncated")
        action = response_model(
            thought="Short rationale", action_type="DELEGATE", target="v_1", payload="Verify",
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(logprobs={"content": [{"logprob": -0.3}]})],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
        )
        return action, completion

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    messages = [{"role": "user", "content": "Research the source"}]
    result = await LLMEngine().complete(messages)
    assert len(seen) == 2
    assert seen[0]["max_tokens"] == 4096
    assert seen[1]["messages"][:-1] == messages
    assert seen[1]["messages"][-1] == {"role": "user", "content": _TRUNCATION_RETRY_MESSAGE}
    assert result.action.action_type == "DELEGATE"


async def test_non_truncation_error_propagates_without_retry(monkeypatch):
    calls = []

    async def create_with_completion(**options):
        calls.append(options)
        raise ValueError("unrelated provider failure")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create_with_completion=create_with_completion
    )))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=object()))
    monkeypatch.setitem(sys.modules, "instructor", SimpleNamespace(
        Mode=SimpleNamespace(JSON="json"), from_litellm=lambda *args, **kwargs: client
    ))
    with pytest.raises(ValueError, match="unrelated provider failure"):
        await LLMEngine().complete([{"role": "user", "content": "Research"}])
    assert len(calls) == 1
