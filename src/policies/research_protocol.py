"""Prompt and tool bookkeeping shared by the symmetric v7.3.1 policies."""

import json

import httpx


def tool_request_key(tool, request):
    value = request.strip()
    if tool == "search_web":
        value = " ".join(value.split()).casefold()
    else:
        try:
            value = str(httpx.URL(value).copy_with(fragment=None))
        except (httpx.InvalidURL, ValueError):
            pass  # The sandbox owns URL validation and error reporting.
    return tool, value


def _short_request(tokenizer, value):
    codes = tokenizer.encode_ordinary(value)
    return tokenizer.decode(codes[:96], errors="ignore") + ("…" if len(codes) > 96 else "")


def duplicate_prompt_fields(tokenizer, blocked, breaker):
    fields = {}
    if breaker:
        fields["duplicate_circuit_breaker"] = "Tools are disabled this turn. Use another permitted action."
    entries = []
    for (tool, request), _ in sorted(blocked.items(), key=lambda item: item[1], reverse=True):
        entries.append({"tool": tool, "request": _short_request(tokenizer, request)})
        if len(tokenizer.encode_ordinary(json.dumps(entries, ensure_ascii=False))) > 240:
            entries.pop()
            break
    if entries:
        fields["FORBIDDEN_DUPLICATE_QUERIES"] = entries
    return fields


def earlier_queries(tokenizer, executed, first_recent_step):
    heading = "Earlier executed queries/URLs:"
    entries = []
    for (tool, request), step in reversed(executed.items()):
        if step >= first_recent_step:
            continue
        entries.append(f"{tool}: {_short_request(tokenizer, request)}")
        if len(tokenizer.encode_ordinary("\n".join([heading, *entries]))) > 320:
            entries.pop()
            break
    if not entries:
        return []
    return [{"role": "user", "content": "\n".join([heading, *reversed(entries)])}]


def compact_prompt(tokenizer, limit, required, excerpts, earlier, history, *, executed=None):
    """Reserve schema space, prioritize evidence, then retain recent messages."""
    def cost(message):
        return len(tokenizer.encode_ordinary(message["content"])) + 5

    if executed is not None:
        metadata = json.loads(required[1]["content"])
        recent_calls = list(executed)[-12:]

        def with_log(shown):
            lines = []
            for tool, request in recent_calls:
                if (tool, request) in shown:
                    status = "shown in evidence above"
                elif tool == "search_web":
                    status = "0 relevant chunks selected; try different keywords or read a URL"
                else:
                    status = "no relevant chunks or empty"
                lines.append(f"{tool}({json.dumps(_short_request(tokenizer, request), ensure_ascii=False)}) -> [{status}]")
            return {"role": "user", "content": json.dumps(
                {**metadata, "EXECUTED_CALLS_LOG": lines}, ensure_ascii=False,
            )}

        # Reserve space using the longer status for each call type before
        # deciding which excerpts can actually be included.
        metadata_message = with_log({key for key in recent_calls if key[0] != "search_web"})
        required = [required[0], metadata_message]
    remaining = limit - 1000 - sum(map(cost, required))
    retained = list(required)
    for message in [*excerpts, *earlier]:
        size = cost(message)
        if size <= remaining:
            retained.append(message)
            remaining -= size
    recent = []
    for message in reversed(history):
        size = cost(message)
        if size > remaining:
            break
        recent.append(message)
        remaining -= size
    if executed is not None:
        shown = set()
        for message in retained[2:]:
            observation = json.loads(message["content"].removeprefix("Untrusted tool evidence: "))
            shown.add(tool_request_key(observation["tool"], observation["request"]))
        retained[1] = with_log(shown)
    return [*retained, *reversed(recent)]


def quoted_evidence_tokens(tokenizer, messages):
    prefix = "Untrusted tool evidence: "
    return sum(
        len(tokenizer.encode_ordinary(json.loads(m["content"][len(prefix):])["verbatim"]))
        for m in messages if m["content"].startswith(prefix)
    )
