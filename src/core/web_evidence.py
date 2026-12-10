"""Select source spans for a promoted DRI's prompt."""

from collections import defaultdict
import re


def webpage_spans(text: str, words_per_span: int = 280) -> list[str]:
    """Combine short paragraphs and split long ones at word boundaries."""
    bounds: list[tuple[int, int, int]] = []
    paragraph_start = 0
    word_pattern = re.compile(r"\S+")
    for boundary in re.finditer(r"\n[ \t\r]*\n|\Z", text):
        words = list(word_pattern.finditer(text, paragraph_start, boundary.start()))
        paragraph_start = boundary.end()
        for offset in range(0, len(words), words_per_span):
            part = words[offset:offset + words_per_span]
            bounds.append((part[0].start(), part[-1].end(), len(part)))
    spans = []
    start, end, size = 0, 0, 0
    for left, right, count in bounds:
        if size and size + count > words_per_span:
            spans.append(text[start:end])
            size = 0
        if not size:
            start = left
        end, size = right, size + count
    if size:
        spans.append(text[start:end])
    return spans


def select_web_evidence_spans(pages, goal, metrics, tokenizer, *, budget=6000, top_k=3, min_similarity=None):
    """Rank within each page, then allocate the shared budget by relevance."""
    candidates = [
        (page, index, span)
        for page, text in pages.items()
        for index, span in enumerate(webpage_spans(text))
    ]
    if not candidates:
        return {}
    scores = metrics.rank_evidence_spans(goal, [span for _, _, span in candidates])
    ranked = sorted(zip(scores, candidates, strict=True), key=lambda item: -item[0])
    selected = defaultdict(dict)
    sizes = {}
    total = 0
    for score, (page, index, span) in ranked:
        if min_similarity is not None and score < min_similarity:
            break
        if len(selected[page]) >= top_k:
            continue
        spans = {**selected[page], index: span}
        size = len(tokenizer.encode_ordinary("\n\n".join(spans[i] for i in sorted(spans))))
        projected = total + size - sizes.get(page, 0)
        if projected > budget:
            continue
        selected[page] = spans
        sizes[page], total = size, projected
    return {page: [spans[i] for i in sorted(spans)]
            for page, spans in sorted(selected.items()) if spans}


def select_web_evidence(pages, goal, metrics, tokenizer, **options):
    return {page: "\n\n".join(spans) for page, spans in
            select_web_evidence_spans(pages, goal, metrics, tokenizer, **options).items()}
