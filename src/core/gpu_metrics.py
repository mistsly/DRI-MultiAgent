from time import perf_counter
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack
from functools import lru_cache
from threading import RLock

import numpy as np

from src.metrics.info_theory import (
    cosine_similarity,
    goal_conditioned_gravity,
    observation_summary,
    summary_semantic_loss,
)


ENTITY_LABELS = frozenset(
    {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "WORK_OF_ART", "DATE", "FAC"}
)
# Bound the size of a document sent to the transformer for long web histories.
NER_CHUNK_CHARS = 8192
NER_CACHE_SIZE = 256


class GPUMetrics:
    """Own resident embedding and NER models and reuse repeated features."""

    def __init__(
        self,
        device: str = "cuda:0",
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        spacy_model: str = "en_core_web_trf",
        tokenizer_encoding: str = "cl100k_base",
    ) -> None:
        import tiktoken

        self.tokenizer = tiktoken.get_encoding(tokenizer_encoding)
        use_cuda = device.startswith("cuda")
        if use_cuda:
            # The PyTorch CUDA wheel loads the runtime libraries before spaCy
            # probes CuPy. This also supports machines without a CUDA 12 toolkit.
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(f"CUDA is unavailable for the requested metrics device {device}")

        import spacy
        from sentence_transformers import SentenceTransformer

        self._gpu_id = None
        if use_cuda:
            _, _, index = device.partition(":")
            self._gpu_id = int(index or "0")
            spacy.require_gpu(gpu_id=self._gpu_id)
        else:
            spacy.require_cpu()

        self.embedder = SentenceTransformer(
            embedding_model,
            device=device,
            model_kwargs={"torch_dtype": "float16"} if use_cuda else None,
        )
        self.nlp = spacy.load(spacy_model, enable=["transformer", "ner"])
        self._lock = RLock()
        self._cache_features()

    def _cache_features(self) -> None:
        # Bound retained source text and parsed features independently of episode count.
        self._tokens = lru_cache(maxsize=128)(self._tokenize)
        self._embedding_pair = lru_cache(maxsize=128)(self._encode_pair)
        self._entity_cache: OrderedDict[str, frozenset[str]] = OrderedDict()

    def _tokenize(self, text: str) -> tuple[int, np.ndarray]:
        tokens = np.asarray(self.tokenizer.encode_ordinary(text), dtype=np.int32)
        return tokens.size, np.unique(tokens)

    def _encode_pair(self, left: str, right: str) -> np.ndarray:
        return self.embedder.encode([left, right], normalize_embeddings=True)

    def rank_evidence_spans(self, goal: str, spans: list[str]) -> list[float]:
        with self._lock:
            vectors = self.embedder.encode([goal, *spans], normalize_embeddings=True, batch_size=16)
        return (vectors[1:].astype(np.float32) @ vectors[0].astype(np.float32)).tolist()

    def report_similarity(self, left: str, right: str) -> float:
        with self._lock:
            vectors = self._embedding_pair(left, right).astype(np.float32)
        return cosine_similarity(vectors[0], vectors[1])

    def report_semantic_loss(self, report: str, spans: list[str]) -> float:
        with self._lock:
            vectors = self.embedder.encode([report, *spans], normalize_embeddings=True, batch_size=16)
        return summary_semantic_loss(vectors[0], vectors[1:])

    def _extract_entities(self, texts: list[str]) -> Iterator[frozenset[str]]:
        with ExitStack() as stack:
            if self._gpu_id is not None:
                from cupy.cuda import Device
                from thinc.api import use_ops

                # Thinc's current backend is context-local. Episode workers
                # may run in a different thread from model initialization.
                stack.enter_context(Device(self._gpu_id))
                stack.enter_context(use_ops("cupy"))
            for doc in self.nlp.pipe(texts, batch_size=2):
                yield frozenset(
                    entity.text for entity in doc.ents if entity.label_ in ENTITY_LABELS
                )

    def _context_chunks(self, text: str) -> Iterator[str]:
        start = 0
        while start < len(text):
            end = min(start + NER_CHUNK_CHARS, len(text))
            if end < len(text):
                boundary = text.rfind("\n", start + NER_CHUNK_CHARS // 2, end)
                if boundary < 0:
                    boundary = text.rfind(" ", start + NER_CHUNK_CHARS // 2, end)
                if boundary >= 0:
                    end = boundary + 1
            yield text[start:end]
            start = end

    def _context_entities(self, child: str, parent: str) -> tuple[set[str], set[str]]:
        child_chunks = list(self._context_chunks(child))
        parent_chunks = list(self._context_chunks(parent))
        features = {}
        misses = []
        for chunk in dict.fromkeys(child_chunks + parent_chunks):
            if chunk in self._entity_cache:
                self._entity_cache.move_to_end(chunk)
                features[chunk] = self._entity_cache[chunk]
            else:
                misses.append(chunk)

        if misses:
            for chunk, entities in zip(misses, self._extract_entities(misses), strict=True):
                features[chunk] = entities
                self._entity_cache[chunk] = entities
                if len(self._entity_cache) > NER_CACHE_SIZE:
                    self._entity_cache.popitem(last=False)

        return (
            set().union(*(features[chunk] for chunk in child_chunks)),
            set().union(*(features[chunk] for chunk in parent_chunks)),
        )

    def observation_entities(self, observation: str) -> tuple[set[str], float]:
        with self._lock:
            started = perf_counter()
            entities, _ = self._context_entities(observation, "")
        return {entity.casefold().strip() for entity in entities}, (
            (perf_counter() - started) * 1000 if self._gpu_id is not None else 0.0
        )

    def calc_zero_gain_relay(
        self, child_report: str, parent_cmd: str, parent_logprobs: list[float]
    ) -> float:
        conf = float(np.exp(np.mean(parent_logprobs))) if parent_logprobs else 0.5
        with self._lock:
            emb = self._embedding_pair(child_report, parent_cmd)
        sim = float(np.clip(np.dot(emb[0], emb[1]), 0.0, 1.0))
        return min(conf, 1.0) * sim

    def calc_context_gravity_shift(
        self, child_obs_list: list[str], parent_obs_list: list[str], *, query: str | None = None,
    ) -> float:
        child_text = "\n".join(child_obs_list)
        parent_text = "\n".join(parent_obs_list)
        _, child_tokens = self._tokens(child_text)
        parent_length, parent_tokens = self._tokens(parent_text)
        unique_child_length = np.setdiff1d(
            child_tokens, parent_tokens, assume_unique=True
        ).size
        if unique_child_length == 0:
            return 0.0
        with self._lock:
            child_entities, parent_entities = self._context_entities(child_text, parent_text)
            if query is not None:
                query_entities, _ = self._context_entities(query, "")
                known = parent_entities | query_entities
                entity_gain = len(child_entities - known) / max(len(known), 10)
            else:
                entity_gain = (len(child_entities - parent_entities) + 1) / (len(parent_entities) + 1)
        return float(np.log2(1 + unique_child_length / (parent_length + 100)) * entity_gain)

    def calc_goal_conditioned_gravity_shift(
        self,
        child_obs_list: list[str],
        parent_obs_list: list[str],
        residual_text: str,
        *,
        query: str | None = None,
    ) -> float:
        """v5.4: attenuate raw context gravity by goal-residual relevance."""
        raw = self.calc_context_gravity_shift(
            child_obs_list, parent_obs_list,
            **({"query": query} if query is not None else {}),
        )
        if raw <= 0.0:
            return 0.0
        goal = (residual_text or query or "").strip()
        local = observation_summary(child_obs_list)
        if not local or not goal:
            return goal_conditioned_gravity(raw, 0.0)
        with self._lock:
            embeddings = self._embedding_pair(local, goal)
        similarity = cosine_similarity(embeddings[0], embeddings[1])
        return goal_conditioned_gravity(raw, similarity)
