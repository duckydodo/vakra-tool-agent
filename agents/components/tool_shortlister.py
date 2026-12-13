import re
from collections import Counter
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

_CAMEL_RE_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_RE_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"(?:,\s+|\s+(?:and|then|whose|which)\s+)", re.IGNORECASE)


def _split_identifier(identifier: str) -> str:
    """Split snake_case and camelCase identifiers into space-separated words."""
    if not identifier:
        return ""
    s = identifier.replace("_", " ").replace("-", " ")
    s = _CAMEL_RE_2.sub(r"\1 \2", s)
    s = _CAMEL_RE_1.sub(r"\1 \2", s)
    return " ".join(s.split())


def _tokenize(text: str) -> list[str]:
    """Tokenize text with identifier splitting and lowercasing for BM25."""
    expanded = _split_identifier(text).lower()
    return _TOKEN_RE.findall(expanded)


def _decompose_query(query: str, min_words: int = 10) -> list[str]:
    """Split long compound queries into ``[full_query, clause_1, ...]`` for multi-hop recall."""
    words = query.split()
    if len(words) <= min_words:
        return [query]

    raw_clauses = _CLAUSE_SPLIT_RE.split(query)
    clauses = [c.strip() for c in raw_clauses if len(c.strip().split()) >= 3]
    if len(clauses) < 2:
        return [query]
    return [query] + clauses


class _BM25Index:
    """Lightweight self-contained Okapi BM25 scorer backed by NumPy."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.num_docs = len(corpus_tokens)
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float32)
        self.tf_norm = np.zeros((0, 0), dtype=np.float32)

        if self.num_docs == 0:
            return

        doc_freqs: Counter[str] = Counter()
        doc_lens = np.array([len(toks) for toks in corpus_tokens], dtype=np.float32)
        avg_dl = float(doc_lens.mean()) if self.num_docs > 0 else 1.0
        if avg_dl == 0.0:
            avg_dl = 1.0

        for toks in corpus_tokens:
            for tok in set(toks):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
                doc_freqs[tok] += 1

        vocab_size = len(self.vocab)
        if vocab_size == 0:
            return

        self.idf = np.zeros(vocab_size, dtype=np.float32)
        for tok, idx in self.vocab.items():
            df = doc_freqs[tok]
            self.idf[idx] = np.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

        tf_matrix = np.zeros((self.num_docs, vocab_size), dtype=np.float32)
        for doc_i, toks in enumerate(corpus_tokens):
            counts = Counter(toks)
            for tok, cnt in counts.items():
                tf_matrix[doc_i, self.vocab[tok]] = float(cnt)

        len_norm = (1.0 - self.b) + self.b * (doc_lens[:, None] / avg_dl)
        denom = tf_matrix + self.k1 * len_norm
        self.tf_norm = np.where(denom > 0, (tf_matrix * (self.k1 + 1.0)) / denom, 0.0)

    def score(self, query: str) -> np.ndarray:
        """Compute BM25 scores for *query* across all indexed documents."""
        if self.num_docs == 0 or len(self.vocab) == 0:
            return np.zeros(self.num_docs, dtype=np.float32)

        q_tokens = _tokenize(query)
        q_indices = [self.vocab[t] for t in q_tokens if t in self.vocab]
        if not q_indices:
            return np.zeros(self.num_docs, dtype=np.float32)

        q_counts = Counter(q_indices)
        scores = np.zeros(self.num_docs, dtype=np.float32)
        for idx, count in q_counts.items():
            scores += count * self.idf[idx] * self.tf_norm[:, idx]
        return scores


class ToolShortlister:
    """Retrieve the most relevant tools via schema-enriched multi-clause hybrid BM25 + dense RRF.

    Parameters
    ----------
    top_k : int
        Maximum number of tools to return.  If the catalog is already at or
        below this size the shortlister is a no-op.
    model_name : str
        HuggingFace sentence-transformers model identifier.
    rrf_k : int
        Reciprocal Rank Fusion smoothing constant (default: 60).
    bm25_weight : float
        Weight applied to the BM25 RRF term relative to the dense RRF term
        (default: 0.3).  Set to ``0.0`` for pure dense ranking.
    multi_clause : bool
        If True (default), long compound queries (>10 words) are decomposed on
        clause boundaries and fused via RRF to improve multi-hop tool recall.
    """

    def __init__(
        self,
        top_k: int = 128,
        model_name: str = "all-MiniLM-L6-v2",
        rrf_k: int = 60,
        bm25_weight: float = 0.3,
        multi_clause: bool = True,
    ):
        self.top_k = top_k
        self.model = SentenceTransformer(model_name)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.multi_clause = multi_clause
        # Populated by encode_tools()
        self._tool_embeddings: np.ndarray | None = None
        self._bm25_index: _BM25Index | None = None
        self._tools: list | None = None

    @staticmethod
    def _extract_param_info(tool: Any) -> list[tuple[str, str]]:
        """Extract ``(param_name, param_description)`` pairs from tool schema."""
        params: list[tuple[str, str]] = []

        if isinstance(tool, dict):
            schema = (
                tool.get("inputSchema")
                or tool.get("args_schema")
                or tool.get("parameters")
            )
            if isinstance(schema, dict):
                props = schema.get("properties", {})
                if isinstance(props, dict):
                    for pname, pinfo in props.items():
                        pdesc = (
                            pinfo.get("description", "")
                            if isinstance(pinfo, dict)
                            else ""
                        )
                        params.append((str(pname), str(pdesc or "")))
            return params

        args_schema = getattr(tool, "args_schema", None)
        if isinstance(args_schema, dict):
            props = args_schema.get("properties", {})
            if isinstance(props, dict):
                for pname, pinfo in props.items():
                    pdesc = (
                        pinfo.get("description", "")
                        if isinstance(pinfo, dict)
                        else ""
                    )
                    params.append((str(pname), str(pdesc or "")))
                return params
        elif args_schema is not None:
            model_fields = getattr(args_schema, "model_fields", None)
            if isinstance(model_fields, dict):
                for pname, field in model_fields.items():
                    pdesc = getattr(field, "description", "") or ""
                    params.append((str(pname), str(pdesc)))
                return params
            v1_fields = getattr(args_schema, "__fields__", None)
            if isinstance(v1_fields, dict):
                for pname, field in v1_fields.items():
                    field_info = getattr(field, "field_info", None)
                    pdesc = getattr(field_info, "description", "") if field_info else ""
                    params.append((str(pname), str(pdesc or "")))
                return params

        tool_args = getattr(tool, "args", None)
        if isinstance(tool_args, dict):
            for pname, pinfo in tool_args.items():
                pdesc = pinfo.get("description", "") if isinstance(pinfo, dict) else ""
                params.append((str(pname), str(pdesc or "")))

        return params

    @classmethod
    def _tool_text(cls, tool: Any) -> str:
        """Build schema-enriched text representation for embedding and BM25."""
        if isinstance(tool, dict):
            name = tool.get("name", "") or ""
            description = tool.get("description", "") or ""
        else:
            name = getattr(tool, "name", "") or ""
            description = getattr(tool, "description", "") or ""

        readable_name = _split_identifier(name)
        header = (
            f"{readable_name} ({name}): {description}"
            if readable_name != name
            else f"{name}: {description}"
        )

        params = cls._extract_param_info(tool)
        if not params:
            return header

        param_parts = []
        for pname, pdesc in params:
            readable_p = _split_identifier(pname)
            if pdesc:
                param_parts.append(f"{readable_p}: {pdesc}")
            else:
                param_parts.append(readable_p)
        return f"{header} | Parameters: {'; '.join(param_parts)}"

    @staticmethod
    def _tool_name(tool: Any) -> str:
        """Extract the name from a tool (dict or StructuredTool)."""
        if isinstance(tool, dict):
            return tool.get("name", "")
        return getattr(tool, "name", "")

    def encode_tools(self, tools: list) -> None:
        """Pre-compute dense embeddings and BM25 index for a tool catalog."""
        self._tools = list(tools)
        texts = [self._tool_text(t) for t in self._tools]
        self._tool_embeddings = self.model.encode(texts, convert_to_numpy=True)
        self._bm25_index = _BM25Index([_tokenize(text) for text in texts])

    def _rank_candidates(
        self,
        query: str,
        candidates: list,
        candidate_indices: list[int],
    ) -> list[int]:
        """Return *candidates* indices sorted descending by hybrid RRF score."""
        num_cands = len(candidates)
        if num_cands <= 1:
            return list(range(num_cands))

        use_cached = (
            self._tool_embeddings is not None
            and self._bm25_index is not None
            and self._tools is not None
        )

        if use_cached:
            tool_embs = self._tool_embeddings[candidate_indices]
            bm25_index = self._bm25_index
        else:
            texts = [self._tool_text(t) for t in candidates]
            tool_embs = self.model.encode(texts, convert_to_numpy=True)
            bm25_index = _BM25Index([_tokenize(text) for text in texts])

        sub_queries = _decompose_query(query) if self.multi_clause else [query]
        query_embs = self.model.encode(sub_queries, convert_to_numpy=True)

        tool_norms = np.linalg.norm(tool_embs, axis=1, keepdims=True)
        query_norms = np.linalg.norm(query_embs, axis=1, keepdims=True)
        tool_embs_normed = tool_embs / np.where(tool_norms == 0, 1, tool_norms)
        query_embs_normed = query_embs / np.where(query_norms == 0, 1, query_norms)

        # Shape: (num_cands, num_sub_queries)
        dense_sim_matrix = tool_embs_normed @ query_embs_normed.T

        num_clauses = len(sub_queries) - 1
        rrf_scores = np.zeros(num_cands, dtype=np.float32)

        for q_idx, sub_q in enumerate(sub_queries):
            q_weight = 1.0 if q_idx == 0 else (1.0 / max(1, num_clauses))

            dense_scores = dense_sim_matrix[:, q_idx]
            dense_order = np.argsort(dense_scores)[::-1]
            dense_ranks = np.empty(num_cands, dtype=np.float32)
            dense_ranks[dense_order] = np.arange(1, num_cands + 1, dtype=np.float32)
            rrf_scores += q_weight * (1.0 / (self.rrf_k + dense_ranks))

            if self.bm25_weight != 0.0:
                bm25_all = bm25_index.score(sub_q)
                bm25_scores = bm25_all[candidate_indices] if use_cached else bm25_all
                bm25_order = np.argsort(bm25_scores)[::-1]
                bm25_ranks = np.empty(num_cands, dtype=np.float32)
                bm25_ranks[bm25_order] = np.arange(1, num_cands + 1, dtype=np.float32)
                rrf_scores += q_weight * self.bm25_weight * (1.0 / (self.rrf_k + bm25_ranks))

        return [int(i) for i in np.argsort(rrf_scores)[::-1]]

    def rank_all(self, query: str, tools: list) -> list:
        """Return all *tools* ranked by relevance (``query_*`` pinned first)."""
        pinned = [t for t in tools if self._tool_name(t).startswith("query_")]
        candidate_indices = [
            i for i, t in enumerate(tools) if not self._tool_name(t).startswith("query_")
        ]
        candidates = [tools[i] for i in candidate_indices]
        if not candidates:
            return pinned

        if self._tools is not None and len(self._tools) != len(tools):
            saved = (self._tools, self._tool_embeddings, self._bm25_index)
            self._tools = None
            try:
                order = self._rank_candidates(query, candidates, candidate_indices)
            finally:
                self._tools, self._tool_embeddings, self._bm25_index = saved
        else:
            order = self._rank_candidates(query, candidates, candidate_indices)

        return pinned + [candidates[i] for i in order]

    def shortlist(self, query: str, tools: list) -> list:
        """Return the *top_k* tools most relevant to *query*."""
        if len(tools) <= self.top_k:
            return tools

        pinned = [t for t in tools if self._tool_name(t).startswith("query_")]
        candidate_indices = [
            i for i, t in enumerate(tools) if not self._tool_name(t).startswith("query_")
        ]
        candidates = [tools[i] for i in candidate_indices]

        remaining_slots = self.top_k - len(pinned)

        if remaining_slots <= 0 or not candidates:
            return pinned

        if remaining_slots >= len(candidates):
            return pinned + candidates

        if self._tools is not None and len(self._tools) != len(tools):
            saved = (self._tools, self._tool_embeddings, self._bm25_index)
            self._tools = None
            try:
                order = self._rank_candidates(query, candidates, candidate_indices)
            finally:
                self._tools, self._tool_embeddings, self._bm25_index = saved
        else:
            order = self._rank_candidates(query, candidates, candidate_indices)

        return pinned + [candidates[i] for i in order[:remaining_slots]]
