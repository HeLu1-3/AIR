"""BM25 (sparse) and bi-encoder (dense) retrievers with a common interface.

Each retriever indexes the corpus once, then `search(query, k)` returns
{doc_id: score} for the top-k documents of a single query. Searching one query
at a time keeps the latency measurement fair across models.
"""

from pathlib import Path

import numpy as np
import torch

from air.config import CACHE_DIR


class BM25Retriever:
    def __init__(self, corpus: dict[str, str]):
        import bm25s
        import Stemmer

        self.doc_ids = list(corpus)
        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(list(corpus.values()), stopwords="en", stemmer=self.stemmer)
        self.model = bm25s.BM25()
        self.model.index(tokens)
        self._bm25s = bm25s

    def search(self, query: str, k: int) -> dict[str, float]:
        q = self._bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, show_progress=False)
        idx, scores = self.model.retrieve(q, k=k, show_progress=False)
        return {self.doc_ids[i]: float(s) for i, s in zip(idx[0], scores[0])}


class DenseRetriever:
    """Exact cosine-similarity search over normalized embeddings (no ANN index needed at 57k docs)."""

    def __init__(self, model_name_or_path: str, corpus: dict[str, str], cache_name: str,
                 batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name_or_path)
        self.doc_ids = list(corpus)
        cache_file: Path = CACHE_DIR / f"emb_{cache_name}.pt"

        if cache_file.exists():
            self.doc_emb = torch.load(cache_file, map_location=self.model.device)
        else:
            # encode_document applies the model's document prompt (EmbeddingGemma);
            # for MiniLM it is identical to encode().
            self.doc_emb = self.model.encode_document(
                list(corpus.values()), batch_size=batch_size, convert_to_tensor=True,
                normalize_embeddings=True, show_progress_bar=True,
            )
            torch.save(self.doc_emb, cache_file)

    def search(self, query: str, k: int) -> dict[str, float]:
        q = self.model.encode_query(query, convert_to_tensor=True, normalize_embeddings=True)
        scores = self.doc_emb @ q
        top = torch.topk(scores, k)
        vals = top.values.cpu().numpy().astype(np.float64)
        return {self.doc_ids[i]: float(v) for i, v in zip(top.indices.cpu().tolist(), vals)}
