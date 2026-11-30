"""
Step 7: retrieval + Reciprocal Rank Fusion + reranking.

Two-stage retrieval: cheap recall, then expensive precision.
  1. dense (LanceDB) + BM25 each return their top RETRIEVE_K chunks
  2. Reciprocal Rank Fusion merges them: score = sum of 1/(RRF_K + rank), scale-free
  3. the reranker scores the fused candidates against the question (plain chunk text)
     and keeps the best RERANK_TOP_N for the generator
passage_recall checks the lift against HotpotQA gold titles (evaluation-only labels).

Run (from the project root):  python -m retrieval.retrieve
"""
from dataclasses import asdict, dataclass

import numpy as np

from common.config import CFG
from common.tracing import observe
from index.hybrid_index import embed_texts


def _plain(x):
    """numpy values -> plain Python, only so the trace can be stored as JSON (values unchanged)."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


@dataclass
class RetrievedChunk:
    id: str
    title: str
    text: str
    score: float
    source: str = "hybrid"


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self, vec_store, bm25, embedder, id_to_chunk, rrf_k=60):
        self.vec, self.bm25, self.embedder = vec_store, bm25, embedder
        self.id_to_chunk, self.rrf_k = id_to_chunk, rrf_k

    def _mk(self, cid: str, score: float, source: str) -> RetrievedChunk | None:
        c = self.id_to_chunk.get(cid)
        if not c:
            return None
        return RetrievedChunk(id=cid, title=c.title, text=c.text, score=score, source=source)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        with observe("vec_store.search", "retriever", input={"query": query, "k": k}) as s:
            qvec = embed_texts(self.embedder, [query], is_query=True)[0]
            s.update(input={"query": query, "k": k, "query_vector": _plain(qvec)})
            dense = self.vec.search(qvec, k)
            s.update(output={"lancedb_raw_rows": _plain(self.vec.last_raw), "returned": _plain(dense)})
        with observe("bm25.search", "retriever", input={"query": query, "k": k}) as s:
            sparse = self.bm25.search(query, k)
            s.update(output=_plain(sparse))
        with observe("rrf_fuse", "span") as s:
            rankings = [[i for i, _ in dense], [i for i, _ in sparse]]
            s.update(input={"rankings": rankings, "k": self.rrf_k})
            fused = rrf_fuse(rankings, self.rrf_k)[:k]
            s.update(output=_plain(fused))
        return [c for c in (self._mk(cid, s, "hybrid") for cid, s in fused) if c]

    def dense_only(self, query: str, k: int) -> list[RetrievedChunk]:
        qvec = embed_texts(self.embedder, [query], is_query=True)[0]
        return [c for c in (self._mk(cid, s, "dense") for cid, s in self.vec.search(qvec, k)) if c]


class RerankerStage:
    def __init__(self, reranker):
        self.reranker = reranker

    def rerank(self, query: str, cands: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
        if not cands:
            return []
        with observe("reranker_stage.rerank", "span",
                     input={"query": query, "candidates": [asdict(c) for c in cands], "top_n": top_n}) as span:
            scores = self.reranker.score(query, [c.text for c in cands])
            ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_n]
            out = []
            for c, s in ranked:
                c.score, c.source = float(s), "reranked"
                out.append(c)
            span.update(output={"reranker_scores_all": _plain(scores), "returned": [asdict(c) for c in out]})
        return out


def make_retrieve_and_rerank(retriever: HybridRetriever, reranker_stage: RerankerStage):
    def retrieve_and_rerank(query: str) -> list[RetrievedChunk]:
        with observe("retrieve_and_rerank", "chain", input=query) as span:
            out = reranker_stage.rerank(query, retriever.retrieve(query, CFG.RETRIEVE_K), CFG.RERANK_TOP_N)
            span.update(output=[asdict(c) for c in out])
        return out
    return retrieve_and_rerank


def passage_recall(retrieved: list[RetrievedChunk], gold_titles: list[str]) -> float:
    if not gold_titles:
        return float("nan")
    got = {r.title for r in retrieved}
    return len(got & set(gold_titles)) / len(set(gold_titles))


if __name__ == "__main__":
    from common.device import memory_snapshot
    from common.seed import set_determinism
    from index.hybrid_index import build_or_load_index
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.contextualize import contextualize_or_load
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa
    from models.aux_models import Qwen3Reranker, load_embedder

    set_determinism(CFG.SEED)
    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, _ = run_clean(corpus)
    chunks = chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP))
    chunks = contextualize_or_load(chunks, corpus)
    vec_store, bm25_index = build_or_load_index(chunks)
    id_to_chunk = {c.id: c for c in chunks}

    online_embedder = load_embedder(CFG.EMBED_MODEL_ONLINE)
    memory_snapshot("embedder(online)")
    reranker = Qwen3Reranker(CFG.RERANK_MODEL)
    memory_snapshot("reranker")

    retriever = HybridRetriever(vec_store, bm25_index, online_embedder, id_to_chunk, CFG.RRF_K)
    retrieve_and_rerank = make_retrieve_and_rerank(retriever, RerankerStage(reranker))

    _q = qa_items[0]
    _dense = retriever.dense_only(_q.question, CFG.RERANK_TOP_N)
    _hybrid = retriever.retrieve(_q.question, CFG.RERANK_TOP_N)
    _reranked = retrieve_and_rerank(_q.question)
    print(f"Q: {_q.question}\n gold titles: {_q.gold_titles}")
    print(f" recall@{CFG.RERANK_TOP_N}:  dense={passage_recall(_dense, _q.gold_titles):.2f}  "
          f"hybrid={passage_recall(_hybrid, _q.gold_titles):.2f}  "
          f"reranked={passage_recall(_reranked, _q.gold_titles):.2f}")
    print(" top-3 reranked:")
    for r in _reranked[:3]:
        print(f"   [{r.id}] ({r.score:.3f}) {r.title}: {r.text[:90]}...")

    from common.tracing import get_langfuse
    if get_langfuse():
        get_langfuse().flush()          # send the traces before the script exits
        print("[tracing] sent to Langfuse:", CFG.LANGFUSE_BASE_URL)
