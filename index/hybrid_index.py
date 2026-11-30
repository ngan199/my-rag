"""
Step 6: build the hybrid index (LanceDB dense + bm25s sparse).

Dense embeddings catch paraphrase ("who made the film" ~ "directed by"); BM25 catches exact
tokens (names, IDs, numbers) that dense models blur. Both are built over the CONTEXTUALIZED
chunk text (Chunk.index_text) and keyed by chunk.id. LanceDB also stores the plain chunk text,
which is what the generator reads later. Both indexes are saved, so reruns skip the rebuild.

Memory and progress:
  - embedding batch 32 (CFG.EMBED_BATCH_SIZE): same vectors as batch 64, 2.14 vs 3.13 GiB
  - embedding runs in slices of LOG_EVERY chunks only to print progress (~50 min on the M1);
    the vectors are the same as one encode() call

Run (long job, from the project root):  python -m index.hybrid_index
"""
import pickle
import time

import bm25s
import numpy as np
import Stemmer

from common.config import CFG
from common.device import memory_snapshot
from ingest.chunking import Chunk
from models.aux_models import free, load_embedder

LOG_EVERY = 1024


def embed_texts(embedder, texts: list[str], batch_size: int = CFG.EMBED_BATCH_SIZE,
                is_query: bool = False, log: bool = False) -> np.ndarray:
    kw = {"batch_size": batch_size, "normalize_embeddings": True,
          "convert_to_numpy": True, "show_progress_bar": False}
    if is_query:                       # Qwen3-Embedding wants a query instruction prompt
        kw["prompt_name"] = "query"
    if not log:
        return embedder.encode(texts, **kw).astype("float32")
    out, t0 = [], time.time()
    for i in range(0, len(texts), LOG_EVERY):
        out.append(embedder.encode(texts[i:i + LOG_EVERY], **kw))
        done = min(i + LOG_EVERY, len(texts))
        rate = (time.time() - t0) / done
        print(f"[embed] {done}/{len(texts)}  {rate * 1000:.0f} ms/chunk  "
              f"ETA {rate * (len(texts) - done) / 60:.1f} min", flush=True)
    return np.concatenate(out).astype("float32")


class LanceVectorStore:
    def __init__(self, uri: str, table: str = "chunks"):
        import lancedb
        self.db = lancedb.connect(uri)
        self.table_name = table
        self.tbl = None

    def build(self, chunks: list[Chunk], vectors: np.ndarray):
        rows = [{"id": c.id, "vector": vectors[i], "title": c.title, "text": c.text}
                for i, c in enumerate(chunks)]
        self.tbl = self.db.create_table(self.table_name, data=rows, mode="overwrite")
        return self

    def open(self):
        self.tbl = self.db.open_table(self.table_name)
        return self

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self.tbl.search(qvec).metric("cosine").limit(k).to_list()
        self.last_raw = res        # kept only so tracing can record LanceDB's raw rows; not used by the pipeline
        # cosine "_distance" in [0,2]; convert to similarity in [0,1]
        return [(r["id"], 1.0 - r["_distance"] / 2.0) for r in res]


class BM25Index:
    def __init__(self):
        self.stemmer = Stemmer.Stemmer("english")
        self.retriever = None
        self.ids: list[str] = []

    def __getstate__(self):                 # PyStemmer (Cython) is not picklable
        d = self.__dict__.copy()
        d["stemmer"] = None
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.stemmer = Stemmer.Stemmer("english")

    def build(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        tokens = bm25s.tokenize([c.index_text for c in chunks], stemmer=self.stemmer)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens)
        return self

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        q = bm25s.tokenize(query, stemmer=self.stemmer)
        idx, scores = self.retriever.retrieve(q, k=min(k, len(self.ids)))
        return [(self.ids[int(i)], float(s)) for i, s in zip(idx[0], scores[0])]


def build_or_load_index(chunks: list[Chunk]):
    lance_dir = CFG.ARTIFACTS_DIR / "lancedb"
    bm25_ckpt = CFG.ARTIFACTS_DIR / f"bm25_{len(chunks)}.pkl"
    vec = LanceVectorStore(str(lance_dir))
    bm25 = BM25Index()
    if lance_dir.exists() and bm25_ckpt.exists():
        print("[index] loading checkpoints")
        vec.open()
        bm25 = pickle.load(open(bm25_ckpt, "rb"))
        return vec, bm25
    # dense: load the embedder JUST for indexing, then free it
    emb = load_embedder(CFG.EMBED_MODEL_OFFLINE)
    memory_snapshot("embedder(offline)")
    t0 = time.time()
    vectors = embed_texts(emb, [c.index_text for c in chunks], log=True)
    print(f"[index] embedded {len(chunks)} chunks in {time.time() - t0:.1f}s, dim={vectors.shape[1]}")
    free(emb)
    memory_snapshot("after free embedder")
    vec.build(chunks, vectors)
    bm25.build(chunks)
    pickle.dump(bm25, open(bm25_ckpt, "wb"))
    return vec, bm25


if __name__ == "__main__":
    from common.seed import set_determinism
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.contextualize import contextualize_or_load
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa

    set_determinism(CFG.SEED)
    corpus, _ = run_clean(CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)[0])
    chunks = chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP))
    chunks = contextualize_or_load(chunks, corpus)          # loads chunks_ctx_21259.pkl

    # call through the module (not this __main__ copy) so the pickled BM25Index is stored as
    # index.hybrid_index.BM25Index and other modules can load it
    from index.hybrid_index import build_or_load_index as _build_or_load_index
    vec_store, bm25_index = _build_or_load_index(chunks)
    print(f"[index] LanceDB on-disk: {CFG.ARTIFACTS_DIR / 'lancedb'}  |  bm25 over {len(bm25_index.ids)} chunks")
