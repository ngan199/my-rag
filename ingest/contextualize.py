"""
Step 4: Contextual Retrieval.

For each chunk, the local LLM (qwen3:8b) writes one short sentence that situates the chunk
in its document ("This chunk introduces the 1994 film Ed Wood..."). That sentence is
prepended to the chunk text used for indexing (Chunk.index_text), so a chunk like
"revenue grew 3% that quarter" becomes findable on its own.

On the M1 the run takes ~33 hours, so every finished chunk is appended to a progress file
right away, and a restarted run skips chunks already done (failed chunks are not recorded,
so they are retried on the next start).

Run (long job, from the project root):  python -m ingest.contextualize
"""
import json
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.config import CFG
from common.llm_client import LocalLLM, llm
from ingest.chunking import Chunk
from ingest.corpus import Passage

CONTEXTUALIZE_PROMPT = (
    "Here is a document titled '{title}':\n<document>\n{doc}\n</document>\n\n"
    "Here is a chunk from it:\n<chunk>\n{chunk}\n</chunk>\n\n"
    "Give a short, single-sentence context (<=25 words) that situates this chunk within "
    "the document so it can be retrieved on its own. Answer with the sentence only."
)
SYS_PROMPT = "You write concise retrieval context. Output one sentence, nothing else."
LOG_EVERY = 50


class Contextualizer:
    def __init__(self, llm: LocalLLM, limit: int = 0):
        self.llm = llm
        self.limit = limit
        self.failed = 0             # calls that raised (the chunk keeps its raw text and is retried next run)

    def write_context(self, c: Chunk, doc_lookup: dict[str, str]) -> str:
        """One LLM call: the situating sentence for chunk c ("" if the call failed)."""
        doc = doc_lookup.get(c.passage_id, c.text)[:4000]
        user = CONTEXTUALIZE_PROMPT.format(title=c.title, doc=doc, chunk=c.text)
        try:
            return self.llm.chat(SYS_PROMPT, user, max_tokens=64).strip().replace("\n", " ")
        except Exception:
            self.failed += 1
            return ""

    def contextualize_one(self, c: Chunk, doc_lookup: dict[str, str]) -> None:
        ctx = self.write_context(c, doc_lookup)
        c.contextual_text = (ctx + "\n" + c.text) if ctx else c.text

    def contextualize(self, chunks: list[Chunk], doc_lookup: dict[str, str], workers: int = 1,
                      progress_path: Path | None = None) -> list[Chunk]:
        todo = chunks if not self.limit else chunks[: self.limit]

        # resume: contexts already written by an earlier (interrupted) run
        done: dict[str, str] = {}
        if progress_path and progress_path.exists():
            for line in progress_path.read_text().splitlines():
                rec = json.loads(line)
                done[rec["id"]] = rec["ctx"]
        remaining = [c for c in todo if c.id not in done]
        print(f"[ctx] {len(todo)} chunks to contextualize: {len(done)} already done, {len(remaining)} remaining")

        lock = threading.Lock()
        out_file = open(progress_path, "a") if progress_path else None
        t0, n_new = time.time(), 0

        def _one(c: Chunk):
            nonlocal n_new
            ctx = self.write_context(c, doc_lookup)
            with lock:
                if ctx and out_file:            # record only successes, so failures are retried later
                    out_file.write(json.dumps({"id": c.id, "ctx": ctx}) + "\n")
                    out_file.flush()
                if ctx:
                    done[c.id] = ctx
                n_new += 1
                if n_new % LOG_EVERY == 0 or n_new == len(remaining):
                    rate = (time.time() - t0) / n_new
                    eta_h = rate * (len(remaining) - n_new) / 3600
                    print(f"[ctx] {len(done)}/{len(todo)} done  {rate:.2f}s/chunk  "
                          f"ETA {eta_h:.1f}h  failed {self.failed}", flush=True)

        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_one, remaining))
        finally:
            if out_file:
                out_file.close()

        for c in todo:
            ctx = done.get(c.id, "")
            c.contextual_text = (ctx + "\n" + c.text) if ctx else c.text
        for c in chunks[len(todo):]:        # uncapped remainder keeps raw text
            c.contextual_text = c.text
        return chunks


def contextualize_or_load(chunks: list[Chunk], corpus: list[Passage]) -> list[Chunk]:
    ckpt = CFG.ARTIFACTS_DIR / f"chunks_ctx_{len(chunks)}.pkl"
    if ckpt.exists():
        print(f"[ctx] loading checkpoint {ckpt.name}")
        return pickle.load(open(ckpt, "rb"))
    doc_lookup = {p.id: p.text for p in corpus}
    if not llm.is_up():
        print("[ctx] WARNING: Ollama server not up — using raw chunk text (no contextualization).")
        for c in chunks:
            c.contextual_text = c.text
        return chunks
    progress = CFG.ARTIFACTS_DIR / f"chunks_ctx_{len(chunks)}.progress.jsonl"
    ctx = Contextualizer(llm, limit=CFG.CONTEXTUALIZE_LIMIT)
    out = ctx.contextualize(chunks, doc_lookup, workers=CFG.CONTEXTUALIZE_WORKERS, progress_path=progress)
    missing = sum(1 for c in out if c.contextual_text == c.text)
    print(f"[ctx] failed calls this run: {ctx.failed} | chunks without context: {missing}")
    if missing == 0 or CFG.CONTEXTUALIZE_LIMIT:
        pickle.dump(out, open(ckpt, "wb"))      # final checkpoint
        print(f"[ctx] saved {ckpt.name}")
    else:
        print("[ctx] not saving the final checkpoint yet: rerun to retry the chunks that failed")
    return out


if __name__ == "__main__":
    from common.seed import set_determinism
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa

    set_determinism(CFG.SEED)
    corpus, _ = run_clean(CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)[0])
    chunks = chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP))

    _t0 = time.time()
    chunks = contextualize_or_load(chunks, corpus)
    print(f"[ctx] done in {time.time() - _t0:.1f}s")
    _demo = next((c for c in chunks if c.contextual_text != c.text), chunks[0])
    print("\nBefore:\n ", _demo.text[:200])
    print("After (context-prefixed):\n ", _demo.contextual_text[:260])
