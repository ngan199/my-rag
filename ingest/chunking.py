"""
Step 3: structure-aware chunking.

Pack WHOLE sentences into chunks up to CHUNK_TOKENS tokens, counted with the generator's
own tokenizer, carrying the last sentence of each chunk into the next one (overlap).
A sentence is never split, so a single very long sentence becomes its own chunk.

The chunk id uses a fixed md5 hash of the text (Python's hash() changes on every run),
so ids are stable across runs.
"""
import hashlib
import re
from dataclasses import dataclass

from ingest.corpus import Passage, _pid

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def _stable_hash24(text: str) -> int:
    """24-bit hash of the text, the same on every run (Python's hash() is not)."""
    return int(hashlib.md5(text.encode()).hexdigest()[:6], 16)


@dataclass
class Chunk:
    id: str
    passage_id: str
    title: str
    text: str
    token_count: int
    contextual_text: str = ""   # filled in Step 4

    @property
    def index_text(self) -> str:
        return self.contextual_text or self.text


class StructureAwareChunker:
    def __init__(self, tokenizer, target_tokens: int = 256, overlap: int = 32):
        self.tok = tokenizer
        self.target = target_tokens
        self.overlap = overlap      # any non-zero value = carry ONE sentence over

    def _ntok(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def _make(self, passage: Passage, sents: list[str], n: int) -> Chunk:
        text = " ".join(sents)
        cid = _pid(passage.title, _stable_hash24(text))
        return Chunk(id=cid, passage_id=passage.id, title=passage.title,
                     text=text, token_count=self._ntok(text))

    def chunk(self, passage: Passage) -> list[Chunk]:
        sents = split_sentences(passage.text) or [passage.text]
        chunks, cur, cur_tok, n = [], [], 0, 0
        for s in sents:
            st = self._ntok(s)
            if cur and cur_tok + st > self.target:
                chunks.append(self._make(passage, cur, n)); n += 1
                # overlap: carry the trailing sentence into the next chunk
                cur, cur_tok = ([cur[-1]], self._ntok(cur[-1])) if self.overlap else ([], 0)
            cur.append(s); cur_tok += st
        if cur:
            chunks.append(self._make(passage, cur, n))
        return chunks


def chunk_corpus(passages: list[Passage], chunker: StructureAwareChunker) -> list[Chunk]:
    out: list[Chunk] = []
    for p in passages:
        out.extend(chunker.chunk(p))
    return out


def load_tokenizer():
    from transformers import AutoTokenizer

    from common.config import CFG
    return AutoTokenizer.from_pretrained(CFG.TOKENIZER_MODEL, cache_dir=CFG.HF_CACHE_DIR)


if __name__ == "__main__":
    import numpy as np

    from common.config import CFG
    from ingest.cleaning import run_clean
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa

    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, _ = run_clean(corpus)

    chunker = StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP)
    chunks = chunk_corpus(corpus, chunker)
    _ct = [c.token_count for c in chunks]
    print(f"[chunk] {len(corpus)} passages -> {len(chunks)} chunks  "
          f"(tokens: mean={np.mean(_ct):.0f} p95={np.percentile(_ct, 95):.0f})")
