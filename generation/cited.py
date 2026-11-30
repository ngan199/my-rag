"""
Step 9: constrained, cited generation.

Hallucination firewall #1. The system prompt forbids outside knowledge, requires an inline
[chunk_id] citation for every claim, and provides an explicit abstain token when the context
is insufficient. Citations are then validated against the real chunk ids and any the model
invented are dropped, so a fabricated citation can never survive to the user.

Run (from the project root):  python -m generation.cited
"""
import re
from dataclasses import dataclass

from common.llm_client import LocalLLM
from retrieval.retrieve import RetrievedChunk

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
GENERATION_SYSTEM_PROMPT = (
    "You answer strictly from the numbered context passages. Rules:\n"
    "1. Use ONLY facts in the passages — never outside knowledge.\n"
    f"2. If the passages do not contain the answer, reply with exactly: {ABSTAIN_TOKEN}\n"
    "3. Every sentence MUST end with a citation to the passage id(s) it uses, like [abc123def456].\n"
    "4. Be concise and factual."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(f"[{c.id}] (title: {c.title}) {c.text}" for c in chunks)


_CITE_RE = re.compile(r"\[([0-9a-f]{12})\]")


def parse_citations(text: str, valid_ids: set[str]) -> tuple[list[str], str]:
    found = _CITE_RE.findall(text)
    valid = [c for c in dict.fromkeys(found) if c in valid_ids]
    invalid = [c for c in dict.fromkeys(found) if c not in valid_ids]
    cleaned = text
    for bad in invalid:                       # strip hallucinated citation markers
        cleaned = cleaned.replace(f"[{bad}]", "")
    return valid, cleaned


@dataclass
class CitedAnswer:
    text: str
    cited_ids: list[str]
    abstained: bool
    raw: str


class CitedGenerator:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> CitedAnswer:
        ctx = format_context(chunks)
        user = f"Context passages:\n{ctx}\n\nQuestion: {question}\n\nAnswer:"
        raw = self.llm.chat(GENERATION_SYSTEM_PROMPT, user, max_tokens=400).strip()
        if ABSTAIN_TOKEN in raw:
            return CitedAnswer(text="", cited_ids=[], abstained=True, raw=raw)
        valid_ids = {c.id for c in chunks}
        cited, cleaned = parse_citations(raw, valid_ids)
        return CitedAnswer(text=cleaned.strip(), cited_ids=cited, abstained=False, raw=raw)


if __name__ == "__main__":
    from common.config import CFG
    from common.llm_client import llm
    from common.seed import set_determinism
    from common.tracing import get_langfuse
    from index.hybrid_index import build_or_load_index
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.contextualize import contextualize_or_load
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa
    from models.aux_models import Qwen3Reranker, load_embedder
    from retrieval.retrieve import HybridRetriever, RerankerStage, make_retrieve_and_rerank

    # Steps 1-7 objects this demo reuses (_q = qa_items[0], _reranked)
    set_determinism(CFG.SEED)
    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, _ = run_clean(corpus)
    chunks = contextualize_or_load(
        chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP)), corpus)
    vec_store, bm25_index = build_or_load_index(chunks)
    retrieve_and_rerank = make_retrieve_and_rerank(
        HybridRetriever(vec_store, bm25_index, load_embedder(CFG.EMBED_MODEL_ONLINE),
                        {c.id: c for c in chunks}, CFG.RRF_K),
        RerankerStage(Qwen3Reranker(CFG.RERANK_MODEL)))
    _q = qa_items[0]
    _reranked = retrieve_and_rerank(_q.question)

    generator = CitedGenerator(llm)
    if llm.is_up():
        _ans = generator.generate(_q.question, _reranked)
        print(f"Q: {_q.question}")
        print(f"abstained={_ans.abstained}  citations={_ans.cited_ids}")
        print(f"A: {_ans.text[:400]}")
    else:
        print("[gen] Ollama server down; skipping live demo")

    if get_langfuse():
        get_langfuse().flush()
