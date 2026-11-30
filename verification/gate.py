"""
Step 10: atomic-claim verification gate (+ Chain-of-Verification).

Hallucination firewall #2, the decisive one. The drafted answer is split into atomic claims,
then each claim is checked against the cited context with the faithfulness verifier
(the LLM judge, since USE_LLM_JUDGE = True). A claim below TAU_CLAIM is unsupported; the
gate fails and the answer is downgraded to an abstention (Step 11).
cove_revise (Chain-of-Verification) is defined here but not called by the pipeline.

Run (from the project root):  python -m verification.gate
"""
import re
from dataclasses import dataclass

from common.llm_client import LocalLLM
from generation.cited import _CITE_RE, CitedAnswer, format_context
from retrieval.retrieve import RetrievedChunk

CLAIM_DECOMP_PROMPT = (
    "Split the answer into a numbered list of atomic, independently checkable factual "
    "claims. Drop opinions and citation markers. One claim per line.\nAnswer: {a}"
)


class ClaimExtractor:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def extract(self, answer: str) -> list[str]:
        clean = _CITE_RE.sub("", answer).strip()
        if not clean:
            return []
        out = self.llm.chat("You extract atomic factual claims.",
                            CLAIM_DECOMP_PROMPT.format(a=clean), max_tokens=300)
        claims = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip(" -•\t")
                  for ln in out.splitlines() if ln.strip()]
        return [c for c in claims if len(c) > 3]


@dataclass
class ClaimVerdict:
    claim: str
    score: float
    supported: bool
    nli: float
    minicheck: float | None


@dataclass
class GateResult:
    passed: bool
    verdicts: list[ClaimVerdict]
    min_support: float
    n_claims: int


class VerificationGate:
    def __init__(self, verifier, extractor: ClaimExtractor, tau_claim: float):
        self.verifier, self.extractor, self.tau = verifier, extractor, tau_claim

    def check(self, cited: CitedAnswer, chunks: list[RetrievedChunk]) -> GateResult:
        claims = self.extractor.extract(cited.text)
        used = [c for c in chunks if c.id in set(cited.cited_ids)] or chunks
        context = "\n\n".join(c.text for c in used)   # the LLM judge handles long multi-passage context
        verdicts = []
        for cl in claims:
            s = self.verifier.support(cl, context)
            verdicts.append(ClaimVerdict(cl, s["score"], s["score"] >= self.tau,
                                         s["nli"], s["minicheck"]))
        min_support = min((v.score for v in verdicts), default=0.0)
        passed = len(verdicts) > 0 and all(v.supported for v in verdicts)
        return GateResult(passed, verdicts, min_support, len(verdicts))


COVE_PROMPT = (
    "Revise the answer so EVERY sentence is directly supported by the context. Remove or "
    "soften any claim not supported. Keep citations [id].\n\nContext:\n{ctx}\n\n"
    "Answer:\n{ans}\n\nRevised answer:"
)


def cove_revise(answer: str, chunks: list[RetrievedChunk], llm: LocalLLM) -> str:
    ctx = format_context(chunks)
    return llm.chat("You make answers strictly faithful to context.",
                    COVE_PROMPT.format(ctx=ctx, ans=answer), max_tokens=400).strip()


if __name__ == "__main__":
    from common.config import CFG
    from common.llm_client import llm
    from common.seed import set_determinism
    from common.tracing import get_langfuse
    from generation.cited import CitedGenerator
    from index.hybrid_index import build_or_load_index
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.contextualize import contextualize_or_load
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa
    from models.aux_models import Qwen3Reranker, load_embedder, load_verifier
    from retrieval.retrieve import HybridRetriever, RerankerStage, make_retrieve_and_rerank

    # Steps 1-9 objects this demo reuses (_q, _reranked, _ans, verifier)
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
    verifier = load_verifier(llm)
    _q = qa_items[0]
    _reranked = retrieve_and_rerank(_q.question)
    _ans = CitedGenerator(llm).generate(_q.question, _reranked)

    claim_extractor = ClaimExtractor(llm)
    gate = VerificationGate(verifier, claim_extractor, CFG.TAU_CLAIM)

    if llm.is_up() and not _ans.abstained:
        _gr = gate.check(_ans, _reranked)
        print(f"A: {_ans.text}")
        print(f"claims={_gr.n_claims}  passed={_gr.passed}  min_support={_gr.min_support:.2f}")
        for v in _gr.verdicts:
            print(f"   [{'OK ' if v.supported else 'XX '}{v.score:.2f}] {v.claim[:80]}")
    else:
        print("[gate] skipping live demo (server down or model abstained)")

    if get_langfuse():
        get_langfuse().flush()
