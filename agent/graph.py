"""
Step 12: the agent, a LangGraph CRAG / Self-RAG loop.

The components are wired into a stateful graph that corrects itself:
route -> retrieve -> grade (CRAG). Strong evidence -> generate; weak -> refine and re-retrieve
(up to MAX_HOPS); hopeless -> abstain without generating (the #1 cause of hallucination is
generating from bad context). After generation -> verify, then finalize through the
abstention policy. The loop is bounded so latency stays in budget.

The node functions use module-level components (router, retrieve_and_rerank, generator, ...)
built once by load_components().

Run (from the project root):  python -m agent.graph
"""
import re
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from common.config import CFG
from common.llm_client import LocalLLM
from generation.cited import CitedAnswer
from policy.abstention import FinalAnswer
from retrieval.retrieve import RetrievedChunk
from routing.route import detect_false_premise

# components used by the nodes; set by load_components()
llm = router = decomposer = retrieve_and_rerank = generator = gate = abstention_policy = None
online_embedder = None


class AgentState(TypedDict, total=False):
    question: str
    route: str
    false_premise: bool
    query: str
    evidence: list
    grade: float
    draft: Any
    gate: Any
    final: Any
    hops: int
    trace: list
    latencies: dict


GRADE_PROMPT = (
    "On a scale 0.0-1.0, how well do these passages let you fully answer the question? "
    "Reply with only a number.\nQuestion: {q}\nPassages:\n{ctx}"
)


def grade_evidence(query: str, chunks: list[RetrievedChunk], llm: LocalLLM) -> float:
    ctx = "\n".join(f"- {c.text[:200]}" for c in chunks[:8])
    out = llm.chat("You grade retrieval sufficiency.",
                   GRADE_PROMPT.format(q=query, ctx=ctx), max_tokens=8)
    m = re.search(r"[01](?:\.\d+)?", out)
    return float(m.group()) if m else 0.5


def _timed(state: AgentState, stage: str, dt: float):
    state.setdefault("latencies", {})[stage] = state.get("latencies", {}).get(stage, 0.0) + dt
    state.setdefault("trace", []).append((stage, round(dt, 3)))


def n_route(state: AgentState) -> AgentState:
    t = time.time()
    state["route"] = router.route(state["question"])
    state["false_premise"] = detect_false_premise(state["question"], llm)
    state["query"] = state["question"]
    state["hops"] = 0
    _timed(state, "route", time.time() - t)
    return state


def n_retrieve(state: AgentState) -> AgentState:
    t = time.time()
    state["evidence"] = retrieve_and_rerank(state["query"])
    _timed(state, "retrieve", time.time() - t)
    return state


def n_grade(state: AgentState) -> AgentState:
    t = time.time()
    state["grade"] = grade_evidence(state["question"], state.get("evidence", []), llm)
    _timed(state, "grade", time.time() - t)
    return state


def n_refine(state: AgentState) -> AgentState:
    t = time.time()
    state["hops"] = state.get("hops", 0) + 1
    subs = decomposer.decompose(state["question"])
    state["query"] = " ".join(subs)        # broaden the query with sub-questions
    _timed(state, "refine", time.time() - t)
    return state


def n_generate(state: AgentState) -> AgentState:
    t = time.time()
    state["draft"] = generator.generate(state["question"], state.get("evidence", []))
    _timed(state, "generate", time.time() - t)
    return state


def n_verify(state: AgentState) -> AgentState:
    t = time.time()
    draft = state["draft"]
    state["gate"] = None if draft.abstained else gate.check(draft, state["evidence"])
    _timed(state, "verify", time.time() - t)
    return state


def n_finalize(state: AgentState) -> AgentState:
    draft = state.get("draft") or CitedAnswer("", [], True, "")
    state["final"] = abstention_policy.decide(
        state.get("route", "single_hop"), state.get("false_premise", False), draft, state.get("gate"))
    state["final"].trace = {"route": state.get("route"), "hops": state.get("hops", 0),
                            "grade": state.get("grade"), "latencies": state.get("latencies", {})}
    return state


def _after_route(state: AgentState) -> str:
    # false-premise is recorded as a signal but is NOT a hard abstain — an 8B yes/no
    # detector is too noisy; the evidence path (grade + claim verification) decides.
    return "finalize" if state["route"] == "no_retrieval" else "retrieve"


def _after_grade(state: AgentState) -> str:
    g = state.get("grade", 0.0)
    if g >= CFG.CRAG_OK:
        return "generate"
    if g < CFG.CRAG_BAD or state.get("hops", 0) >= CFG.MAX_HOPS:
        return "generate" if g >= CFG.CRAG_BAD else "finalize"   # too weak -> abstain
    return "refine"


def build_agent_graph():
    g = StateGraph(AgentState)
    for name, fn in [("route", n_route), ("retrieve", n_retrieve), ("grade", n_grade),
                     ("refine", n_refine), ("generate", n_generate), ("verify", n_verify),
                     ("finalize", n_finalize)]:
        g.add_node(name, fn)
    g.set_entry_point("route")
    g.add_conditional_edges("route", _after_route, {"retrieve": "retrieve", "finalize": "finalize"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _after_grade,
                            {"generate": "generate", "refine": "refine", "finalize": "finalize"})
    g.add_edge("refine", "retrieve")
    g.add_edge("generate", "verify")
    g.add_edge("verify", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


@dataclass
class RAGResult:
    question: str
    final: FinalAnswer
    route: str
    hops: int
    grade: float
    latencies: dict
    draft_text: str = ""          # the answer BEFORE abstention (for the risk-coverage sweep)
    min_support: float | None = None
    hard_abstain: bool = False    # abstained for a non-gate reason (route/false-premise/model)


def _langfuse_config(question: str) -> dict:
    """Optional tracing: record the graph run in Langfuse through its LangGraph
    connector, so each question is one trace with every node (and the trace's Graph tab shows
    loops). Returns {} when tracing is off, so the graph runs exactly the same."""
    from common.tracing import get_langfuse
    if get_langfuse() is None:
        return {}
    from langfuse.langchain import CallbackHandler
    return {"callbacks": [CallbackHandler()], "run_name": "RAGAgent.answer"}


class RAGAgent:
    def __init__(self):
        self.app = build_agent_graph()

    def answer(self, question: str) -> RAGResult:
        t = time.time()
        st = self.app.invoke({"question": question}, config=_langfuse_config(question))
        st.setdefault("latencies", {})["total"] = time.time() - t
        draft = st.get("draft")
        gate_r = st.get("gate")
        hard = st["final"].reason in {"routed_no_retrieval", "false_premise", "model_abstained"}
        return RAGResult(question, st["final"], st.get("route", ""), st.get("hops", 0),
                         st.get("grade", 0.0), st["latencies"],
                         draft_text=(draft.text if draft else ""),
                         min_support=(gate_r.min_support if gate_r else None),
                         hard_abstain=hard)


def load_components():
    """Build Steps 1-11 (corpus, index, models and components) and set them
    as this module's component names. Returns qa_items for the demo / evaluation."""
    global llm, router, decomposer, retrieve_and_rerank, generator, gate, abstention_policy, online_embedder
    from common.llm_client import llm as _llm
    from common.seed import set_determinism
    from generation.cited import CitedGenerator
    from index.hybrid_index import build_or_load_index
    from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
    from ingest.cleaning import run_clean
    from ingest.contextualize import contextualize_or_load
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa
    from models.aux_models import Qwen3Reranker, load_embedder, load_verifier
    from policy.abstention import AbstentionPolicy
    from retrieval.retrieve import HybridRetriever, RerankerStage, make_retrieve_and_rerank
    from routing.route import QueryDecomposer, QueryRouter
    from verification.gate import ClaimExtractor, VerificationGate

    set_determinism(CFG.SEED)
    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, _ = run_clean(corpus)
    chunks = contextualize_or_load(
        chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP)), corpus)
    vec_store, bm25_index = build_or_load_index(chunks)

    llm = _llm
    online_embedder = load_embedder(CFG.EMBED_MODEL_ONLINE)   # also used by Step 13's answer_relevancy
    retrieve_and_rerank = make_retrieve_and_rerank(
        HybridRetriever(vec_store, bm25_index, online_embedder,
                        {c.id: c for c in chunks}, CFG.RRF_K),
        RerankerStage(Qwen3Reranker(CFG.RERANK_MODEL)))
    router = QueryRouter(llm)
    decomposer = QueryDecomposer(llm, CFG.MAX_HOPS)
    generator = CitedGenerator(llm)
    gate = VerificationGate(load_verifier(llm), ClaimExtractor(llm), CFG.TAU_CLAIM)
    abstention_policy = AbstentionPolicy(CFG.TAU_ABSTAIN)
    return qa_items


if __name__ == "__main__":
    from common.tracing import get_langfuse

    qa_items = load_components()
    _q = qa_items[0]
    if llm.is_up():
        agent = RAGAgent()
        _r = agent.answer(_q.question)
        print(f"Q: {_q.question}")
        print(f"route={_r.route} hops={_r.hops} grade={_r.grade:.2f} status={_r.final.status} "
              f"reason={_r.final.reason}")
        print(f"A: {_r.final.answer[:300]}")
        print(f"latencies(s): { {k: round(v,2) for k,v in _r.latencies.items()} }")
    else:
        agent = None
        print("[agent] Ollama server down; skipping live demo")

    if get_langfuse():
        get_langfuse().flush()
