"""
Step 8: query routing & decomposition.

Not every query needs the full agent. An adaptive router labels a query
no_retrieval (chit-chat / unanswerable-by-design), single_hop, or multi_hop, so compute
is spent only where it helps. For multi_hop, a decomposer splits the question into ordered
sub-questions that are retrieved for separately (the basis of the agent loop). A cheap
false-premise detector flags presupposition-failure queries.

Run (from the project root):  python -m routing.route
"""
from common.llm_client import LocalLLM

ROUTER_PROMPT = (
    "Classify the question into exactly one label:\n"
    "- no_retrieval: greetings/opinions or questions no document corpus could answer\n"
    "- single_hop: answerable by finding one fact\n"
    "- multi_hop: needs combining facts from multiple documents\n"
    "Question: {q}\nReply with only the label."
)


class QueryRouter:
    LABELS = {"no_retrieval", "single_hop", "multi_hop"}

    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def route(self, query: str) -> str:
        out = self.llm.chat("You are a precise query classifier.",
                            ROUTER_PROMPT.format(q=query), max_tokens=8).strip().lower()
        for lbl in self.LABELS:
            if lbl in out:
                return lbl
        return "single_hop"


DECOMPOSE_PROMPT = (
    "Break this multi-hop question into 2-3 ordered, self-contained sub-questions, one per "
    "line, no numbering. If it is already simple, return it unchanged.\nQuestion: {q}"
)
FALSE_PREMISE_PROMPT = (
    "Does this question assume a fact that may be false or unverifiable? "
    "Answer yes or no.\nQuestion: {q}"
)


class QueryDecomposer:
    def __init__(self, llm: LocalLLM, max_hops: int = 3):
        self.llm, self.max_hops = llm, max_hops

    def decompose(self, query: str) -> list[str]:
        out = self.llm.chat("You decompose questions for retrieval.",
                            DECOMPOSE_PROMPT.format(q=query), max_tokens=160)
        subs = [ln.strip(" -•\t") for ln in out.splitlines() if ln.strip()]
        return (subs or [query])[: self.max_hops]


def detect_false_premise(query: str, llm: LocalLLM) -> bool:
    return llm.chat("You detect false presuppositions.",
                    FALSE_PREMISE_PROMPT.format(q=query), max_tokens=4).strip().lower().startswith("y")


if __name__ == "__main__":
    from common.config import CFG
    from common.llm_client import llm
    from common.tracing import get_langfuse
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa

    _, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    router = QueryRouter(llm)
    decomposer = QueryDecomposer(llm, CFG.MAX_HOPS)

    if llm.is_up():
        _mh = next((q for q in qa_items if q.qtype == "comparison"), qa_items[0])
        print(f"route('{_mh.question[:60]}...') -> {router.route(_mh.question)}")
        print("decompose ->")
        for s in decomposer.decompose(_mh.question):
            print(f"   • {s}")
    else:
        print("[route] Ollama server down; skipping live demo")

    if get_langfuse():
        get_langfuse().flush()          # send the 2 llm.chat records before the script exits
