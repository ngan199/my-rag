"""
Step 5: load the local auxiliary models (with a memory budget).

The generator (qwen3:8b) already lives in the Ollama server. This module defines the models
that run in this Python process next to it:
  - Qwen3Reranker  scores (question, chunk) pairs                         -> Step 7
  - Verifier       NLI cross-encoder fact-checker (+ optional MiniCheck)  -> used only if USE_LLM_JUDGE is False
  - JudgeVerifier  the generator LLM as fact-checker                      -> used when USE_LLM_JUDGE is True (default)
  - load_embedder  Qwen3-Embedding, loaded just-in-time for indexing      -> Step 6

Mac specifics:
  - models run on the Apple GPU ("mps")
  - every model loads from CFG.HF_CACHE_DIR (the copies already on disk), never re-downloads
  - budget: the limit is Apple's GPU limit (Metal recommendedMaxWorkingSetSize, 12.71 GB
    on this M1) and "used" = Ollama's model + this process's GPU memory, with 3 GB headroom.

Run (from the project root):  python -m models.aux_models
"""
import gc
import re

import torch

from common.config import CFG
from common.device import get_device, memory_snapshot, server_memory_gb
from common.llm_client import LocalLLM

DEVICE = get_device()
GB = 1024**3


def free(*objs):
    """Release models and give their GPU memory back."""
    for o in objs:
        del o
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


class Qwen3Reranker:
    """Qwen3-Reranker scores a (query, doc) pair by the probability of the 'yes' token."""

    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
              "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
              "\"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(self, name: str, max_len: int = 1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left", cache_dir=CFG.HF_CACHE_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16, cache_dir=CFG.HF_CACHE_DIR).to(DEVICE).eval()
        self.max_len = max_len
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")

    def _fmt(self, query: str, doc: str) -> str:
        return f"{self.PREFIX}<Instruct>: {self.INSTRUCT}\n<Query>: {query}\n<Document>: {doc}{self.SUFFIX}"

    @torch.no_grad()
    def score(self, query: str, docs: list[str], batch_size: int = 16) -> list[float]:
        out: list[float] = []
        for i in range(0, len(docs), batch_size):
            batch = [self._fmt(query, d) for d in docs[i:i + batch_size]]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len).to(self.model.device)
            # logits_to_keep=1: compute word scores only for the
            # last position, the one read below. Same scores (measured max diff 0.000000); without it
            # the full (16 x prompt_len x 151,669) table piled up to ~18 GB on the 16 GB M1
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
            yn = logits[:, [self.no_id, self.yes_id]]
            probs = torch.softmax(yn.float(), dim=-1)[:, 1]
            out.extend(probs.cpu().tolist())
        return out


class Verifier:
    """Faithfulness via a natural-language-inference cross-encoder: does the `context`
    ENTAIL the `claim`? MiniCheck is an optional second opinion if its package is importable
    (it is not installed here, so this is NLI only)."""

    def __init__(self, nli_name: str, minicheck_name: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(nli_name, cache_dir=CFG.HF_CACHE_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            nli_name, cache_dir=CFG.HF_CACHE_DIR).to(DEVICE).eval()
        id2label = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        self.entail_idx = next((i for i, l in id2label.items() if "entail" in l), 1)
        self.minicheck = None
        if minicheck_name:
            try:
                from minicheck.minicheck import MiniCheck  # pyright: ignore[reportMissingImports]  (optional, not installed)
                self.minicheck = MiniCheck(model_name="flan-t5-large", cache_dir=str(CFG.HF_CACHE_DIR))
                print("[verifier] MiniCheck loaded")
            except Exception as e:
                print(f"[verifier] MiniCheck unavailable ({type(e).__name__}); NLI only")

    @torch.no_grad()
    def nli_score(self, claim: str, context: str) -> float:
        # P(context entails claim); premise=context, hypothesis=claim
        enc = self.tok(context, claim, return_tensors="pt", truncation=True,
                       max_length=512).to(self.model.device)
        probs = torch.softmax(self.model(**enc).logits[0].float(), dim=-1)
        return float(probs[self.entail_idx])

    def minicheck_score(self, claim: str, context: str) -> float | None:
        if not self.minicheck:
            return None
        _, probs, _, _ = self.minicheck.score(docs=[context], claims=[claim])
        return float(probs[0])

    def support(self, claim: str, context: str) -> dict:
        n = self.nli_score(claim, context)
        m = self.minicheck_score(claim, context)
        agree = None if m is None else (abs(n - m) < 0.5)
        score = n if m is None else (n + m) / 2.0
        return {"score": score, "nli": n, "minicheck": m, "agree": agree}


JUDGE_PROMPT = (
    "You are a strict fact-checker. Decide whether the CONTEXT supports the CLAIM.\n\n"
    "CONTEXT:\n{context}\n\nCLAIM: {claim}\n\n"
    "Output ONLY a number: 1.0 if the context clearly states or entails the claim, "
    "0.0 if it contradicts or does not mention it, or a value in between."
)


class JudgeVerifier:
    """Faithfulness via the local LLM as judge. Same interface as `Verifier`."""

    def __init__(self, llm: LocalLLM):
        self.llm = llm
        self.minicheck = None

    def _score(self, claim: str, context: str) -> float:
        out = self.llm.chat("You are a strict faithfulness grader.",
                            JUDGE_PROMPT.format(context=context[:6000], claim=claim), max_tokens=8)
        m = re.search(r"[01](?:\.\d+)?", out)
        return min(1.0, float(m.group())) if m else 0.0

    def nli_score(self, claim: str, context: str) -> float:   # alias for the HaluBench eval
        return self._score(claim, context)

    def support(self, claim: str, context: str) -> dict:
        s = self._score(claim, context)
        return {"score": s, "nli": s, "minicheck": None, "agree": None}


def load_verifier(llm: LocalLLM):
    """LLM judge if USE_LLM_JUDGE, else NLI (+ optional MiniCheck)."""
    if CFG.USE_LLM_JUDGE:
        print("[verifier] using the local LLM as faithfulness judge")
        return JudgeVerifier(llm)
    return Verifier(CFG.NLI_MODEL, minicheck_name=CFG.VERIFIER_MODEL if not CFG.SMOKE_TEST else None)


def load_embedder(name: str):
    """Used in Step 6 (indexing) and for query embeddings in retrieval."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, model_kwargs={"dtype": torch.float16}, device=str(DEVICE),
                               cache_folder=str(CFG.HF_CACHE_DIR))


def memory_used_gb() -> float:
    """Ollama's loaded model + this process's GPU memory."""
    kernel = torch.mps.driver_allocated_memory() / GB if torch.backends.mps.is_available() else 0.0
    return round(server_memory_gb() + kernel, 2)


def assert_memory_budget(headroom_gb: float = 3.0) -> None:
    limit_gb = round(torch.mps.recommended_max_memory() / GB, 2)   # Apple's GPU limit for this Mac
    used = memory_used_gb()
    print(f"[mem] used={used}GB / {limit_gb}GB Apple GPU limit (need >= {headroom_gb}GB headroom)")
    assert used <= limit_gb - headroom_gb, f"memory over budget: {used}GB"


if __name__ == "__main__":
    from common.llm_client import llm

    # the generator must be loaded in Ollama for the budget to count it
    assert llm.is_up(), "start the Ollama server first"
    llm.chat("Reply with exactly: OK", "OK?", max_tokens=4)
    memory_snapshot("generator (ollama)")

    reranker = Qwen3Reranker(CFG.RERANK_MODEL)
    memory_snapshot("reranker")

    verifier = load_verifier(llm)
    memory_snapshot("verifier")

    assert_memory_budget()
