"""
Run configuration: every setting of the pipeline in one frozen dataclass (CFG).

Sizes: 20,000-passage corpus slice, 100 + 100 evaluation questions, 300 HaluBench items.
Models and batch sizes are chosen to fit a MacBook Pro M1 with 16 GB unified memory.
"""
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent      # common/config.py -> project root
CACHE_ROOT = Path.home() / "rag-cache"                      # datasets + models shared across projects
load_dotenv(PROJECT_ROOT / ".env")                          # secrets (Langfuse keys) live in .env, never in code


@dataclass(frozen=True)
class Config:
    # ---- run size -------------------------------------------------------------
    SMOKE_TEST: bool = False           # True = tiny run to catch code errors (sizes below are shrunk)
    SLICE_SIZE: int = 20_000           # corpus passages (20,007 pooled -> 19,987 after dedup)
    N_EVAL_ANSWERABLE: int = 100       # HotpotQA answerable questions
    N_EVAL_UNANSWERABLE: int = 100     # 94 SQuAD v2 impossible + 6 false-premise
    N_HALUBENCH: int = 300             # verifier validation items

    # ---- models ---------------------------------------------------------------
    # Qwen3-8B (4-bit) on Ollama: the largest Qwen3 that fits in 16 GB next to the other models
    GEN_MODEL: str = "qwen3:8b"                     # generator, faithfulness judge and chunk-context writer
    GEN_ENDPOINT: str = "http://localhost:11434"    # Ollama, OpenAI-compatible API under /v1
    GEN_CONTEXT_TOKENS: int = 8192                  # start Ollama with OLLAMA_CONTEXT_LENGTH=8192 (default 4096 cuts the 20 passages)
    LLM_TIMEOUT: float = 120.0                      # seconds per call
    TOKENIZER_MODEL: str = "Qwen/Qwen3-8B"          # chunk tokens are counted with the generator's tokenizer
    # 0.6B embedder and reranker: the larger 4B versions do not fit next to the 8B in 16 GB
    EMBED_MODEL_OFFLINE: str = "Qwen/Qwen3-Embedding-0.6B"
    EMBED_MODEL_ONLINE: str = "Qwen/Qwen3-Embedding-0.6B"
    RERANK_MODEL: str = "Qwen/Qwen3-Reranker-0.6B"
    # measured on the M1: batch 64 -> 3.13 GiB, over budget next to qwen3:8b;
    # 32 -> 2.14 GiB, same vectors, ~50 min for 21,259 chunks
    EMBED_BATCH_SIZE: int = 32
    USE_LLM_JUDGE: bool = True                      # the generator LLM judges faithfulness
    # optional MiniCheck verifier (used only if USE_LLM_JUDGE is False); the 7B version does not fit next to the 8B
    VERIFIER_MODEL: str = "lytang/MiniCheck-Flan-T5-Large"   # optional second verifier, 0.8B
    NLI_MODEL: str = "cross-encoder/nli-deberta-v3-base"     # fallback verifier

    # ---- retrieval and agent ----------------------------------------------------
    CHUNK_TOKENS: int = 256
    CHUNK_OVERLAP: int = 32
    RETRIEVE_K: int = 150              # fused candidates before rerank
    RERANK_TOP_N: int = 20             # passages handed to the generator
    RRF_K: int = 60                    # reciprocal-rank-fusion constant
    MAX_HOPS: int = 3                  # agent corrective-loop cap
    CRAG_OK: float = 0.70              # >= -> evidence sufficient
    CRAG_BAD: float = 0.40             # <  -> abstain without generating
    TAU_CLAIM: float = 0.30            # per-claim support threshold
    TAU_ABSTAIN: float = 0.30          # final abstention threshold
    THINKING_MODE: bool = False        # Qwen3 reasoning traces off (latency)

    # ---- contextual retrieval -------------------------------------------------
    CONTEXTUALIZE_LIMIT: int = 0       # 0 = contextualize ALL chunks (21,259)
    CONTEXTUALIZE_WORKERS: int = 1     # = OLLAMA_NUM_PARALLEL (Ollama default 1)

    # ---- scale lab ------------------------------------------------------------
    RUN_SCALE_LAB: bool = True
    SCALE_SIZES: tuple = (100_000, 1_000_000)   # 10M vectors (~41 GB raw) do not fit in 16 GB memory

    # ---- tracing (optional, for observability) ----------------------------------
    TRACING: bool = True                                   # send every LLM call to Langfuse
    LANGFUSE_BASE_URL: str = "http://localhost:3000"       # self-hosted Langfuse; pinned so traces never go to the cloud

    # ---- misc and paths -------------------------------------------------------
    SEED: int = 42
    DATA_DIR: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    SCRATCH_DIR: Path = field(default_factory=lambda: PROJECT_ROOT / "scratch")
    ARTIFACTS_DIR: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")   # chunks, embeddings, indexes
    OUTPUTS_DIR: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")       # eval results, dashboard
    FIGURES_DIR: Path = field(default_factory=lambda: PROJECT_ROOT / "figures")
    DATASET_CACHE_DIR: Path = field(default_factory=lambda: CACHE_ROOT / "datasets")      # verified full copies
    HF_CACHE_DIR: Path = field(default_factory=lambda: CACHE_ROOT / "huggingface")        # embedder, reranker, MiniCheck

    def __post_init__(self):
        if self.SMOKE_TEST:            # tiny profile for quick code checks
            object.__setattr__(self, "SLICE_SIZE", 200)
            object.__setattr__(self, "N_EVAL_ANSWERABLE", 12)
            object.__setattr__(self, "N_EVAL_UNANSWERABLE", 12)
            object.__setattr__(self, "CONTEXTUALIZE_LIMIT", 100)
            object.__setattr__(self, "RUN_SCALE_LAB", False)
            object.__setattr__(self, "SCALE_SIZES", (1_000, 10_000))

        for d in (self.DATA_DIR, self.SCRATCH_DIR, self.ARTIFACTS_DIR, self.OUTPUTS_DIR,
                  self.FIGURES_DIR, self.DATASET_CACHE_DIR, self.HF_CACHE_DIR):
            d.mkdir(parents=True, exist_ok=True)

        os.environ["HF_HOME"] = str(self.HF_CACHE_DIR)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def summary(self) -> dict:
        """The frozen run config as a plain dict."""
        return {f.name: (str(v) if isinstance(v, Path) else v)
                for f in fields(self) for v in [getattr(self, f.name)]}


CFG = Config()


if __name__ == "__main__":
    import json
    print(json.dumps(CFG.summary(), indent=2))
