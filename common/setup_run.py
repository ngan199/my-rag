"""
Step 0, as one entry point:
1. imports + determinism   2. hardware check   3. client to the generator   4. frozen run config

Run from the project root:  python -m common.setup_run
"""
import json
from dataclasses import FrozenInstanceError

from common.config import CFG
from common.device import gpu_report, memory_snapshot
from common.llm_client import llm
from common.seed import set_determinism
from common.tracing import get_langfuse


def run_setup():
    # 1. determinism
    set_determinism(CFG.SEED)
    print(f"[seed] all RNGs seeded with {CFG.SEED}")

    # 2. hardware
    hw = gpu_report()

    # 3. tracing + generator client
    lf = get_langfuse()
    if lf is not None:
        print(f"[tracing] Langfuse at {CFG.LANGFUSE_BASE_URL}  keys valid: {lf.auth_check()}")
    up = llm.is_up()
    print(f"[llm] endpoint={llm.api} model={llm.model} up={up} "
          f"(start it with: OLLAMA_CONTEXT_LENGTH={CFG.GEN_CONTEXT_TOKENS} ollama serve)")
    if up:
        reply = llm.chat("You are a test endpoint.", "Reply with exactly: OK", max_tokens=5)
        ctx = llm.loaded_context()
        print(f"[llm] test reply={reply!r}  loaded context={ctx} tokens")
        assert ctx == CFG.GEN_CONTEXT_TOKENS, (
            f"Ollama loaded the model with {ctx} tokens of context; expected {CFG.GEN_CONTEXT_TOKENS}. "
            f"Restart it with OLLAMA_CONTEXT_LENGTH={CFG.GEN_CONTEXT_TOKENS}, or the 20 passages get cut off.")
        memory_snapshot("generator loaded")
        if lf is not None:
            lf.flush()          # send the test call's trace now, before the script exits
            print(f"[tracing] test call sent: see Tracing at {CFG.LANGFUSE_BASE_URL}")

    # 4. frozen config: printed, and proven read-only
    try:
        CFG.SEED = 0
        raise AssertionError("config is not frozen")
    except FrozenInstanceError:
        pass
    print("[config] frozen (assignment raises FrozenInstanceError)")
    print(json.dumps(CFG.summary(), indent=2))
    return hw, llm


if __name__ == "__main__":
    run_setup()
