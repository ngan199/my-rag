"""
Langfuse tracing (optional): every LLM call and pipeline step can be inspected.

Traces go to the self-hosted Langfuse at CFG.LANGFUSE_BASE_URL (local, never the cloud).
Keys come from ~/my-rag/.env. Without keys, or with CFG.TRACING = False, tracing is off and
the pipeline runs exactly the same.
"""
import os
import random
from contextlib import contextmanager

from common.config import CFG

_client = None
_checked = False


def get_langfuse():
    """Return a Langfuse client, or None when tracing is off or keys are missing."""
    global _client, _checked
    if _checked:
        return _client
    _checked = True
    if not CFG.TRACING:
        return None
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        print("[tracing] off: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY missing in .env")
        return None
    from langfuse import Langfuse
    _client = Langfuse(base_url=CFG.LANGFUSE_BASE_URL,      # explicit URL: never falls back to cloud.langfuse.com
                       id_generator=_OsRandomIdGenerator())
    return _client


def _os_random_id_generator_cls():
    from opentelemetry.sdk.trace.id_generator import IdGenerator

    class _Gen(IdGenerator):
        """Trace/span ids from the OS random source. OpenTelemetry's default uses Python's global
        `random`, which set_determinism() seeds with 42, so every run got the SAME trace ids and
        new runs were merged into old traces."""
        _rng = random.SystemRandom()

        def generate_span_id(self) -> int:
            return self._rng.getrandbits(64) or 1

        def generate_trace_id(self) -> int:
            return self._rng.getrandbits(128) or 1

    return _Gen


def _OsRandomIdGenerator():
    return _os_random_id_generator_cls()()


class _NoOp:
    def update(self, **_):
        pass


@contextmanager
def observe(name: str, as_type: str = "span", input=None):
    """Record one pipeline step (e.g. dense search) in Langfuse; does nothing when tracing is off.
    Nested `observe` blocks show up as a tree under the outer one."""
    lf = get_langfuse()
    if lf is None:
        yield _NoOp()
        return
    with lf.start_as_current_observation(name=name, as_type=as_type, input=input) as obs:
        yield obs
