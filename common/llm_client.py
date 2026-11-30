"""
Client for the generator server (Step 0).

A warm Ollama server (qwen3:8b) behind its OpenAI-compatible API at :11434/v1.
Keeping the model in a separate server process means the pipeline can be rerun any
number of times without reloading it.
"""
import requests

from common.config import CFG
from common.tracing import get_langfuse


class LocalLLM:
    """Thin client for the local OpenAI-compatible generator server."""

    def __init__(self, endpoint: str, model: str, thinking: bool = False, timeout: float = 120.0):
        self.base = endpoint.rstrip("/")
        self.api = f"{self.base}/v1"
        self.model = model
        self.thinking = thinking
        self.timeout = timeout

    def is_up(self) -> bool:
        try:
            r = requests.get(f"{self.api}/models", timeout=5)
            return r.ok and any(m["id"] == self.model for m in r.json().get("data", []))
        except Exception:
            return False

    def loaded_context(self) -> int | None:
        """Context length the server actually loaded the model with (None if not loaded yet)."""
        try:
            for m in requests.get(f"{self.base}/api/ps", timeout=5).json().get("models", []):
                if m["name"] == self.model:
                    return m.get("context_length")
        except Exception:
            pass
        return None

    def chat(self, system: str, user: str, temperature: float = 0.0,
             max_tokens: int = 512, stop: list[str] | None = None) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            body["stop"] = stop
        if not self.thinking:
            # Qwen3: disable the reasoning trace for latency.
            body["reasoning_effort"] = "none"

        lf = get_langfuse()
        if lf is None:
            return self._post(body)["content"]

        # one Langfuse "generation" per call: prompt, answer, settings, token counts, duration
        with lf.start_as_current_observation(
            name="llm.chat", as_type="generation", model=self.model, input=body["messages"],
            model_parameters={"temperature": temperature, "max_tokens": max_tokens},
        ) as gen:
            try:
                out = self._post(body)
            except Exception as e:
                gen.update(level="ERROR", status_message=repr(e))
                raise
            gen.update(output=out["content"], usage_details=out["usage"])
            return out["content"]

    def _post(self, body: dict) -> dict:
        r = requests.post(f"{self.api}/chat/completions", json=body, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        u = data.get("usage") or {}
        return {"content": data["choices"][0]["message"]["content"],
                "usage": {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)}}

    def batch_chat(self, system: str, users: list[str], **kw) -> list[str]:
        # sequential POSTs
        return [self.chat(system, u, **kw) for u in users]


llm = LocalLLM(CFG.GEN_ENDPOINT, CFG.GEN_MODEL, thinking=CFG.THINKING_MODE, timeout=CFG.LLM_TIMEOUT)
