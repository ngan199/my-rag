"""
Step 11: abstention policy & structured output.

Abstention is a correct answer, not a failure. The final decision combines:
  (a) router said no_retrieval            -> abstain "routed_no_retrieval"
  (b) generator emitted the abstain token -> abstain "model_abstained"
  (c) verification gate failed / min claim support < TAU_ABSTAIN -> abstain "unsupported_claims"
  otherwise                               -> answered "verified"
The output is a strict schema (FinalAnswer) so evaluation can parse answer-vs-abstain deterministically.

decide() receives false_premise but does not use it, and semantic_entropy is defined but
not called by the pipeline.

Run (from the project root):  python -m policy.abstention
"""
import json
import re
from dataclasses import asdict, dataclass, field

import numpy as np

from generation.cited import CitedAnswer
from verification.gate import GateResult


def semantic_entropy(question: str, gen_fn, n_samples: int = 5) -> float:
    """Cheap uncertainty proxy: sample answers, measure cluster entropy of their wording."""
    samples = []
    for _ in range(n_samples):
        try:
            samples.append(gen_fn(question))
        except Exception:
            pass
    if not samples:
        return 0.0
    from collections import Counter
    norm = [re.sub(r"\W+", " ", s.lower()).strip()[:80] for s in samples]
    counts = Counter(norm)
    probs = np.array(list(counts.values())) / len(norm)
    return float(-(probs * np.log(probs + 1e-12)).sum())


@dataclass
class FinalAnswer:
    status: str               # "answered" | "abstained"
    answer: str
    citations: list[str]
    min_support: float
    reason: str
    trace: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


class AbstentionPolicy:
    def __init__(self, tau_abstain: float):
        self.tau = tau_abstain

    def decide(self, route: str, false_premise: bool, cited: CitedAnswer,
               gate: GateResult | None) -> FinalAnswer:
        if route == "no_retrieval":
            return self._abstain("routed_no_retrieval", gate)
        if cited.abstained:
            return self._abstain("model_abstained", gate)
        if gate is None or not gate.passed or gate.min_support < self.tau:
            return self._abstain("unsupported_claims", gate)
        return FinalAnswer("answered", cited.text, cited.cited_ids,
                           gate.min_support, "verified", {})

    def _abstain(self, reason: str, gate: GateResult | None) -> FinalAnswer:
        ms = gate.min_support if gate else 0.0
        msg = ("I don't have enough supporting evidence in the available sources to answer "
               "this confidently.")
        return FinalAnswer("abstained", msg, [], ms, reason, {})


if __name__ == "__main__":
    from common.config import CFG

    abstention_policy = AbstentionPolicy(CFG.TAU_ABSTAIN)
    print("AbstentionPolicy ready; reasons = "
          "{routed_no_retrieval, false_premise, model_abstained, unsupported_claims, verified}")
