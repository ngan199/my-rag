"""
Step 14: validating the verifier itself (HaluBench).

The faithfulness verifier is a model too, so it is tested on HaluBench (answers labelled
PASS = faithful to the passage, FAIL = hallucinated). The verifier scores each whole answer
against its passage (no claim splitting); AUROC measures how well those scores separate
PASS from FAIL, and the ROC curve is saved as figures/verifier_roc.png.

With USE_LLM_JUDGE = True the verifier is the LLM judge (qwen3:8b), reached through its
nli_score alias; the plot label says "NLI" for that reason.

Run (from the project root):  python -m evaluation.verifier_eval
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.config import CFG
from evaluation.evaluate import savefig
from ingest.data_loaders import load_halubench
from models.aux_models import Verifier


def eval_verifier(verifier: Verifier, n: int = 300) -> dict:
    hb = load_halubench()
    if hb is None:
        return {}
    hb = hb.shuffle(seed=CFG.SEED).select(range(min(n, len(hb))))   # mix PASS/FAIL (dataset is grouped)
    scores, labels = [], []
    for ex in hb:
        passage = ex.get("passage") or ex.get("context") or ""
        answer = ex.get("answer") or ex.get("response") or ""
        lab = str(ex.get("label", "")).upper()
        if not passage or not answer:
            continue
        scores.append(verifier.nli_score(answer, passage))
        labels.append(1 if lab.startswith("PASS") else 0)   # PASS = faithful (positive)
    from sklearn.metrics import roc_auc_score, roc_curve
    auroc = float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else float("nan")
    fpr, tpr, thr = roc_curve(labels, scores) if len(set(labels)) > 1 else ([], [], [])
    return {"auroc": round(auroc, 3), "n": len(labels), "fpr": list(fpr),
            "tpr": list(tpr), "thr": list(thr)}


def plot_roc(roc: dict) -> str:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(roc["fpr"], roc["tpr"], "-", label=f"NLI AUROC={roc['auroc']}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("Verifier ROC on HaluBench"); ax.legend()
    return savefig("verifier_roc")


if __name__ == "__main__":
    from common.llm_client import llm
    from common.seed import set_determinism
    from common.tracing import get_langfuse
    from models.aux_models import load_verifier

    set_determinism(CFG.SEED)
    verifier = load_verifier(llm)            # Step 5's verifier: the LLM judge (USE_LLM_JUDGE = True)

    if llm.is_up():
        VERIFIER_EVAL = eval_verifier(verifier, n=60 if CFG.SMOKE_TEST else 300)
        if VERIFIER_EVAL:
            plot_roc(VERIFIER_EVAL)
            print(f"[verifier] AUROC={VERIFIER_EVAL['auroc']} over n={VERIFIER_EVAL['n']} HaluBench items")
            # saved for Step 16 (each step runs as its own script)
            (CFG.OUTPUTS_DIR / "verifier_eval.json").write_text(json.dumps(
                {"auroc": VERIFIER_EVAL["auroc"], "n": VERIFIER_EVAL["n"]}, indent=2))
    else:
        VERIFIER_EVAL = {}
        print("[verifier-eval] Ollama server down; skipping")

    if get_langfuse():
        get_langfuse().flush()
