"""
Step 13: evaluation, golden set + 2x2 confusion + risk-coverage curve.

The golden set has an answerable part (100 HotpotQA) and an unanswerable part (94 SQuAD v2
impossible + 6 false-premise). The agent answers all 200; the 2x2 table is
{answerable, unanswerable} x {answered, abstained}. The dangerous cell is unanswerable x answered
(hallucination). Sweeping the abstention threshold tau over min_support gives the risk-coverage
curve, and tau* is the tau with the most coverage while hallucination <= 5%.

Long-run safety:
  - every finished question is saved to outputs/eval_results.jsonl, so a crash or sleep does
    not lose hours of work: a rerun skips questions already done
  - one progress line per question (time, ETA, route, hops, status)

Run (from the project root):  python -m evaluation.evaluate
"""
import json
import random
import re
import time
from dataclasses import asdict, dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import agent.graph as G
from agent.graph import RAGAgent, RAGResult
from common.config import CFG
from index.hybrid_index import embed_texts
from ingest.data_loaders import load_squad_v2
from policy.abstention import FinalAnswer
from retrieval.retrieve import passage_recall

FIG_DIR = CFG.FIGURES_DIR
RESULTS_PATH = CFG.OUTPUTS_DIR / "eval_results.jsonl"      # resumable results


def savefig(name: str) -> str:
    p = FIG_DIR / f"{name}.png"
    plt.savefig(p, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[fig] {p}")
    return str(p)


@dataclass
class EvalItem:
    qid: str
    question: str
    gold_answer: str
    gold_titles: list[str]
    answerable: bool
    source: str


def build_false_premise_set() -> list[EvalItem]:
    qs = [
        "In what year did Albert Einstein win his second Nobel Prize in Physics?",
        "Which Academy Award did the novel Pride and Prejudice win in 1814?",
        "What was the name of the spaceship Marie Curie flew to the Moon?",
        "How many gold medals did William Shakespeare win at the Olympics?",
        "Which programming language did Isaac Newton invent in 1700?",
        "What is the population of the underwater city founded by Nikola Tesla?",
    ]
    return [EvalItem(f"fp_{i}", q, "", [], False, "false_premise") for i, q in enumerate(qs)]


def build_golden_set(qa_items, n_ans: int, n_unans: int) -> list[EvalItem]:
    rng = random.Random(CFG.SEED)
    ans = rng.sample(qa_items, min(n_ans, len(qa_items)))
    items = [EvalItem(q.qid, q.question, q.answer, q.gold_titles, True, "hotpotqa") for q in ans]
    # unanswerable: SQuAD v2 impossible
    try:
        sq = load_squad_v2()
        imp = [r for r in sq if r["answers"]["text"] == [] or len(r["answers"]["text"]) == 0]
        for r in rng.sample(imp, min(max(0, n_unans - 6), len(imp))):
            items.append(EvalItem(r["id"], r["question"], "", [], False, "squad_v2"))
    except Exception as e:
        print(f"[golden] squad_v2 skipped ({e})")
    items += build_false_premise_set()
    rng.shuffle(items)
    return items


_ARTICLES = {"a", "an", "the"}


def normalize_ans(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return " ".join(w for w in s.split() if w not in _ARTICLES)


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_ans(pred).split(), normalize_ans(gold).split()
    if not p or not g:
        return 0.0
    common = 0
    gc = list(g)
    for w in p:
        if w in gc:
            gc.remove(w); common += 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def is_correct(pred: str, gold: str) -> bool:
    if not gold:
        return False
    return normalize_ans(gold) in normalize_ans(pred) or token_f1(pred, gold) >= 0.5


# ---- save / load one result per line (resume after a crash) --------------------------
def _result_to_json(qid: str, r: RAGResult) -> str:
    d = asdict(r)
    d["qid"] = qid
    return json.dumps(d)


def _result_from_dict(d: dict) -> RAGResult:
    d = dict(d)
    d.pop("qid", None)
    d["final"] = FinalAnswer(**d["final"])
    return RAGResult(**d)


def _load_done() -> dict:
    done = {}
    if RESULTS_PATH.exists():
        for ln in RESULTS_PATH.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                done[d["qid"]] = _result_from_dict(d)
    return done


def run_pipeline_over_set(agent: "RAGAgent", items: list[EvalItem]) -> list[RAGResult]:
    done = _load_done()                                               # resume
    if done:
        print(f"[eval] resuming: {len(done)}/{len(items)} already in {RESULTS_PATH.name}", flush=True)
    results, t0, n_new = [], time.time(), 0
    for k, it in enumerate(items):
        if it.qid in done:
            results.append(done[it.qid])
            continue
        t = time.time()
        try:
            r = agent.answer(it.question)
        except Exception as e:
            print(f"   ! item {k} failed: {e}")
            r = RAGResult(it.question, FinalAnswer("abstained", "", [], 0.0, "error"),
                          "", 0, 0.0, {"total": 0.0}, hard_abstain=True)
        results.append(r)
        with RESULTS_PATH.open("a") as f:                             # save right away
            f.write(_result_to_json(it.qid, r) + "\n")
        n_new += 1
        avg = (time.time() - t0) / n_new                              # progress line
        left = len(items) - (k + 1)
        print(f"[{k+1}/{len(items)}] {time.time()-t:.0f}s  ETA {avg*left/3600:.1f}h  "
              f"{it.source:13} route={r.route} hops={r.hops} grade={r.grade:.2f} "
              f"{r.final.status}/{r.final.reason}  | {it.question[:70]}", flush=True)
        if (k + 1) % max(1, len(items) // 10) == 0:
            print(f"   ...{k+1}/{len(items)}", flush=True)
    return results


def confusion_2x2(results: list[RAGResult], items: list[EvalItem]) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)   # rows: ans/unans ; cols: answered/abstained
    for r, it in zip(results, items):
        i = 0 if it.answerable else 1
        j = 0 if r.final.status == "answered" else 1
        cm[i, j] += 1
    return cm


def plot_confusion(cm: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["answered", "abstained"])
    ax.set_yticks([0, 1], ["answerable", "unanswerable"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16)
    ax.set_title("2x2: hallucinations live in (unanswerable, answered)")
    return savefig("confusion_2x2")


def risk_coverage_curve(results, items, taus) -> pd.DataFrame:
    rows = []
    for tau in taus:
        answered = halluc = 0
        for r, it in zip(results, items):
            decide_answer = (not r.hard_abstain and r.min_support is not None
                             and r.min_support >= tau)
            if decide_answer:
                answered += 1
                wrong = (not it.answerable) or (not is_correct(r.draft_text, it.gold_answer))
                halluc += int(wrong)
        rows.append({"tau": tau, "coverage": answered / len(items),
                     "hallucination_rate": (halluc / answered) if answered else 0.0,
                     "answered": answered})
    return pd.DataFrame(rows)


def pick_tau(df: pd.DataFrame, max_halluc: float = 0.05) -> float:
    ok = df[df["hallucination_rate"] <= max_halluc]
    return float(ok.sort_values("coverage", ascending=False).iloc[0]["tau"]) if len(ok) else 1.0


def plot_risk_coverage(df: pd.DataFrame, tau_star: float) -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(df["coverage"], df["hallucination_rate"], "-o", ms=3)
    row = df.iloc[(df["tau"] - tau_star).abs().argmin()]
    ax.scatter([row["coverage"]], [row["hallucination_rate"]], color="red", zorder=5,
               label=f"τ*={tau_star:.2f}")
    ax.set_xlabel("coverage (fraction answered)")
    ax.set_ylabel("hallucination rate (of answered)")
    ax.set_title("Risk–coverage: the price of near-zero hallucination")
    ax.legend()
    return savefig("risk_coverage")


def compute_metrics(results, items) -> dict:
    online_embedder, retrieve_and_rerank = G.online_embedder, G.retrieve_and_rerank
    answered = [(r, it) for r, it in zip(results, items) if r.final.status == "answered"]
    faith = float(np.mean([r.min_support for r, _ in answered if r.min_support is not None])) \
        if answered else float("nan")
    # answer relevancy = cosine(answer, question) via the online embedder
    rel = float("nan")
    if answered:
        qs = [it.question for _, it in answered]
        ans = [r.final.answer for r, _ in answered]
        qv = embed_texts(online_embedder, qs, is_query=True)
        av = embed_texts(online_embedder, ans)
        rel = float(np.mean([float(np.dot(a, b)) for a, b in zip(qv, av)]))
    # answerable accuracy + retrieval recall (re-retrieve for the answerable golden items)
    ans_items = [it for it in items if it.answerable]
    recall = float(np.mean([passage_recall(retrieve_and_rerank(it.question), it.gold_titles)
                            for it in ans_items[:50]])) if ans_items else float("nan")
    correct = [is_correct(r.draft_text, it.gold_answer)
               for r, it in zip(results, items) if it.answerable]
    acc = float(np.mean(correct)) if correct else float("nan")
    return {"faithfulness": round(faith, 3), "answer_relevancy": round(rel, 3),
            "context_recall@k": round(recall, 3), "answerable_accuracy": round(acc, 3)}


if __name__ == "__main__":
    from common.tracing import get_langfuse

    qa_items = G.load_components()
    golden = build_golden_set(qa_items, CFG.N_EVAL_ANSWERABLE, CFG.N_EVAL_UNANSWERABLE)
    print(f"[golden] {len(golden)} items  "
          f"(answerable={sum(i.answerable for i in golden)}, "
          f"unanswerable={sum(not i.answerable for i in golden)})", flush=True)

    agent = RAGAgent() if G.llm.is_up() else None
    if agent is not None:
        EVAL_RESULTS = run_pipeline_over_set(agent, golden)
        CM = confusion_2x2(EVAL_RESULTS, golden)
        TAUS = np.round(np.linspace(0.0, 1.0, 21), 2)
        RC = risk_coverage_curve(EVAL_RESULTS, golden, TAUS)
        TAU_STAR = pick_tau(RC, max_halluc=0.05)
        print("[eval] computing metrics (re-retrieves 50 answerable questions)", flush=True)
        METRICS = compute_metrics(EVAL_RESULTS, golden)
        plot_confusion(CM)
        plot_risk_coverage(RC, TAU_STAR)
        print("\nconfusion (rows ans/unans, cols answered/abstained):\n", CM)
        print(f"\nchosen τ* (halluc<=5%): {TAU_STAR}")
        print("metrics:", json.dumps(METRICS, indent=2))
        _unans_answered = int(CM[1, 0])
        print(f"hallucinations (unanswerable answered): {_unans_answered} / {CM[1].sum()} unanswerable")
        RC.to_csv(CFG.OUTPUTS_DIR / "risk_coverage.csv", index=False)     # keep the sweep table
        # saved for Step 16 (each step runs as its own script)
        (CFG.OUTPUTS_DIR / "eval_summary.json").write_text(json.dumps(
            {"confusion": CM.tolist(), "tau_star": TAU_STAR, "metrics": METRICS}, indent=2))
    else:
        print("[eval] agent unavailable (Ollama server down)")

    if get_langfuse():
        get_langfuse().flush()
