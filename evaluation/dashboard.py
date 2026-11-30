"""
Step 16: latency & cost dashboard.

Per-stage latency attribution shows where the agentic budget goes (p50 / p95 / mean per stage,
from the Step 13 run), plotted as figures/stage_latency.png, and every headline number is
consolidated into one card (HEADLINE), saved to outputs/headline.json.

Inputs are read from the files Steps 13-15 write:
  outputs/eval_results.jsonl   per-question results (Step 13)
  outputs/eval_summary.json    METRICS, CM, TAU_STAR (Step 13)
  outputs/verifier_eval.json   VERIFIER_EVAL (Step 14)
  outputs/scale_lab.json       SCALE_COST (Step 15)

Run (from the project root):  python -m evaluation.dashboard
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent.graph import RAGResult
from common.config import CFG
from evaluation.evaluate import RESULTS_PATH, _result_from_dict, savefig


def aggregate_latencies(results: list[RAGResult]) -> pd.DataFrame:
    stages: dict[str, list] = {}
    for r in results:
        for k, v in r.latencies.items():
            stages.setdefault(k, []).append(v)
    rows = [{"stage": k, "p50_s": round(float(np.percentile(v, 50)), 3),
             "p95_s": round(float(np.percentile(v, 95)), 3),
             "mean_s": round(float(np.mean(v)), 3)} for k, v in stages.items()]
    return pd.DataFrame(rows).sort_values("mean_s", ascending=False)


def plot_stage_latency(df: pd.DataFrame) -> str:
    d = df[df["stage"] != "total"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(d["stage"], d["p95_s"])
    ax.set_xlabel("p95 latency (s)"); ax.set_title("Per-stage latency (p95)")
    ax.invert_yaxis()
    return savefig("stage_latency")


def headline_metrics(metrics, cm, tau_star, verifier_eval, scale_cost, lat_df) -> dict:
    out = dict(metrics)
    if cm is not None:
        unans = int(cm[1].sum())
        out["abstention_on_unanswerable"] = round(int(cm[1, 1]) / unans, 3) if unans else None
        out["hallucination_on_unanswerable"] = round(int(cm[1, 0]) / unans, 3) if unans else None
        ans = int(cm[0].sum())
        out["coverage_on_answerable"] = round(int(cm[0, 0]) / ans, 3) if ans else None
    out["tau_star"] = tau_star
    out["verifier_auroc"] = verifier_eval.get("auroc")
    out["scale_projection_100M"] = scale_cost
    if lat_df is not None and len(lat_df):
        tot = lat_df[lat_df["stage"] == "total"]
        out["latency_p95_s"] = float(tot["p95_s"].iloc[0]) if len(tot) else None
    return out


def _read_json(name: str) -> dict:
    p = CFG.OUTPUTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


if __name__ == "__main__":
    # inputs, read from the files Steps 13-15 wrote
    EVAL_RESULTS = ([_result_from_dict(json.loads(ln)) for ln in RESULTS_PATH.read_text().splitlines() if ln.strip()]
                    if RESULTS_PATH.exists() else [])
    _s13 = _read_json("eval_summary.json")
    METRICS, TAU_STAR = _s13.get("metrics", {}), _s13.get("tau_star")
    CM = np.array(_s13["confusion"]) if "confusion" in _s13 else None
    VERIFIER_EVAL = _read_json("verifier_eval.json")
    SCALE_COST = _read_json("scale_lab.json").get("projection_100M", {})

    if EVAL_RESULTS:
        LAT_DF = aggregate_latencies(EVAL_RESULTS)
        plot_stage_latency(LAT_DF)
        print(LAT_DF.to_string(index=False))
        HEADLINE = headline_metrics(METRICS, CM, TAU_STAR, VERIFIER_EVAL, SCALE_COST, LAT_DF)
        print("\nHEADLINE:\n", json.dumps(HEADLINE, indent=2))
        # saved for Step 17 (each step runs as its own script)
        (CFG.OUTPUTS_DIR / "headline.json").write_text(json.dumps(HEADLINE, indent=2))
    else:
        LAT_DF, HEADLINE = None, {}
        print("[dashboard] no Step 13 results; run python -m evaluation.evaluate first")
