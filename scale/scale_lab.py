"""
Step 15: scale lab, a real LanceDB index at growing sizes.

The answering logic does not depend on corpus size; this step measures what changes at scale
(disk + ANN latency). For each size it builds a LanceDB table of synthetic (random,
normalized) 1024-d vectors with an ANN index, and measures build time, on-disk size, query
p50/p95 over 50 queries, and recall@10 vs exact brute-force search over 20 queries. The
trend is projected to 100M, with a build cost at $1.90/hour.

Sizes come from CFG.SCALE_SIZES: (100k, 1M) on this Mac. Test tables go to
scratch/scale_<n>; the real index is not touched.

Run (from the project root):  python -m scale.scale_lab
"""
import gc
import json
import time
from pathlib import Path

import lancedb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import CFG
from evaluation.evaluate import savefig

SCRATCH_DIR = CFG.SCRATCH_DIR
SCALE_DIM = 1024


def make_synthetic_vectors(n: int, d: int = SCALE_DIM) -> np.ndarray:
    rng = np.random.default_rng(CFG.SEED)
    v = rng.standard_normal((n, d)).astype("float32")
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    return v


def _dir_gb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1024**3, 3)


class ScaleBench:
    def __init__(self, dim: int = SCALE_DIM):
        self.dim = dim

    @staticmethod
    def _arrow(vecs: np.ndarray):
        """Efficient ingest path for tens of millions of rows (avoids a giant dict list)."""
        import pyarrow as pa
        n, d = vecs.shape
        flat = pa.array(vecs.reshape(-1).astype("float32"))
        vcol = pa.FixedSizeListArray.from_arrays(flat, d)
        return pa.table({"id": pa.array(np.arange(n, dtype="int64")), "vector": vcol})

    def run(self, sizes: list[int]) -> pd.DataFrame:
        rows = []
        for n in sizes:
            n = int(n)
            uri = str(SCRATCH_DIR / f"scale_{n}")
            print(f"[scale] building n={n:,} (dim={self.dim}) ...")
            vecs = make_synthetic_vectors(n, self.dim)
            db = lancedb.connect(uri)
            t0 = time.time()
            tbl = db.create_table("v", data=self._arrow(vecs), mode="overwrite")
            # Build an ANN index so latency/recall are realistic at scale (flat below ~100k).
            if n >= 100_000:
                nsv = 64                         # PQ sub-vectors must divide the dim
                while self.dim % nsv and nsv > 1:
                    nsv //= 2
                try:
                    tbl.create_index(metric="cosine",
                                     num_partitions=int(min(4096, max(256, n ** 0.5))),
                                     num_sub_vectors=nsv)
                except Exception as e:
                    print(f"   (ANN index skipped at n={n}: {e}; using flat search)")
            build_s = time.time() - t0
            rng = np.random.default_rng(0)
            qs = vecs[rng.integers(0, n, size=50)]
            lats = []
            for q in qs:
                t = time.time()
                tbl.search(q).metric("cosine").limit(10).to_list()
                lats.append((time.time() - t) * 1000)
            # recall@10 vs exact brute force on a small query sample
            sample = qs[:20]
            bf = (sample @ vecs.T).argsort(axis=1)[:, -10:]
            ann = [[r["id"] for r in tbl.search(q).metric("cosine").limit(10).to_list()]
                   for q in sample]
            recall = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ann, bf)]))
            rows.append({"n": n, "build_s": round(build_s, 2), "disk_gb": _dir_gb(uri),
                         "p50_ms": round(float(np.percentile(lats, 50)), 2),
                         "p95_ms": round(float(np.percentile(lats, 95)), 2),
                         "recall@10": round(recall, 3)})
            print("  ->", rows[-1])
            del vecs, qs
            gc.collect()
        return pd.DataFrame(rows)


def fit_and_extrapolate(df: pd.DataFrame, target: int = 10_000_000) -> dict:
    n = df["n"].values.astype(float)
    out = {"target": target}
    for col in ["build_s", "disk_gb", "p95_ms"]:
        a, b = np.polyfit(n, df[col].values, 1)      # linear in n
        out[col] = round(float(a * target + b), 2)
    return out


def cost_at_scale(extrap: dict, hourly: float = 1.90) -> dict:
    build_hr = extrap["build_s"] / 3600.0
    return {"projected_disk_gb": extrap["disk_gb"], "projected_p95_ms": extrap["p95_ms"],
            "projected_index_build_hours": round(build_hr, 2),
            "projected_index_build_cost_usd": round(build_hr * hourly, 2)}


if __name__ == "__main__":
    if CFG.RUN_SCALE_LAB:
        SCALE_DF = ScaleBench().run(CFG.SCALE_SIZES)
        SCALE_EXTRAP = fit_and_extrapolate(SCALE_DF, target=100_000_000)   # project beyond, to 100M
        SCALE_COST = cost_at_scale(SCALE_EXTRAP)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, col in zip(axes, ["p95_ms", "disk_gb", "build_s"]):
            ax.plot(SCALE_DF["n"], SCALE_DF[col], "-o", label="measured")
            ax.scatter([1e8], [SCALE_EXTRAP[col]], color="red", label="100M (projected)")
            ax.set_xscale("log"); ax.set_xlabel("n vectors"); ax.set_title(col); ax.legend()
        savefig("scale_lab")
        print("\nMEASURED (up to 10M):\n", SCALE_DF.to_string(index=False))
        print("\nprojection to 100M:", json.dumps(SCALE_COST, indent=2))
        # saved for Steps 16-17 (each step runs as its own script)
        (CFG.OUTPUTS_DIR / "scale_lab.json").write_text(json.dumps(
            {"measured": SCALE_DF.to_dict(orient="records"), "projection_100M": SCALE_COST}, indent=2))
    else:
        SCALE_DF, SCALE_EXTRAP, SCALE_COST = None, {}, {}
        print("[scale] skipped (SMOKE/off)")
