"""
Step 17: conclusions & run manifest.

Takeaways:
- Near-zero hallucination = retrieve -> constrain -> verify -> abstain. The 2x2 and the
  risk-coverage curve quantify the trade: pushing hallucination toward zero costs some
  coverage, and tau* is a conscious choice, not an accident.
- Scale is the easy part. ANN latency stays ~flat while disk grows linearly; the correctness
  logic doesn't change at scale, only quantization/sharding do.
- Trust the verifier only after validating it (HaluBench AUROC).

The manifest captures config + metrics + artifact paths so a run is reproducible and auditable.
Corpus / chunks / golden set are rebuilt the same way as Steps 1-4 and 13 (no models);
HEADLINE and the scale results are read from the files Steps 15-16 write.

Run (from the project root):  python -m evaluation.manifest
"""
import json

from common.config import CFG
from common.device import gpu_report
from evaluation.evaluate import FIG_DIR, build_golden_set
from ingest.chunking import StructureAwareChunker, chunk_corpus, load_tokenizer
from ingest.cleaning import run_clean
from ingest.contextualize import contextualize_or_load
from ingest.corpus import CorpusBuilder
from ingest.data_loaders import load_hotpotqa

OUT_DIR = CFG.OUTPUTS_DIR


def _read_json(name: str):
    p = OUT_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def dump_run_manifest() -> dict:
    manifest = {
        "config": CFG.summary(),
        "gpu": GPU,
        "corpus": {"passages": len(corpus), "chunks": len(chunks)},
        "golden": {"n": len(golden),
                   "answerable": sum(i.answerable for i in golden),
                   "unanswerable": sum(not i.answerable for i in golden)},
        "headline": HEADLINE,
        "scale_measured": SCALE_MEASURED,
        "scale_projection_100M": SCALE_COST,
        "figures": [str(p) for p in sorted(FIG_DIR.glob("*.png"))],
    }
    path = OUT_DIR / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] {path}")
    return manifest


if __name__ == "__main__":
    # inputs: rebuilt as Steps 0-4 / 13 do, or read from the files Steps 15-16 wrote
    GPU = gpu_report()
    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, _ = run_clean(corpus)
    chunks = contextualize_or_load(
        chunk_corpus(corpus, StructureAwareChunker(load_tokenizer(), CFG.CHUNK_TOKENS, CFG.CHUNK_OVERLAP)), corpus)
    golden = build_golden_set(qa_items, CFG.N_EVAL_ANSWERABLE, CFG.N_EVAL_UNANSWERABLE)
    HEADLINE = _read_json("headline.json") or {}
    _scale = _read_json("scale_lab.json") or {}
    SCALE_MEASURED, SCALE_COST = _scale.get("measured", []), _scale.get("projection_100M", {})

    MANIFEST = dump_run_manifest()
    print(json.dumps(MANIFEST.get("headline", {}), indent=2))
    print("\nDone.")
