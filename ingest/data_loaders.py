"""
Step 1 (first half): load the datasets.

- HotpotQA distractor, validation: the knowledge base (its context paragraphs) and the answerable questions
- SQuAD v2, validation: the source of "impossible" (unanswerable) questions
- HaluBench, test: labelled faithful/hallucinated answers for validating the verifier
- FRAMES: a loader is provided but not used by the pipeline

All of them read from ~/rag-cache/datasets (CFG.DATASET_CACHE_DIR), so nothing is re-downloaded.
"""
from datasets import load_dataset

from common.config import CFG

DS_CACHE = str(CFG.DATASET_CACHE_DIR)


def load_hotpotqa(split: str = "validation"):
    # datasets 3.x+ requires the namespaced repo id 'hotpotqa/hotpot_qa'
    return load_dataset("hotpotqa/hotpot_qa", "distractor", split=split, cache_dir=DS_CACHE)


def load_squad_v2(split: str = "validation"):
    return load_dataset("rajpurkar/squad_v2", split=split, cache_dir=DS_CACHE)


def load_frames():
    try:
        return load_dataset("google/frames-benchmark", split="test", cache_dir=DS_CACHE)
    except Exception as e:
        print(f"[frames] skipped ({e})")
        return None


def load_halubench():
    try:
        return load_dataset("PatronusAI/HaluBench", split="test", cache_dir=DS_CACHE)
    except Exception as e:
        print(f"[halubench] skipped ({e})")
        return None


if __name__ == "__main__":
    hotpot = load_hotpotqa()
    print(f"[data] hotpotqa(validation) = {len(hotpot)} questions")      # expected: 7405

    squad = load_squad_v2()
    impossible = sum(1 for r in squad if len(r["answers"]["text"]) == 0)
    print(f"[data] squad_v2(validation) = {len(squad)} questions, {impossible} impossible")

    halu = load_halubench()
    if halu is not None:
        print(f"[data] halubench(test) = {len(halu)} items")
