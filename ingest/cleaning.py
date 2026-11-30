"""
Step 2: parse / normalize / dedup.

1. normalize_text: Unicode NFKC, drop soft hyphens, collapse spaces, so BM25 tokenization is stable
2. quality_filter: drop passages under 8 words or with no letters
3. Deduper:        drop near-duplicate passages with MinHash LSH (Jaccard over word sets, threshold 0.9),
                   so copied passages don't crowd the top-k results
"""
import re
import unicodedata

from datasketch import MinHash, MinHashLSH

from ingest.corpus import Passage


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\xad", "")             # soft hyphen (invisible)
    s = re.sub(r"[ \t\xa0]+", " ", s)     # collapse spaces, tabs, non-breaking spaces
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


class Deduper:
    """Drop near-duplicate passages via MinHash LSH over word shingles."""

    def __init__(self, threshold: float = 0.9, num_perm: int = 64):
        self.threshold = threshold
        self.num_perm = num_perm

    def _mh(self, text: str) -> MinHash:
        # scheme="legacy": datasketch 2.0 changed the default to "affine32", which drops 27 instead
        # of 19 near-duplicates here; "legacy" is datasketch 1.x behaviour and keeps 19,987 passages.
        m = MinHash(num_perm=self.num_perm, scheme="legacy")
        for tok in set(text.lower().split()):
            m.update(tok.encode())
        return m

    def fit_transform(self, passages: list[Passage]):
        lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        kept, dropped = [], 0
        for p in passages:
            m = self._mh(p.text)
            if lsh.query(m):          # a near-duplicate already kept
                dropped += 1
                continue
            lsh.insert(p.id, m)
            kept.append(p)
        return kept, {"kept": len(kept), "dropped_near_dup": dropped}


def quality_filter(p: Passage, min_words: int = 8) -> bool:
    return len(p.text.split()) >= min_words and any(c.isalpha() for c in p.text)


def run_clean(passages: list[Passage]):
    n0 = len(passages)
    for p in passages:
        p.text = normalize_text(p.text)
    filtered = [p for p in passages if quality_filter(p)]
    deduped, stats = Deduper(threshold=0.9).fit_transform(filtered)
    stats.update({"input": n0, "after_quality": len(filtered), "after_dedup": len(deduped)})
    return deduped, stats


if __name__ == "__main__":
    import json

    from common.config import CFG
    from ingest.corpus import CorpusBuilder
    from ingest.data_loaders import load_hotpotqa

    corpus, qa_items = CorpusBuilder().build(load_hotpotqa(), CFG.SLICE_SIZE)
    corpus, clean_stats = run_clean(corpus)
    print(json.dumps(clean_stats, indent=2))
