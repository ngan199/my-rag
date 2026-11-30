"""
Step 1 (second half): build the corpus slice.

HotpotQA ships each question bundled with its own 10 paragraphs. CorpusBuilder pools
those paragraphs into ONE library of passages (what the RAG system searches), and keeps
the questions separately as QAItems (the answer key, used only by evaluation).

Gold labels (is_gold_for, gold_titles, gold_sentences) are stored, but the retrieval and
answering steps only read a passage's id, title and text; the labels are read only by
evaluation (passage_recall, golden set).
"""
import hashlib
from dataclasses import dataclass, field


@dataclass
class Passage:
    id: str
    title: str
    text: str
    is_gold_for: list[str] = field(default_factory=list)  # question ids this is gold evidence for


@dataclass
class QAItem:
    qid: str
    question: str
    answer: str
    answerable: bool
    gold_titles: list[str] = field(default_factory=list)
    gold_sentences: list[str] = field(default_factory=list)
    source: str = "hotpotqa"
    qtype: str = ""   # bridge | comparison | unanswerable | false_premise


def _pid(title: str, idx: int) -> str:
    """Stable 12-character id from the title: the same title always gets the same id."""
    return hashlib.md5(f"{title}::{idx}".encode()).hexdigest()[:12]


class CorpusBuilder:
    """Build a passage corpus + QA items from HotpotQA distractor contexts."""

    def build(self, qa, n_passages: int):
        passages: dict[str, Passage] = {}
        qa_items: list[QAItem] = []
        for ex in qa:
            qid = ex["id"]
            gold_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
            gold_sent_ids = ex["supporting_facts"]["sent_id"]
            titles = ex["context"]["title"]
            sents = ex["context"]["sentences"]
            # gold supporting sentences (text) for this question
            gold_sentences = []
            title_to_sents = {t: s for t, s in zip(titles, sents)}
            for gt, sid in zip(ex["supporting_facts"]["title"], gold_sent_ids):
                ss = title_to_sents.get(gt, [])
                if 0 <= sid < len(ss):
                    gold_sentences.append(ss[sid].strip())
            # add every context paragraph as a passage
            for t, ss in zip(titles, sents):
                para = " ".join(s.strip() for s in ss).strip()
                if len(para) < 40:
                    continue
                pid = _pid(t, 0)
                if pid not in passages:                 # same title seen before -> stored once
                    passages[pid] = Passage(id=pid, title=t, text=para)
                if t in gold_titles and qid not in passages[pid].is_gold_for:
                    passages[pid].is_gold_for.append(qid)
            qa_items.append(QAItem(
                qid=qid, question=ex["question"], answer=ex["answer"], answerable=True,
                gold_titles=gold_titles, gold_sentences=gold_sentences,
                source="hotpotqa", qtype=ex.get("type", ""),
            ))
            if len(passages) >= n_passages:
                break
        return list(passages.values()), qa_items


if __name__ == "__main__":
    import pandas as pd

    from common.config import CFG
    from ingest.data_loaders import load_hotpotqa

    hotpot = load_hotpotqa()
    corpus, qa_items = CorpusBuilder().build(hotpot, CFG.SLICE_SIZE)
    print(f"[corpus] passages={len(corpus)}  qa_items={len(qa_items)}  "
          f"gold-bearing passages={sum(1 for p in corpus if p.is_gold_for)}")

    # ---- quick visibility: sizes + a sample question with its gold evidence -----
    tok_lens = [len(p.text.split()) for p in corpus]
    print(pd.Series(tok_lens, name="passage_word_count").describe().round(1).to_string())

    _ex = qa_items[0]
    print("\nSample question:")
    print(f"  Q: {_ex.question}")
    print(f"  A: {_ex.answer}   (type={_ex.qtype})")
    print(f"  gold titles: {_ex.gold_titles}")
    for s in _ex.gold_sentences:
        print(f"   - {s}")
