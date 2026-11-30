# Near-Zero-Hallucination RAG on a MacBook

A retrieval-augmented generation (RAG) pipeline that answers questions from a document
collection **only when the documents support the answer**, and refuses otherwise.
Everything runs locally on a **MacBook Pro M1 with 16 GB** of memory: no cloud API, no
external GPU.

The pipeline is built in 18 steps, from loading the data to a full evaluation and a run
manifest. Each step is a Python module you can run on its own. Every output shown below is
real output from runs on this Mac.

## Project overview

All numbers below come from the evaluation in Step 13: 100 answerable and 100 unanswerable
questions, run on the M1 16 GB.

### 1. Why the pipeline works: the defences

A question passes through these defences in order. Each one stops some of what the previous
one missed.

| # | Defence (step) | What it does | Measured effect |
|---|---|---|---|
| 1 | **Hybrid retrieval + reranking** (6, 7) | Finds evidence by meaning and by keywords, then reranks it | The right passages were in the top 20 for **95%** of answerable questions |
| 2 | **Router** (8) | Refuses questions that no document could answer, before searching | Stopped **29** unanswerable questions; lost only 1 answerable |
| 3 | **Evidence grader + re-retrieval** (12) | Grades the evidence and searches again when it is weak | **14** answerable questions were answered only after searching again |
| 4 | **Cited generation with an abstain option** (9) | The model may use only the passages, must cite them, and can say "not enough evidence" | Refused **63** unanswerable questions |
| 5 | **Verification gate** (10) | Splits the draft into claims and checks each claim against its cited passages | Blocked **6** more unanswerable questions |
| 6 | **Abstention policy** (11) | Answers only when every check passes | Final decision |

**Result on unanswerable questions:** 29 + 63 + 6 = **98 of 100 refused**, so only **2**
hallucinations (rate 0.02). Every answer that got through was fully supported by its cited
passages (faithfulness 1.0).

### 2. The limitation of each defence, and its solution

| Defence | Limitation (measured) | Cause | Solution | How to prove it on this Mac |
|---|---|---|---|---|
| Retrieval | About **64 s** per retrieval, and up to 4 retrievals per question (258 s) | 0.6B reranker scoring 150 candidates on the M1; the 4B reranker does not fit next to the generator | Qwen3-Reranker-4B with batched scoring on a GPU server | Rerank the same questions with 0.6B vs 4B, with only the reranker loaded, and compare recall |
| Contextual chunks (4) | **33 h** for 21,259 chunks | Ollama on the Mac answers one request at a time | A GPU server that handles many requests at once | Speed only, so no proof needed |
| Verification gate | Blocked **48 answerable** questions, although 72% of drafts were correct, so coverage is only **0.44** | The 8B judge scores only 0 or 1 (AUROC 0.569) and is the generator itself | A bigger, separate judge model | Run the HaluBench test with `qwen3:4b`, `8b` and `14b` (14b fits when loaded alone) and check whether AUROC rises with size |
| Generator | Refused **7** answerable questions wrongly | 8B model | A bigger generator (14B-32B) | Answer a small set with `qwen3:8b` vs `14b` |
| Scale (15) | Only up to **1M** vectors measured | 10M vectors need about 41 GB of memory | A machine with 128 GB of memory | Search time from 100k to 1M already measured: 9.4 -> 13.2 ms |

### 3. Conclusion

- **The hallucination wall works on a laptop:** 98 of 100 unanswerable questions were refused.
- **The weak point is coverage, not safety:** the small judge blocks too many correct answers.
- **Every limitation comes from model size or speed, not from the design.** The same design
  is expected to run on bigger hardware with bigger models.
- **The tests in the last column decide how strongly this can be claimed.** They have not been
  run yet, so scaling to production is expected, not proven.

## Table of Contents

- [The idea: near-zero, not zero](#the-idea-near-zero-not-zero)
- [Hardware and stack](#hardware-and-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Step 0 · Setup check and run configuration](#step-0--setup-check-and-run-configuration)
- [Step 1 · Getting the data](#step-1--getting-the-data)
- [Step 2 · Cleaning the corpus](#step-2--cleaning-the-corpus)
- [Step 3 · Chunking](#step-3--chunking)
- [Step 4 · Contextual retrieval](#step-4--contextual-retrieval)
- [Step 5 · Loading the retrieval models](#step-5--loading-the-retrieval-models)
- [Step 6 · Building the hybrid index](#step-6--building-the-hybrid-index)
- [Step 7 · Retrieval: fusion and reranking](#step-7--retrieval-fusion-and-reranking)
- [Step 8 · Routing and decomposition](#step-8--routing-and-decomposition)
- [Step 9 · Cited generation](#step-9--cited-generation)
- [Step 10 · The verification gate](#step-10--the-verification-gate)
- [Step 11 · Knowing when to abstain](#step-11--knowing-when-to-abstain)
- [Step 12 · The agent](#step-12--the-agent)
- [Step 13 · Does it work? Evaluation](#step-13--does-it-work-evaluation)
- [Step 14 · Is the judge any good?](#step-14--is-the-judge-any-good)
- [Step 15 · Scale lab](#step-15--scale-lab)
- [Step 16 · Where the time goes](#step-16--where-the-time-goes)
- [Step 17 · Run manifest and conclusions](#step-17--run-manifest-and-conclusions)
- [Design notes](#design-notes)
- [Tracing with Langfuse (optional)](#tracing-with-langfuse-optional)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## The idea: near-zero, not zero

A language model will sometimes state things that are not true. No single trick removes
that, so this pipeline stacks four defences, each catching what the previous one missed:

```
retrieve  ->  constrain  ->  verify  ->  abstain
```

1. **Retrieve** the right evidence (hybrid search + reranking), so the model is not
   guessing from memory.
2. **Constrain** the generator: it may only use the retrieved passages and must cite a
   passage id for every claim.
3. **Verify** the draft: split it into small factual claims and check each claim against
   the cited passages.
4. **Abstain** when evidence is weak or a claim is unsupported. A refusal is treated as a
   correct outcome, not a failure.

The goal is "near-zero" hallucination on questions that *cannot* be answered from the
documents, while still answering as many answerable questions as possible. Steps 13-14
measure exactly that trade-off.

---

## Hardware and stack

| Part | Choice |
|---|---|
| Machine | MacBook Pro M1, 16 GB unified memory (CPU, GPU and Ollama share it) |
| Python | 3.12, in a virtual environment (`venv/`) |
| Generator, grader, judge | `qwen3:8b` served by **Ollama** (OpenAI-compatible API on `localhost:11434`) |
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` (1024-dimensional vectors) on the Apple GPU (MPS) |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` on MPS |
| Dense index | **LanceDB** |
| Sparse index | **bm25s** |
| Agent loop | **LangGraph** |
| Data | HotpotQA (corpus + answerable questions), SQuAD v2 (unanswerable questions), HaluBench (verifier test) |
| Tracing (optional) | **Langfuse**, self-hosted in Docker on `localhost:3000` |

Main settings live in `common/config.py`:

| Setting | Value | Meaning |
|---|---|---|
| `SLICE_SIZE` | 20,000 | passages pooled from HotpotQA |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP` | 256 / 32 | chunk size and overlap, in generator tokens |
| `RETRIEVE_K` | 150 | candidates after fusion, before reranking |
| `RERANK_TOP_N` | 20 | passages handed to the generator |
| `RRF_K` | 60 | reciprocal rank fusion constant |
| `MAX_HOPS` | 3 | maximum corrective re-retrievals per question |
| `CRAG_OK` / `CRAG_BAD` | 0.70 / 0.40 | evidence grade thresholds |
| `TAU_CLAIM` / `TAU_ABSTAIN` | 0.30 / 0.30 | claim support and final abstention thresholds |
| `N_EVAL_ANSWERABLE` / `N_EVAL_UNANSWERABLE` | 100 / 100 | evaluation questions |
| `N_HALUBENCH` | 300 | verifier test items |
| `SCALE_SIZES` | 100,000 and 1,000,000 | scale lab sizes |
| `EMBED_BATCH_SIZE` | 32 | embedding batch, sized for 16 GB |
| `USE_LLM_JUDGE` | True | the generator LLM is the faithfulness judge |
| `SEED` | 42 | fixes every random choice, so runs are repeatable |

---

## Project structure

```
abstain-rag/
├── common/          # Step 0: config, seeding, device probes, LLM client, tracing
│   ├── config.py        run configuration (all settings above)
│   ├── seed.py          set_determinism: seeds Python, NumPy, PyTorch (CPU + MPS)
│   ├── device.py        chip / memory report, Ollama and MPS memory probes
│   ├── llm_client.py    LocalLLM: chat client for the Ollama server
│   ├── tracing.py       optional Langfuse tracing (observe() helper)
│   └── setup_run.py     Step 0 entry point
├── ingest/          # Steps 1-4
│   ├── data_loaders.py  HotpotQA, SQuAD v2, HaluBench, FRAMES loaders
│   ├── corpus.py        CorpusBuilder: pools HotpotQA paragraphs into one corpus
│   ├── cleaning.py      normalize, quality filter, MinHash near-duplicate removal
│   ├── chunking.py      structure-aware sentence chunking
│   └── contextualize.py one context sentence per chunk, written by the LLM
├── models/          # Step 5
│   └── aux_models.py    reranker, verifiers, embedder loader, memory budget
├── index/           # Step 6
│   └── hybrid_index.py  LanceDB dense + bm25s sparse index
├── retrieval/       # Step 7
│   └── retrieve.py      hybrid retrieval, RRF, reranking, passage recall
├── routing/         # Step 8
│   └── route.py         router, decomposer, false-premise detector
├── generation/      # Step 9
│   └── cited.py         cited generator with an abstain token
├── verification/    # Step 10
│   └── gate.py          atomic-claim verification gate
├── policy/          # Step 11
│   └── abstention.py    abstention policy and the FinalAnswer schema
├── agent/           # Step 12
│   └── graph.py         LangGraph agent and load_components()
├── evaluation/      # Steps 13, 14, 16, 17
│   ├── evaluate.py      golden set, 2x2 table, risk-coverage, metrics
│   ├── verifier_eval.py HaluBench AUROC
│   ├── dashboard.py     per-stage latency and headline card
│   └── manifest.py      run manifest
├── scale/           # Step 15
│   └── scale_lab.py     LanceDB index at 100k and 1M vectors
├── docs/images/     # charts shown in this README
├── requirements.txt
└── LICENSE
```

Folders created at run time (ignored by git):

| Folder | Contents |
|---|---|
| `artifacts/` | contextualized chunks, LanceDB index, BM25 index |
| `outputs/` | logs, evaluation results, summaries, run manifest |
| `figures/` | charts |
| `scratch/` | scale-lab test tables, personal test scripts |
| `~/rag-cache/` | datasets and Hugging Face models, shared outside the project |

---

## Setup

You need two terminals:

- **Terminal 1:** the Ollama server (keeps running)
- **Terminal 2:** the project folder `~/abstain-rag` with the virtual environment activated

### 1. Python environment (Terminal 2)

```bash
cd ~/abstain-rag
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Ollama and the generator model

Install the Ollama app, then download the model once:

```bash
ollama pull qwen3:8b
```

Start the server in **Terminal 1** with these settings (quit the Ollama menu-bar app
first, otherwise the port is already in use):

```bash
LLAMA_ARG_CACHE_RAM=0 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=1 \
  /Applications/Ollama.app/Contents/Resources/ollama serve
```

| Variable | Why |
|---|---|
| `OLLAMA_CONTEXT_LENGTH=8192` | the generator reads 20 passages; the default 4096 tokens would cut them |
| `OLLAMA_NUM_PARALLEL=1` | one request at a time, which keeps memory predictable |
| `LLAMA_ARG_CACHE_RAM=0` | turns off the server's prompt cache, which otherwise grows to several GB over a long run |

To run it in the background with a log file instead:

```bash
(LLAMA_ARG_CACHE_RAM=0 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=1 \
  nohup /Applications/Ollama.app/Contents/Resources/ollama serve \
  > ~/abstain-rag/outputs/ollama_server.log 2>&1 &)
```

Check it is up: `curl -s localhost:11434/api/version` prints a version number.

### 3. Datasets and models

Nothing to download by hand. On first use:

- datasets are downloaded to `~/rag-cache/datasets`
- the embedding model and reranker are downloaded to `~/rag-cache/huggingface`

Later runs read from these caches.

### 4. `.env` (optional, for tracing)

Create `~/abstain-rag/.env` only if you use Langfuse (see
[Tracing with Langfuse](#tracing-with-langfuse-optional)):

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

Without this file, tracing is off and the pipeline runs exactly the same. Never commit it
(it is in `.gitignore`).

### 5. Long runs

Some steps run for hours. Keep the Mac awake with `caffeinate`, and pause automatic
macOS updates during long runs:

```bash
caffeinate -i python -m evaluation.evaluate
```

---

## Running the pipeline

All commands run in **Terminal 2**, from `~/abstain-rag`, with the venv active. Each step reads
what earlier steps saved to disk, so steps can be run one at a time and re-run safely.
Expensive results (contextualized chunks, indexes, evaluation results) are cached, so a
re-run skips work already done.

Times were measured on the M1 16 GB, with datasets and models already cached; "not
measured" means no timing was recorded for that step.

| Step | Command | Measured time |
|---|---|---|
| 0 | `python -m common.setup_run` | 8 s |
| 1 | `python -m ingest.data_loaders`, `python -m ingest.corpus` | 11 s + 4 s |
| 2 | `python -m ingest.cleaning` | 15 s |
| 3 | `python -m ingest.chunking` | 26 s |
| 4 | `python -m ingest.contextualize` | **about 5.5 s per chunk, about 33 hours** for 21,259 chunks (resumable) |
| 5 | `python -m models.aux_models` | 9 s |
| 6 | `python -m index.hybrid_index` | **3,133 s (about 52 min)** of embedding |
| 7 | `python -m retrieval.retrieve` | reranking about 38 s per question |
| 8 | `python -m routing.route` | 7 s |
| 9 | `python -m generation.cited` | generation about 38 s per answer |
| 10 | `python -m verification.gate` | not measured |
| 11 | `python -m policy.abstention` | 1 s |
| 12 | `python -m agent.graph` | 88-101 s per question; 274 s with 3 refine loops |
| 13 | `python -m evaluation.evaluate` | **about 7.5 hours** for 200 questions (resumable) |
| 14 | `python -m evaluation.verifier_eval` | not measured |
| 15 | `python -m scale.scale_lab` | about 2.5 min |
| 16 | `python -m evaluation.dashboard` | not measured |
| 17 | `python -m evaluation.manifest` | 32 s |

---

## Step 0 · Setup check and run configuration

Before anything heavy runs, the setup step makes sure the machine and the model server are
ready, and freezes the settings for the run. It seeds every random number generator, so a
rerun picks the same corpus slice, the same evaluation questions and the same model init:

```python
def set_determinism(seed: int) -> None:
    random.seed(seed)                       # Python's random (question sampling, shuffles)
    np.random.seed(seed)                    # NumPy (clustering, synthetic vectors)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)                 # PyTorch on CPU
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)         # PyTorch on the Apple GPU
```

The generator lives in a separate Ollama server, so the pipeline can be rerun any number of
times without reloading the 8B model. The client is a thin wrapper around Ollama's
OpenAI-compatible API, with Qwen3's reasoning trace turned off for speed:

```python
class LocalLLM:
    def chat(self, system: str, user: str, temperature: float = 0.0,
             max_tokens: int = 512, stop: list[str] | None = None) -> str:
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "temperature": temperature, "max_tokens": max_tokens}
        if not self.thinking:
            body["reasoning_effort"] = "none"       # Qwen3: no reasoning trace
        return self._post(body)["content"]          # (stop words and Langfuse tracing left out here)
```

`python -m common.setup_run` reports the hardware, sends a test message, checks that Ollama
loaded the model with the full 8192-token context, and proves the config is read-only:

```bash
#### OUTPUT ###
[seed] all RNGs seeded with 42
{
  "chip": "Apple M1",
  "total_gb": 16.0,
  "free_pct": 54.0,
  "gpu_backend": "mps",
  "torch": "2.15.0"
}
[tracing] off: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY missing in .env
[llm] endpoint=http://localhost:11434/v1 model=qwen3:8b up=True (start it with: OLLAMA_CONTEXT_LENGTH=8192 ollama serve)
[llm] test reply='OK'  loaded context=8192 tokens
[mem] generator loaded       ollama=5.77GB  kernel=0.0GB  free=19.0%
[config] frozen (assignment raises FrozenInstanceError)
{
  "SMOKE_TEST": false,
  "SLICE_SIZE": 20000,
  ...
  "SEED": 42,
  ...
}
```

The generator alone takes 5.77 GB of the 16 GB, which is why every other model in this
project is small.

---

## Step 1 · Getting the data

Three datasets play three different roles:

| Dataset | Role |
|---|---|
| HotpotQA (distractor, validation) | the **knowledge base** (its Wikipedia paragraphs) and the **answerable** questions |
| SQuAD v2 (validation) | **unanswerable** questions ("impossible" ones with no answer) |
| HaluBench (test) | faithful / hallucinated answers with labels, to **test the verifier** (Step 14) |

```bash
#### OUTPUT ###
[data] hotpotqa(validation) = 7405 questions
[data] squad_v2(validation) = 11873 questions, 5945 impossible
[data] halubench(test) = 14900 items
```

HotpotQA ships every question bundled with its own 10 paragraphs. `CorpusBuilder` pools all
those paragraphs into **one library** of passages, which is what the RAG system searches,
and keeps the questions separately as an answer key:

```python
for t, ss in zip(titles, sents):
    para = " ".join(s.strip() for s in ss).strip()
    if len(para) < 40:
        continue
    pid = _pid(t, 0)
    if pid not in passages:                 # same title seen before -> stored once
        passages[pid] = Passage(id=pid, title=t, text=para)
    if t in gold_titles and qid not in passages[pid].is_gold_for:
        passages[pid].is_gold_for.append(qid)
```

```bash
#### OUTPUT ###
[corpus] passages=20007  qa_items=2073  gold-bearing passages=4072
count    20007.0
mean        89.2
std         53.4
min          7.0
25%         54.0
50%         80.0
75%        113.0
max       1378.0

Sample question:
  Q: Were Scott Derrickson and Ed Wood of the same nationality?
  A: yes   (type=comparison)
  gold titles: ['Scott Derrickson', 'Ed Wood']
   - Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.
   - Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, actor, writer, producer, and director.
```

20,007 passages from 2,073 questions, most of them 54-113 words. The sample question is the
running example used through the rest of this README. The gold titles and sentences are
**evaluation-only labels**: retrieval and answering never read them.

---

## Step 2 · Cleaning the corpus

Keyword search is sensitive to invisible characters, and duplicated passages crowd the top
results. Cleaning does three things:

```python
def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\xad", "")             # soft hyphen (invisible)
    s = re.sub(r"[ \t\xa0]+", " ", s)     # collapse spaces, tabs, non-breaking spaces
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def quality_filter(p: Passage, min_words: int = 8) -> bool:
    return len(p.text.split()) >= min_words and any(c.isalpha() for c in p.text)
```

Near-duplicates are found with MinHash LSH: each passage becomes a set of words, and two
passages whose sets overlap 90% or more (Jaccard similarity) count as duplicates:

```python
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
```

```bash
#### OUTPUT ###
{
  "kept": 19987,
  "dropped_near_dup": 19,
  "input": 20007,
  "after_quality": 20006,
  "after_dedup": 19987
}
```

One passage failed the quality filter and 19 were near-duplicates, leaving **19,987
passages**.

---

## Step 3 · Chunking

Passages are cut into chunks small enough to search and to fit in the prompt, without ever
splitting a sentence. Whole sentences are packed up to 256 tokens, counted with the
generator's own tokenizer, and the last sentence of each chunk is carried into the next one
so a fact on a boundary is not lost:

```python
def chunk(self, passage: Passage) -> list[Chunk]:
    sents = split_sentences(passage.text) or [passage.text]
    chunks, cur, cur_tok, n = [], [], 0, 0
    for s in sents:
        st = self._ntok(s)
        if cur and cur_tok + st > self.target:
            chunks.append(self._make(passage, cur, n)); n += 1
            # overlap: carry the trailing sentence into the next chunk
            cur, cur_tok = ([cur[-1]], self._ntok(cur[-1])) if self.overlap else ([], 0)
        cur.append(s); cur_tok += st
    if cur:
        chunks.append(self._make(passage, cur, n))
    return chunks
```

Each chunk id is a hash of its text (md5), so ids stay the same across runs.

```bash
#### OUTPUT ###
[chunk] 19987 passages -> 21259 chunks  (tokens: mean=125 p95=236)
```

Most passages fit in one chunk; the longer ones are split, giving **21,259 chunks** with a
mean of 125 tokens.

---

## Step 4 · Contextual retrieval

A chunk like "revenue grew 3% that quarter" is hard to find on its own, because it does not
say whose revenue or which quarter. So for every chunk, `qwen3:8b` reads the chunk and its
source passage and writes one sentence that situates it:

```python
CONTEXTUALIZE_PROMPT = (
    "Here is a document titled '{title}':\n<document>\n{doc}\n</document>\n\n"
    "Here is a chunk from it:\n<chunk>\n{chunk}\n</chunk>\n\n"
    "Give a short, single-sentence context (<=25 words) that situates this chunk within "
    "the document so it can be retrieved on its own. Answer with the sentence only."
)
```

The sentence is prepended to the text used for **indexing** (`Chunk.index_text`); the
generator later reads the plain chunk text. A real chunk from the index:

```bash
#### OUTPUT ###
id: 5e264314185c | title: Scott Derrickson | tokens: 84
context: The chunk provides a concise overview of Scott Derrickson's career, highlighting his roles and notable works.
text: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer. He lives in Los Angeles, California. ...
```

This is the longest step: one LLM call per chunk, about 5.5 s each, about 33 hours for
21,259 chunks. Every finished chunk is appended to a progress file right away, so the run
can be stopped and resumed:

```python
with lock:
    if ctx and out_file:            # record only successes, so failures are retried later
        out_file.write(json.dumps({"id": c.id, "ctx": ctx}) + "\n")
        out_file.flush()
```

```bash
(nohup caffeinate -i python -u -m ingest.contextualize > outputs/contextualize.log 2>&1 &)
```

```bash
#### OUTPUT ###
[ctx] 21222/21259 done  5.53s/chunk  ETA 0.1h  failed 0
[ctx] 21259/21259 done  5.52s/chunk  ETA 0.0h  failed 0
[ctx] failed calls this run: 0 | chunks without context: 0
[ctx] saved chunks_ctx_21259.pkl
```

All 21,259 chunks got a context sentence, with no failed calls.

---

## Step 5 · Loading the retrieval models

The generator already lives in Ollama. Two more models run in this Python process next to
it, on the Apple GPU:

- **Qwen3-Reranker-0.6B** scores a (question, chunk) pair by the probability of the word
  "yes" after the prompt "does this document meet the query?"
- **The faithfulness verifier**: with `USE_LLM_JUDGE = True`, `qwen3:8b` itself is the
  judge (an NLI cross-encoder is used instead if it is set to False)

```python
@torch.no_grad()
def score(self, query: str, docs: list[str], batch_size: int = 16) -> list[float]:
    out: list[float] = []
    for i in range(0, len(docs), batch_size):
        batch = [self._fmt(query, d) for d in docs[i:i + batch_size]]
        enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_len).to(self.model.device)
        logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
        yn = logits[:, [self.no_id, self.yes_id]]
        probs = torch.softmax(yn.float(), dim=-1)[:, 1]
        out.extend(probs.cpu().tolist())
    return out
```

`logits_to_keep=1` asks the model for the scores of the last position only, the one that is
read. Without it, the full table of word scores for every position piled up to about 18 GB
on this 16 GB Mac; with it, the scores are identical and memory stays at about 1-2 GB.

The judge's prompt:

```python
JUDGE_PROMPT = (
    "You are a strict fact-checker. Decide whether the CONTEXT supports the CLAIM.\n\n"
    "CONTEXT:\n{context}\n\nCLAIM: {claim}\n\n"
    "Output ONLY a number: 1.0 if the context clearly states or entails the claim, "
    "0.0 if it contradicts or does not mention it, or a value in between."
)
```

The step ends with a memory budget check against Apple's GPU limit for this Mac, keeping
3 GB of headroom:

```bash
#### OUTPUT ###
[mem] generator (ollama)     ollama=5.77GB  kernel=0.0GB  free=27.0%
[mem] reranker               ollama=5.77GB  kernel=1.12GB  free=21.0%
[verifier] using the local LLM as faithfulness judge
[mem] verifier               ollama=5.77GB  kernel=1.12GB  free=21.0%
[mem] used=6.9GB / 11.84GB Apple GPU limit (need >= 3.0GB headroom)
```

6.9 GB used of an 11.84 GB limit. The LLM judge costs no extra memory, because it reuses the
generator already loaded in Ollama.

---

## Step 6 · Building the hybrid index

Two kinds of search, because each one misses what the other catches:

- **dense** (embeddings) catches paraphrase: "who made the film" ~ "directed by"
- **sparse** (BM25) catches exact tokens: names, ids, numbers

Both are built over the contextualized chunk text and keyed by chunk id:

```python
def embed_texts(embedder, texts: list[str], batch_size: int = CFG.EMBED_BATCH_SIZE,
                is_query: bool = False, log: bool = False) -> np.ndarray:
    kw = {"batch_size": batch_size, "normalize_embeddings": True,
          "convert_to_numpy": True, "show_progress_bar": False}
    if is_query:                       # Qwen3-Embedding wants a query instruction prompt
        kw["prompt_name"] = "query"
    ...
```

```python
class LanceVectorStore:
    def build(self, chunks: list[Chunk], vectors: np.ndarray):
        rows = [{"id": c.id, "vector": vectors[i], "title": c.title, "text": c.text}
                for i, c in enumerate(chunks)]
        self.tbl = self.db.create_table(self.table_name, data=rows, mode="overwrite")
        return self

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self.tbl.search(qvec).metric("cosine").limit(k).to_list()
        # cosine "_distance" in [0,2]; convert to similarity in [0,1]
        return [(r["id"], 1.0 - r["_distance"] / 2.0) for r in res]


class BM25Index:
    def build(self, chunks: list[Chunk]):
        self.ids = [c.id for c in chunks]
        tokens = bm25s.tokenize([c.index_text for c in chunks], stemmer=self.stemmer)
        self.retriever = bm25s.BM25()
        self.retriever.index(tokens)
        return self
```

The embedding batch is 32: the same vectors as a batch of 64, but 2.14 GiB of memory instead
of 3.13 GiB, which keeps it inside the budget next to `qwen3:8b`.

```bash
#### OUTPUT ###
[embed] 1024/21259  147 ms/chunk  ETA 49.6 min
[embed] 2048/21259  148 ms/chunk  ETA 47.5 min
[embed] 3072/21259  149 ms/chunk  ETA 45.3 min
...
[index] embedded 21259 chunks in 3133.4s, dim=1024
```

Both indexes are saved (`artifacts/lancedb`, `artifacts/bm25_21259.pkl`), so later runs load
them in seconds instead of rebuilding.

---

## Step 7 · Retrieval: fusion and reranking

### Reciprocal rank fusion

Dense and BM25 each return a ranked list of 150 chunks, but their scores live on different
scales (cosine similarity vs BM25 score). Reciprocal rank fusion ignores the scores and uses
only the ranks:

```python
def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
```

A chunk that both searches rank high beats a chunk that only one of them loved. The
retriever embeds the query once, runs both searches, and fuses the two id lists:

```python
def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
    qvec = embed_texts(self.embedder, [query], is_query=True)[0]
    dense = self.vec.search(qvec, k)        # paraphrase and meaning
    sparse = self.bm25.search(query, k)     # exact names, ids, numbers
    fused = rrf_fuse([[i for i, _ in dense], [i for i, _ in sparse]], self.rrf_k)[:k]
    return [c for c in (self._mk(cid, s, "hybrid") for cid, s in fused) if c]
```

(The file also records each search in Langfuse when tracing is on; those lines are left out
here.)

### Reranking

The reranker reads the question and each candidate together, which is far more accurate than
comparing embeddings, but too slow for the whole corpus. Running it on the 150 fused
candidates only, and keeping the best 20, is the balance:

```python
def rerank(self, query, cands, top_n):
    scores = self.reranker.score(query, [c.text for c in cands])
    ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_n]
    out = []
    for c, s in ranked:
        c.score, c.source = float(s), "reranked"
        out.append(c)
    return out
```

On the running example, measured against the gold titles (evaluation-only labels):

```bash
#### OUTPUT ###
Q: Were Scott Derrickson and Ed Wood of the same nationality?
 gold titles: ['Scott Derrickson', 'Ed Wood']
 recall@20:  dense=1.00  hybrid=1.00  reranked=1.00
 top-3 reranked:
   [5e264314185c] (0.998) Scott Derrickson: Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer. ...
   [319761fec526] (0.948) Ed Wood: Edward Davis Wood Jr. (October 10, 1924 – December 10, 1978) was an American filmmaker, ac...
   [a7773ef92eb1] (0.918) Ed Wood (film): Ed Wood is a 1994 American biographical period comedy-drama film directed and produced by ...
```

Both gold passages are the top two, with reranker scores of 0.998 and 0.948. Over the
evaluation set, context recall is **0.95** (Step 13). Reranking 150 candidates takes about
38 s per question on the M1, the biggest single cost in the pipeline (Step 16).

---

## Step 8 · Routing and decomposition

Not every question needs the full pipeline. The router labels each question with one of
three labels:

```python
ROUTER_PROMPT = (
    "Classify the question into exactly one label:\n"
    "- no_retrieval: greetings/opinions or questions no document corpus could answer\n"
    "- single_hop: answerable by finding one fact\n"
    "- multi_hop: needs combining facts from multiple documents\n"
    "Question: {q}\nReply with only the label."
)
```

The decomposer splits a complex question into simpler sub-questions:

```python
DECOMPOSE_PROMPT = (
    "Break this multi-hop question into 2-3 ordered, self-contained sub-questions, one per "
    "line, no numbering. If it is already simple, return it unchanged.\nQuestion: {q}"
)
```

A third prompt asks whether the question assumes something false ("Does this question assume
a fact that may be false or unverifiable? Answer yes or no.").

```bash
#### OUTPUT ###
route('Were Scott Derrickson and Ed Wood of the same nationality?...') -> single_hop
decompose ->
   • Was Scott Derrickson American?
   • Was Ed Wood American?
```

The router called this comparison question `single_hop`. In practice that does not matter
here: only `no_retrieval` changes the agent's path (see [Design notes](#how-some-parts-behave)).
The decomposition is useful; it is what the agent searches with when the first evidence is
weak.

---

## Step 9 · Cited generation

The first defence against hallucination. The generator may only use the numbered passages,
must cite them, and has an explicit way out:

```python
ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

GENERATION_SYSTEM_PROMPT = (
    "You answer strictly from the numbered context passages. Rules:\n"
    "1. Use ONLY facts in the passages — never outside knowledge.\n"
    f"2. If the passages do not contain the answer, reply with exactly: {ABSTAIN_TOKEN}\n"
    "3. Every sentence MUST end with a citation to the passage id(s) it uses, like [abc123def456].\n"
    "4. Be concise and factual."
)
```

Citations are then checked against the real chunk ids, and any id the model invented is
removed, so a fabricated citation can never reach the user:

```python
def parse_citations(text: str, valid_ids: set[str]) -> tuple[list[str], str]:
    found = _CITE_RE.findall(text)
    valid = [c for c in dict.fromkeys(found) if c in valid_ids]
    invalid = [c for c in dict.fromkeys(found) if c not in valid_ids]
    cleaned = text
    for bad in invalid:                       # strip hallucinated citation markers
        cleaned = cleaned.replace(f"[{bad}]", "")
    return valid, cleaned
```

```bash
#### OUTPUT ###
Q: Were Scott Derrickson and Ed Wood of the same nationality?
abstained=False  citations=['5e264314185c', '319761fec526']
A: Scott Derrickson is American [5e264314185c], and Ed Wood is also American [319761fec526]. Therefore, they were of the same nationality.
```

Each fact cites exactly the chunk it came from, and both ids are real chunks from Step 7.
Reading 20 passages and writing the answer takes about 38 s on the M1.

---

## Step 10 · The verification gate

The decisive defence. Citing a passage does not prove the passage says what the answer
claims, so the draft is split into small, independently checkable claims:

```python
CLAIM_DECOMP_PROMPT = (
    "Split the answer into a numbered list of atomic, independently checkable factual "
    "claims. Drop opinions and citation markers. One claim per line.\nAnswer: {a}"
)
```

Each claim is checked by the judge against the chunks the answer **cited** (all 20 chunks if
it cited none). A claim below `TAU_CLAIM` is unsupported, and one unsupported claim fails the
whole answer:

```python
def check(self, cited: CitedAnswer, chunks: list[RetrievedChunk]) -> GateResult:
    claims = self.extractor.extract(cited.text)
    used = [c for c in chunks if c.id in set(cited.cited_ids)] or chunks
    context = "\n\n".join(c.text for c in used)
    verdicts = []
    for cl in claims:
        s = self.verifier.support(cl, context)
        verdicts.append(ClaimVerdict(cl, s["score"], s["score"] >= self.tau,
                                     s["nli"], s["minicheck"]))
    min_support = min((v.score for v in verdicts), default=0.0)
    passed = len(verdicts) > 0 and all(v.supported for v in verdicts)
    return GateResult(passed, verdicts, min_support, len(verdicts))
```

```bash
#### OUTPUT ###
A: Scott Derrickson is American [5e264314185c], and Ed Wood is also American [319761fec526]. Therefore, they were of the same nationality.
claims=3  passed=True  min_support=1.00
   [OK 1.00] Scott Derrickson is American.
   [OK 1.00] Ed Wood is American.
   [OK 1.00] Scott Derrickson and Ed Wood share the same nationality.
```

Three claims, each fully supported. `cove_revise` (rewriting an answer so every sentence is
supported) is also defined in this file but is not used by the pipeline.

---

## Step 11 · Knowing when to abstain

Everything above is turned into one final decision with a strict schema, so evaluation can
tell "answered" from "refused" without parsing text:

```python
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
```

| Condition | Status | Reason |
|---|---|---|
| router said `no_retrieval` | abstained | `routed_no_retrieval` |
| generator used the abstain token | abstained | `model_abstained` |
| gate failed, or `min_support < TAU_ABSTAIN` | abstained | `unsupported_claims` |
| otherwise | answered | `verified` |

```bash
#### OUTPUT ###
AbstentionPolicy ready; reasons = {routed_no_retrieval, false_premise, model_abstained, unsupported_claims, verified}
```

`decide()` receives the false-premise flag but does not use it, and `semantic_entropy` (an
uncertainty score from several sampled answers) is defined in this file but not called.

---

## Step 12 · The agent

LangGraph wires every component into one loop that corrects itself:

```
route ──(no_retrieval)──────────────────────────────────────────> finalize
  │
  └─> retrieve ─> grade ──(grade >= 0.70)──> generate ─> verify ─> finalize
                    │
                    ├──(0.40 <= grade < 0.70, hops < 3)──> refine ─> retrieve (loop)
                    │
                    └──(grade < 0.40)──────────────────────────────> finalize (abstain)
```

After retrieval, `qwen3:8b` grades from 0 to 1 how well the top passages answer the
question. The grade decides the next node:

```python
GRADE_PROMPT = (
    "On a scale 0.0-1.0, how well do these passages let you fully answer the question? "
    "Reply with only a number.\nQuestion: {q}\nPassages:\n{ctx}"
)

def _after_grade(state: AgentState) -> str:
    g = state.get("grade", 0.0)
    if g >= CFG.CRAG_OK:
        return "generate"
    if g < CFG.CRAG_BAD or state.get("hops", 0) >= CFG.MAX_HOPS:
        return "generate" if g >= CFG.CRAG_BAD else "finalize"   # too weak -> abstain
    return "refine"
```

`refine` decomposes the question and searches again with the sub-questions joined into one
query. Not generating from bad evidence is the single biggest protection against
hallucination, and the loop is capped at 3 hops so latency stays bounded.

```python
def build_agent_graph():
    g = StateGraph(AgentState)
    for name, fn in [("route", n_route), ("retrieve", n_retrieve), ("grade", n_grade),
                     ("refine", n_refine), ("generate", n_generate), ("verify", n_verify),
                     ("finalize", n_finalize)]:
        g.add_node(name, fn)
    g.set_entry_point("route")
    g.add_conditional_edges("route", _after_route, {"retrieve": "retrieve", "finalize": "finalize"})
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", _after_grade,
                            {"generate": "generate", "refine": "refine", "finalize": "finalize"})
    g.add_edge("refine", "retrieve")
    g.add_edge("generate", "verify")
    g.add_edge("verify", "finalize")
    g.add_edge("finalize", END)
    return g.compile()
```

Four questions, one for each path through the graph:

```bash
#### OUTPUT ###
[no retrieval] Q: Hello, how are you today?
  path : route -> finalize
  route=no_retrieval  hops=0  last grade=0.00  status=abstained  reason=routed_no_retrieval  (2s)

[single hop] Q: Who directed the 1994 film Ed Wood?
  path : route -> retrieve -> grade -> generate -> verify -> finalize
  route=single_hop  hops=0  last grade=1.00  status=answered  reason=verified  (88s)
  answer: The 1994 film *Ed Wood* was directed by Tim Burton [a7773ef92eb1].

[multi hop] Q: Were Scott Derrickson and Ed Wood of the same nationality?
  path : route -> retrieve -> grade -> generate -> verify -> finalize
  route=single_hop  hops=0  last grade=1.00  status=answered  reason=verified  (101s)
  answer: Scott Derrickson is American [5e264314185c], and Ed Wood is also American [319761fec526]. Therefore, they were of the same nationality.

[needs refine] Q: Simone de Beauvoir partnered with the person whose journal would be called what?
  path : route -> retrieve -> grade -> refine -> retrieve -> grade -> refine -> retrieve -> grade -> refine -> retrieve -> grade -> generate -> verify -> finalize
  route=single_hop  hops=3  last grade=0.50  status=abstained  reason=unsupported_claims  (274s)
  answer: I don't have enough supporting evidence in the available sources to answer this confidently.
```

The greeting skips retrieval entirely. The two factual questions are answered with
citations in 88-101 s. The last question kept grading 0.50, looped the maximum 3 times,
generated anyway, and the gate then refused the draft instead of returning an unsupported
answer.

---

## Step 13 · Does it work? Evaluation

### The golden set

A test set with both kinds of question, fixed by seed 42:

```python
def build_golden_set(qa_items, n_ans: int, n_unans: int) -> list[EvalItem]:
    rng = random.Random(CFG.SEED)
    ans = rng.sample(qa_items, min(n_ans, len(qa_items)))
    items = [EvalItem(q.qid, q.question, q.answer, q.gold_titles, True, "hotpotqa") for q in ans]
    sq = load_squad_v2()
    imp = [r for r in sq if len(r["answers"]["text"]) == 0]
    for r in rng.sample(imp, min(max(0, n_unans - 6), len(imp))):
        items.append(EvalItem(r["id"], r["question"], "", [], False, "squad_v2"))
    items += build_false_premise_set()
    rng.shuffle(items)
    return items
```

- **100 answerable** HotpotQA questions
- **94 unanswerable** SQuAD v2 "impossible" questions
- **6 false-premise** questions, for example "In what year did Albert Einstein win his second
  Nobel Prize in Physics?"

The agent answers all 200. Each finished question is saved to `outputs/eval_results.jsonl`
right away, so the 7.5-hour run can be resumed after a crash or sleep:

```bash
(nohup caffeinate -i python -u -m evaluation.evaluate > outputs/eval.log 2>&1 &)
```

### Hallucinations live in one cell

The result is scored as a 2x2 table: {answerable, unanswerable} x {answered, abstained}.
The dangerous cell is **unanswerable and answered**: the system made up an answer.

```bash
#### OUTPUT ###
confusion (rows ans/unans, cols answered/abstained):
 [[44 56]
 [ 2 98]]

chosen τ* (halluc<=5%): 1.0
metrics: {
  "faithfulness": 1.0,
  "answer_relevancy": 0.817,
  "context_recall@k": 0.95,
  "answerable_accuracy": 0.72
}
hallucinations (unanswerable answered): 2 / 100 unanswerable
```

![2x2 confusion table](docs/images/confusion_2x2.png)

| | answered | abstained | total |
|---|---|---|---|
| **answerable** | 44 | 56 | 100 |
| **unanswerable** | **2** (hallucinations) | 98 | 100 |

Of 100 questions that cannot be answered from the corpus, the system refused **98** and
answered **2**: a hallucination rate of **0.02**.

How the 200 questions ended:

| Reason | Count |
|---|---|
| `verified` (answered) | 46 |
| `model_abstained` | 70 |
| `unsupported_claims` | 54 |
| `routed_no_retrieval` | 30 |

152 questions needed no refine loop, 8 looped once and 40 looped the maximum 3 times.

### The price of safety

The top row is the cost: only **44 of 100** answerable questions were answered. The metrics:

| Metric | Value | Meaning |
|---|---|---|
| faithfulness | 1.0 | mean `min_support` of answered questions |
| answer_relevancy | 0.817 | embedding similarity of answer and question |
| context_recall@k | 0.95 | gold passages found in the top 20 (first 50 answerable questions) |
| answerable_accuracy | 0.72 | answerable questions whose draft matches the gold answer |

Answerable accuracy (0.72) is higher than coverage (0.44): many correct drafts were refused
by the gate or the policy. That is the trade this pipeline makes on purpose.

### The risk-coverage curve

The abstention threshold τ on `min_support` is swept from 0 to 1. For each τ, the sweep
counts how many questions would be answered and how many of those would be wrong; τ* is the
τ with the most answers while wrong answers stay at or below 5%:

```python
def pick_tau(df: pd.DataFrame, max_halluc: float = 0.05) -> float:
    ok = df[df["hallucination_rate"] <= max_halluc]
    return float(ok.sort_values("coverage", ascending=False).iloc[0]["tau"]) if len(ok) else 1.0
```

```bash
#### OUTPUT ###  (outputs/risk_coverage.csv)
tau,coverage,hallucination_rate,answered
0.0,0.5,0.28,100
0.05,0.23,0.32608695652173914,46
...
1.0,0.23,0.32608695652173914,46
```

![Risk-coverage curve](docs/images/risk_coverage.png)

The curve is flat from τ = 0.05 to 1.0: the `qwen3:8b` judge scored every claim either 0.0
or 1.0, so there is no middle threshold to choose. No τ reaches the 5% target, and
`pick_tau` falls back to the strictest value, **τ* = 1.0**. "Wrong" here includes answerable
drafts that `is_correct` did not match against the gold answer by word overlap, so some of
them may be correct answers worded differently.

---

## Step 14 · Is the judge any good?

The verifier is a model too, so it must be tested before its "verified" decisions are
trusted. HaluBench provides answers with known labels: PASS (faithful to its passage) or
FAIL (hallucinated). 300 items are sampled with seed 42, and the judge scores each whole
answer against its passage:

```python
def eval_verifier(verifier: Verifier, n: int = 300) -> dict:
    hb = load_halubench()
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
    ...
```

**AUROC** answers one question: take a random faithful answer and a random hallucinated one;
how often does the judge give the faithful one the higher score? 1.0 is perfect, 0.5 is
guessing.

The run on this Mac reported **AUROC = 0.569** (its item count was not recorded).

![Verifier ROC](docs/images/verifier_roc.png)

0.569 is only a little better than guessing. Two things hold it back: the judge almost
always answers exactly 0.0 or 1.0 (so it cannot say how sure it is), and many HaluBench
answers are very short ("no", "21", "Scorpions") and are judged without their question.
Inside the pipeline the judge checks short, self-contained claims against Wikipedia
passages, which is an easier task, but this number is the reason to read the Step 13
results with care.

---

## Step 15 · Scale lab

The answering logic does not depend on corpus size: the reranker, generator and gate always
see the top 150 or 20 chunks, whether the index holds 21 thousand chunks or a million. Only
the search database grows. This step measures how LanceDB behaves at 100k and 1M vectors.

The vectors are synthetic: random, normalized, 1024 numbers each, the same shape as real
embeddings. Only their number and size matter for build time, disk and search speed:

```python
def make_synthetic_vectors(n: int, d: int = SCALE_DIM) -> np.ndarray:
    rng = np.random.default_rng(CFG.SEED)
    v = rng.standard_normal((n, d)).astype("float32")
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    return v
```

For each size the step builds a table with an IVF-PQ approximate index, times 50 queries,
and measures **recall@10**: of the true 10 nearest vectors (found by comparing against every
vector), how many the fast index also returns:

```python
tbl = db.create_table("v", data=self._arrow(vecs), mode="overwrite")
if n >= 100_000:
    tbl.create_index(metric="cosine",
                     num_partitions=int(min(4096, max(256, n ** 0.5))),
                     num_sub_vectors=nsv)
...
bf = (sample @ vecs.T).argsort(axis=1)[:, -10:]          # exact top 10
ann = [[r["id"] for r in tbl.search(q).metric("cosine").limit(10).to_list()]
       for q in sample]
recall = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ann, bf)]))
```

```bash
#### OUTPUT ###
MEASURED (up to 10M):
       n  build_s  disk_gb  p50_ms  p95_ms  recall@10
 100000    23.55    0.390    7.80     9.4       0.15
1000000    94.48    3.885    9.84    13.2       0.11

projection to 100M: {
  "projected_disk_gb": 388.33,
  "projected_p95_ms": 431.2,
  "projected_index_build_hours": 2.19,
  "projected_index_build_cost_usd": 4.17
}
```

(The "up to 10M" label is fixed text in the print line; this Mac measured up to 1M.)

![Scale lab](docs/images/scale_lab.png)

- **Search stays fast:** 10x more vectors raised p95 from 9.4 ms to 13.2 ms.
- **Disk grows linearly:** 0.39 GB -> 3.885 GB.
- **Recall is low (0.11-0.15):** random vectors have no structure for the index's partitions
  to exploit; this measures the index on its worst case.
- **The 100M projection** is a straight line through only two points, so the 431 ms latency
  estimate is rough. 10M was not measured, because the code holds all vectors in memory
  (41 GB at 10M) and this Mac has 16 GB.

The test tables go to `scratch/scale_<n>`; the real index is not touched. Stop Docker /
Langfuse before running: the 1M vectors alone take about 4 GB, plus a second copy while the
table is built.

---

## Step 16 · Where the time goes

Every agent node records its time per question. The dashboard turns those into p50 / p95 /
mean per stage, and combines every headline number into one card:

```python
def aggregate_latencies(results: list[RAGResult]) -> pd.DataFrame:
    stages: dict[str, list] = {}
    for r in results:
        for k, v in r.latencies.items():
            stages.setdefault(k, []).append(v)
    rows = [{"stage": k, "p50_s": round(float(np.percentile(v, 50)), 3),
             "p95_s": round(float(np.percentile(v, 95)), 3),
             "mean_s": round(float(np.mean(v)), 3)} for k, v in stages.items()]
    return pd.DataFrame(rows).sort_values("mean_s", ascending=False)
```

```bash
#### OUTPUT ###
   stage   p50_s   p95_s  mean_s
   total 106.804 353.214 134.162
retrieve  67.373 266.292 112.881
generate  34.517  42.868  34.693
  verify  10.737  27.955  12.418
  refine  10.387  18.083  10.653
   grade   5.455  21.415   8.974
   route   1.940   2.311   2.007

HEADLINE:
 {
  "faithfulness": 1.0,
  "answer_relevancy": 0.817,
  "context_recall@k": 0.95,
  "answerable_accuracy": 0.72,
  "abstention_on_unanswerable": 0.98,
  "hallucination_on_unanswerable": 0.02,
  "coverage_on_answerable": 0.44,
  "tau_star": 1.0,
  "verifier_auroc": 0.569,
  "scale_projection_100M": {
    "projected_disk_gb": 388.33,
    "projected_p95_ms": 431.2,
    "projected_index_build_hours": 2.19,
    "projected_index_build_cost_usd": 4.17
  },
  "latency_p95_s": 353.214
}
```

![Per-stage latency](docs/images/stage_latency.png)

A question takes **134 s on average** (p50 107 s, p95 353 s). **Retrieval is 113 s of it**:
reranking 150 candidates costs about 38 s on the M1, and stage times add up per question, so
a question that loops 3 times retrieves 4 times. Generation (35 s) and verification (12 s)
come next.

---

## Step 17 · Run manifest and conclusions

The manifest records the whole run in one file, `outputs/run_manifest.json`, so it can be
reproduced and audited later:

```python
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
    return manifest
```

```bash
#### OUTPUT ###  (outputs/run_manifest.json, excerpt)
"gpu":    { "chip": "Apple M1", "total_gb": 16.0, "free_pct": 65.0, "gpu_backend": "mps", "torch": "2.15.0" },
"corpus": { "passages": 19987, "chunks": 21259 },
"golden": { "n": 200, "answerable": 100, "unanswerable": 100 },
"headline": { "hallucination_on_unanswerable": 0.02, "coverage_on_answerable": 0.44, ... },
"scale_measured": [ { "n": 100000, ... }, { "n": 1000000, ... } ],
"figures": [ ".../confusion_2x2.png", ".../risk_coverage.png", ".../scale_lab.png",
             ".../stage_latency.png", ".../verifier_roc.png" ]
```

### Conclusions

- **Near-zero hallucination comes from the chain retrieve -> constrain -> verify -> abstain.**
  On this Mac, 98 of 100 unanswerable questions were refused (hallucination 0.02).
- **Safety costs coverage.** Only 44 of 100 answerable questions were answered, although 72%
  of drafts matched the gold answer. τ* is a deliberate choice of where to sit on that trade.
- **Trust the verifier only after validating it.** The `qwen3:8b` judge reached AUROC 0.569
  on HaluBench and scores almost only 0 or 1, so it is the weakest link of the chain.
- **Scale is the easy part.** Search latency barely moved from 100k to 1M vectors while disk
  grew linearly; the answering logic does not change with corpus size.
- **On a laptop, time is the cost.** A verified answer takes about 1.5-6 minutes, most of it
  in reranking.

---

## Design notes

### Memory on a 16 GB Mac

Everything shares one 16 GB memory: macOS, Ollama (`qwen3:8b`, 5.77 GB), and the Python
process (embedder, reranker).

- **Budget:** Apple's GPU limit on this Mac is 11.84 GiB; keeping 3 GB of headroom gives a
  budget of about 8.8 GiB. `assert_memory_budget` checks it.
- **Embedding batch 32:** the same vectors as batch 64, 2.14 vs 3.13 GiB.
- **Reranker `logits_to_keep=1`:** identical scores at a fraction of the memory.
- **Ollama prompt cache off** (`LLAMA_ARG_CACHE_RAM=0`): otherwise it grows to several GB
  during long runs.
- **Models are cached in `~/rag-cache`** and loaded with an explicit `cache_dir`, so they
  are never downloaded twice.

### Resumable long runs

- Step 4 appends each contextualized chunk to a progress file.
- Step 13 appends each answered question to `outputs/eval_results.jsonl`.

Stopping and re-running either step continues where it left off.

### Results passed between steps through files

Each step runs as its own script, so results needed later are written to `outputs/`:

| Written by | File | Read by |
|---|---|---|
| Step 13 | `eval_results.jsonl`, `eval_summary.json` | Step 16 |
| Step 14 | `verifier_eval.json` | Step 16 |
| Step 15 | `scale_lab.json` | Steps 16, 17 |
| Step 16 | `headline.json` | Step 17 |

### How some parts behave

- **Router:** only `no_retrieval` changes the path. `single_hop` and `multi_hop` both go
  through the same retrieve -> grade -> generate path.
- **Decomposition** runs only in the agent's `refine` step. It always splits the user's full
  question, and the sub-questions are joined into one search query.
- **False-premise check:** the result is recorded in the agent state but does not change
  the decision.
- **Defined but not called:** `cove_revise` (Step 10) and `semantic_entropy` (Step 11).
- **Verifier:** with `USE_LLM_JUDGE = True`, Steps 10 and 14 both use the `qwen3:8b` judge,
  which usually returns exactly 0.0 or 1.0.
- **Determinism:** `SEED = 42` fixes the corpus slice, the evaluation questions, the
  HaluBench sample and the scale-lab vectors. The LLM runs at temperature 0.

---

## Tracing with Langfuse (optional)

Langfuse records every LLM call and pipeline stage, so you can inspect what each step
received and returned: the prompt, the retrieved chunks, the reranker scores, the agent's
path through the graph.

### Start Langfuse (self-hosted, local only)

```bash
git clone https://github.com/langfuse/langfuse.git ~/langfuse
cd ~/langfuse
docker compose up -d
```

Open http://localhost:3000, create a user, an organization and a project, then create API
keys and put them in `~/abstain-rag/.env` (see [Setup](#4-env-optional-for-tracing)).

The base URL is pinned to `http://localhost:3000` in `common/config.py`
(`LANGFUSE_BASE_URL`), so traces never leave the machine.

### What gets traced

- **Every LLM call** (`LocalLLM.chat`): prompt, answer, settings, token counts, duration.
- **Retrieval steps:** `vec_store.search` (query, query vector, raw LanceDB rows),
  `bm25.search`, `rrf_fuse`, `reranker_stage.rerank` (all candidate scores) and
  `retrieve_and_rerank`.
- **The agent:** one trace per question through LangGraph's callback handler. The trace's
  Graph tab shows the path, including refine loops.

### Turning it off

- Set `TRACING = False` in `common/config.py`, or remove the keys from `.env`.
- Stop Langfuse to free memory. Docker's virtual machine (about 8 GB on this Mac) keeps its
  memory until Docker itself quits:

```bash
cd ~/langfuse && docker compose stop
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ollama serve`: "address already in use" | the Ollama menu-bar app is already serving; quit it, or use it as is |
| Generator answers are cut off | start Ollama with `OLLAMA_CONTEXT_LENGTH=8192` |
| Free memory keeps dropping during long runs | start Ollama with `LLAMA_ARG_CACHE_RAM=0` |
| `python -m common.setup_run` fails at the Langfuse check | `.env` has keys but Langfuse is not running: start Langfuse, or run with `LANGFUSE_PUBLIC_KEY= LANGFUSE_SECRET_KEY= python -m common.setup_run` |
| A long run stopped (sleep, crash) | re-run the same command; Steps 4 and 13 resume |
| Step 15 runs out of memory at 1M | stop Docker / Langfuse and close large apps |
| `du` shows a model twice as big as expected | Hugging Face caches use symlinks; `du -L` counts them twice |

---

## License

MIT. See [LICENSE](LICENSE).
