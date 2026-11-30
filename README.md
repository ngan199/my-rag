# Near-Zero-Hallucination RAG on a MacBook

A retrieval-augmented generation (RAG) pipeline that answers questions from a document
collection **only when the documents support the answer**, and refuses otherwise.
Everything runs locally on a **MacBook Pro M1 with 16 GB** of memory: no cloud API, no
external GPU.

The pipeline is built in 18 steps, from loading the data to a full evaluation and a
run manifest. Each step is a Python module you can run on its own.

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
  - [Step 13 · Evaluation](#step-13--evaluation)
  - [Step 14 · Validating the verifier](#step-14--validating-the-verifier)
  - [Step 15 · Scale lab](#step-15--scale-lab)
  - [Step 16 · Where the time goes](#step-16--where-the-time-goes)
  - [Step 17 · Run manifest](#step-17--run-manifest)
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
documents, while still answering as many answerable questions as possible. The evaluation
(Steps 13-14) measures exactly that trade-off.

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
my-rag/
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
- **Terminal 2:** the project folder `~/my-rag` with the virtual environment activated

### 1. Python environment (Terminal 2)

```bash
cd ~/my-rag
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
  > ~/my-rag/outputs/ollama_server.log 2>&1 &)
```

Check it is up: `curl -s localhost:11434/api/version` prints a version number.

### 3. Datasets and models

Nothing to download by hand. On first use:

- datasets are downloaded to `~/rag-cache/datasets`
- the embedding model and reranker are downloaded to `~/rag-cache/huggingface`

Later runs read from these caches.

### 4. `.env` (optional, for tracing)

Create `~/my-rag/.env` only if you use Langfuse (see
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

All commands run in **Terminal 2**, from `~/my-rag`, with the venv active. Each step reads
what earlier steps saved to disk, so steps can be run one at a time and re-run safely.
Expensive results (contextualized chunks, indexes, evaluation results) are cached, so a
re-run skips work already done.

Times were measured on the M1 16 GB; "not measured" means no timing was recorded for that
step.

| Step | Command | Measured time |
|---|---|---|
| 0 | `python -m common.setup_run` | not measured |
| 1 | `python -m ingest.data_loaders`, `python -m ingest.corpus` | not measured |
| 2 | `python -m ingest.cleaning` | not measured |
| 3 | `python -m ingest.chunking` | not measured |
| 4 | `python -m ingest.contextualize` | **about 5.5 s per chunk, about 33 hours** for 21,259 chunks (resumable) |
| 5 | `python -m models.aux_models` | not measured |
| 6 | `python -m index.hybrid_index` | **about 150 ms per chunk, about 50 min** |
| 7 | `python -m retrieval.retrieve` | reranking about 38 s per question |
| 8 | `python -m routing.route` | not measured |
| 9 | `python -m generation.cited` | generation about 38 s per answer |
| 10 | `python -m verification.gate` | not measured |
| 11 | `python -m policy.abstention` | not measured |
| 12 | `python -m agent.graph` | 88-101 s per question; 274 s with 3 refine loops |
| 13 | `python -m evaluation.evaluate` | **about 7.5 hours** for 200 questions (resumable) |
| 14 | `python -m evaluation.verifier_eval` | not measured |
| 15 | `python -m scale.scale_lab` | about 2.5 min |
| 16 | `python -m evaluation.dashboard` | not measured |
| 17 | `python -m evaluation.manifest` | about 30 s |

### Step 0 · Setup check and run configuration

**Purpose:** make sure the machine and the model server are ready before anything heavy
runs, and freeze the settings for this run.

**Flow:**
1. Seed every random number generator (`set_determinism(SEED)`).
2. Report the chip, total memory, free memory and GPU backend (MPS).
3. Check Langfuse keys (if tracing is on), connect to Ollama, send a test message to
   `qwen3:8b`, and check the server loaded the model with an 8192-token context.
4. Prove the configuration is read-only and print it (`CFG.summary()`).

**File:** `common/setup_run.py` (uses `config.py`, `seed.py`, `device.py`, `llm_client.py`)

### Step 1 · Getting the data

**Purpose:** build the document collection the system searches, and keep the questions
separately as an answer key for evaluation.

**Flow:**
1. Load HotpotQA (distractor, validation): every question comes with 10 Wikipedia
   paragraphs.
2. `CorpusBuilder` pools those paragraphs into **one corpus** of passages, up to
   `SLICE_SIZE`, and keeps the questions as `QAItem`s.
3. Load SQuAD v2 (source of unanswerable questions) and HaluBench (verifier test).

Gold labels (which passages answer which question) are stored with the data but are read
**only by evaluation**, never by retrieval or answering.

**Files:** `ingest/data_loaders.py`, `ingest/corpus.py`

### Step 2 · Cleaning the corpus

**Purpose:** clean, consistent text so keyword search behaves, and no duplicate passages
crowding the search results.

**Flow:**
1. `normalize_text`: Unicode NFKC, remove soft hyphens, collapse spaces.
2. `quality_filter`: drop passages under 8 words or with no letters.
3. `Deduper`: drop near-duplicates with MinHash LSH (Jaccard similarity over word sets,
   threshold 0.9).

**File:** `ingest/cleaning.py`

### Step 3 · Chunking

**Purpose:** cut passages into pieces small enough to search and to fit in the prompt,
without cutting sentences in half.

**Flow:**
1. Split each passage into sentences.
2. Pack whole sentences into chunks of up to 256 tokens, counted with the generator's own
   tokenizer.
3. Carry the last sentence of each chunk into the next (overlap), so a fact on a boundary
   is not lost.
4. Give each chunk a stable id (md5 of its text).

**File:** `ingest/chunking.py`

### Step 4 · Contextual retrieval

**Purpose:** a chunk like "revenue grew 3% that quarter" is hard to find on its own. Adding
one sentence of context ("This chunk is from Apple's 2023 report...") makes it findable.

**Flow:**
1. For each chunk, `qwen3:8b` reads the chunk and its source passage and writes one short
   sentence that situates the chunk.
2. That sentence is prepended to the text used for **indexing** (`Chunk.index_text`). The
   generator later reads the plain chunk text.
3. Every finished chunk is appended to `artifacts/chunks_ctx_<n>.progress.jsonl`, so the
   run can be stopped and resumed at any time.
4. At the end, all chunks are saved to `artifacts/chunks_ctx_<n>.pkl`.

This is the longest step (about 33 hours for about 21k chunks). Run it in the background:

```bash
(nohup caffeinate -i python -u -m ingest.contextualize > outputs/contextualize.log 2>&1 &)
tail -f outputs/contextualize.log
```

**File:** `ingest/contextualize.py`

### Step 5 · Loading the retrieval models

**Purpose:** load the models that run in this Python process next to Ollama, within a
memory budget.

**Flow:**
1. `Qwen3Reranker`: scores (question, chunk) pairs by the probability of "yes" for
   "does this document answer the query".
2. `JudgeVerifier`: uses `qwen3:8b` as a fact-checker that returns a 0-1 support score
   (used because `USE_LLM_JUDGE = True`).
3. `Verifier`: an NLI cross-encoder fact-checker, used only if `USE_LLM_JUDGE = False`.
4. `load_embedder`: loads Qwen3-Embedding when needed.
5. `assert_memory_budget`: stops early if memory would exceed the budget (see
   [Design notes](#design-notes)).

**File:** `models/aux_models.py`

### Step 6 · Building the hybrid index

**Purpose:** two kinds of search, because each misses what the other catches:
- **dense** (embeddings) finds paraphrases: "who made the film" ~ "directed by"
- **sparse** (BM25) finds exact tokens: names, ids, numbers

**Flow:**
1. Embed every contextualized chunk with Qwen3-Embedding-0.6B (batch 32, progress every
   1024 chunks).
2. Store vectors, ids and plain text in LanceDB (`artifacts/lancedb`).
3. Build a BM25 index over the same contextualized text (`artifacts/bm25_<n>.pkl`).
4. Both are saved, so later runs load them instead of rebuilding.

**File:** `index/hybrid_index.py`

### Step 7 · Retrieval: fusion and reranking

**Purpose:** cheap search to find many candidates, then an expensive model to pick the
best few.

**Flow:**
1. Dense search and BM25 each return their top 150 chunks.
2. **Reciprocal rank fusion** merges the two lists: each chunk scores
   `sum of 1 / (60 + rank)` over the lists it appears in.
3. The **reranker** scores the 150 fused candidates against the question and keeps the
   top 20 for the generator.
4. `passage_recall` (evaluation only) checks whether the gold passages were found.

**File:** `retrieval/retrieve.py`

### Step 8 · Routing and decomposition

**Purpose:** not every question needs the full pipeline, and some questions need to be
split into simpler parts.

**Flow:**
1. `QueryRouter` labels a question `no_retrieval` (chit-chat or unanswerable by design),
   `single_hop` or `multi_hop`.
2. `QueryDecomposer` splits a complex question into ordered sub-questions.
3. `detect_false_premise` asks whether the question assumes something false.

**File:** `routing/route.py`

### Step 9 · Cited generation

**Purpose:** first defence against hallucination: the generator may only use the
retrieved passages and must cite them.

**Flow:**
1. The 20 passages are formatted with their chunk ids.
2. The system prompt forbids outside knowledge, requires a `[chunk_id]` citation for every
   claim, and offers an **abstain token** when the passages are not enough.
3. Citations in the answer are checked against the real chunk ids; invented ids are
   dropped.
4. The result is a `CitedAnswer` (text, cited ids, abstained or not).

**File:** `generation/cited.py`

### Step 10 · The verification gate

**Purpose:** the decisive defence: check every factual claim of the draft against the
passages it cites.

**Flow:**
1. `ClaimExtractor` splits the answer into small, independently checkable claims.
2. For each claim, the verifier scores how well the **cited** chunks support it (0-1).
   If the answer cites nothing valid, all 20 chunks are used.
3. A claim below `TAU_CLAIM` is unsupported. The gate passes only if every claim is
   supported; `min_support` is the weakest claim's score.

`cove_revise` (rewrite an answer so every sentence is supported) is defined here but not
used in the pipeline.

**File:** `verification/gate.py`

### Step 11 · Knowing when to abstain

**Purpose:** turn everything above into one final, machine-readable decision.

**Flow:** `AbstentionPolicy.decide` returns a `FinalAnswer` (status, answer, citations,
min_support, reason):

| Condition | Status | Reason |
|---|---|---|
| router said `no_retrieval` | abstained | `routed_no_retrieval` |
| generator used the abstain token | abstained | `model_abstained` |
| gate failed, or `min_support < TAU_ABSTAIN` | abstained | `unsupported_claims` |
| otherwise | answered | `verified` |

`semantic_entropy` (an uncertainty score from several sampled answers) is defined here but
not used in the pipeline.

**File:** `policy/abstention.py`

### Step 12 · The agent

**Purpose:** wire all components into one self-correcting loop.

**Flow (LangGraph):**

```
route ──(no_retrieval)──────────────────────────────────────────> finalize
  │
  └─> retrieve ─> grade ──(grade >= 0.70)──> generate ─> verify ─> finalize
                    │
                    ├──(0.40 <= grade < 0.70, hops < 3)──> refine ─> retrieve (loop)
                    │
                    └──(grade < 0.40)──────────────────────────────> finalize (abstain)
```

1. **route:** router label and false-premise check.
2. **retrieve:** Step 7.
3. **grade:** `qwen3:8b` rates from 0 to 1 how well the top passages answer the question.
4. **refine:** decompose the question and search again with the sub-questions joined into
   one query (at most 3 times). If the grade is still in the middle after 3 hops, the agent
   generates anyway.
5. **generate / verify / finalize:** Steps 9-11.

Every stage's time is recorded per question (used in Step 16). `load_components()` builds
all objects from Steps 1-11 once; `RAGAgent.answer(question)` runs one question.

**File:** `agent/graph.py`

### Step 13 · Evaluation

**Purpose:** measure how often the system hallucinates and how often it answers.

**Flow:**
1. **Golden set** (seed 42): 100 answerable HotpotQA questions, 94 SQuAD v2 impossible
   questions and 6 false-premise questions, shuffled.
2. Run the agent on all 200. Each finished question is saved right away to
   `outputs/eval_results.jsonl`; a re-run continues where it stopped.
3. **2x2 table:** {answerable, unanswerable} x {answered, abstained}. The dangerous cell is
   *unanswerable and answered*: a hallucination.
4. **Risk-coverage sweep:** for thresholds τ from 0 to 1 (step 0.05) on `min_support`,
   count how many questions would be answered and how many of those would be wrong. τ* is
   the τ with the most answers while wrong answers stay at or below 5%.
5. **Metrics:** faithfulness (mean `min_support` of answered questions), answer relevancy
   (embedding similarity of answer and question), context recall@k (gold passages found,
   first 50 answerable questions), answerable accuracy (draft matches the gold answer).

Run it in the background:

```bash
(nohup caffeinate -i python -u -m evaluation.evaluate > outputs/eval.log 2>&1 &)
```

**Outputs:** `outputs/eval_results.jsonl`, `outputs/eval_summary.json`,
`outputs/risk_coverage.csv`, `figures/confusion_2x2.png`, `figures/risk_coverage.png`

**File:** `evaluation/evaluate.py`

### Step 14 · Validating the verifier

**Purpose:** the verifier is a model too, so it must be tested before its decisions are
trusted.

**Flow:**
1. Shuffle HaluBench (seed 42) and take 300 items. Each item is a passage, a question, an
   answer and a label: PASS (faithful) or FAIL (hallucinated).
2. The verifier scores each whole answer against its passage.
3. **AUROC** measures how well the scores separate PASS from FAIL: 1.0 is perfect, 0.5 is
   guessing.
4. Draw the ROC curve.

**Outputs:** `outputs/verifier_eval.json`, `figures/verifier_roc.png`

**File:** `evaluation/verifier_eval.py`

### Step 15 · Scale lab

**Purpose:** the answering logic does not depend on corpus size; only the search database
does. This step measures how LanceDB behaves as the index grows.

**Flow:**
1. For each size (100k, 1M), create random normalized 1024-d vectors (seed 42). They have
   no meaning; only their number and size matter here.
2. Build a LanceDB table and an IVF-PQ index (cosine).
3. Measure build time, disk size, and search time (p50 / p95 over 50 queries).
4. **recall@10:** for 20 queries, compare the index's top 10 with the exact top 10 from
   comparing against every vector.
5. Fit a straight line and project build time, disk and p95 to 100M vectors, with a build
   cost at $1.90 per hour.

The test tables go to `scratch/scale_<n>`; the real index in `artifacts/` is not touched.
At 1M the vectors alone take about 4 GB of memory, plus a second copy while the table is
built, so stop Docker / Langfuse first.

**Outputs:** `outputs/scale_lab.json`, `figures/scale_lab.png`

**File:** `scale/scale_lab.py`

### Step 16 · Where the time goes

**Purpose:** see which stage of the agent costs the most time.

**Flow:**
1. Read the per-question stage times from Step 13 (`outputs/eval_results.jsonl`).
2. For each stage (route, retrieve, grade, refine, generate, verify, total), compute p50,
   p95 and mean.
3. Plot the p95 per stage.
4. Combine everything into one **headline card**: Step 13 metrics and 2x2 rates, τ*,
   verifier AUROC (Step 14), scale projection (Step 15), and total p95 latency.

Stage times add up per question: a question that loops three times retrieves four times.

**Outputs:** `outputs/headline.json`, `figures/stage_latency.png`

**File:** `evaluation/dashboard.py`

### Step 17 · Run manifest

**Purpose:** one file that records the whole run, so it can be reproduced and audited.

**Flow:** `dump_run_manifest()` writes `outputs/run_manifest.json` with:

| Field | Content |
|---|---|
| `config` | every setting from `common/config.py` |
| `gpu` | chip, memory, backend |
| `corpus` | number of passages and chunks |
| `golden` | number of evaluation questions (answerable / unanswerable) |
| `headline` | the Step 16 card |
| `scale_measured`, `scale_projection_100M` | Step 15 results |
| `figures` | paths of all charts |

**Takeaways the run is built to show:**
- Near-zero hallucination comes from the chain retrieve -> constrain -> verify -> abstain.
  Pushing hallucination toward zero costs some coverage, and τ* is a deliberate choice.
- Scale is the easy part: the answering logic does not change with corpus size.
- Trust the verifier only after validating it.

**File:** `evaluation/manifest.py`

---

## Design notes

### Memory on a 16 GB Mac

Everything shares one 16 GB memory: macOS, Ollama (`qwen3:8b`, about 6 GB), and the
Python process (embedder, reranker).

- **Budget:** Apple's recommended GPU working set on this Mac is 11.84 GiB; keeping 3 GB of
  headroom gives a budget of about 8.8 GiB. `assert_memory_budget` checks it.
- **Embedding batch 32:** gives the same vectors as larger batches with less memory.
- **Reranker `logits_to_keep=1`:** the reranker only needs the scores for the last token,
  so it asks the model for just that. Same scores, a fraction of the memory, and faster.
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

Worth knowing when reading results or traces:

- **Router:** only `no_retrieval` changes the path. `single_hop` and `multi_hop` both go
  through the same retrieve -> grade -> generate path.
- **Decomposition** runs only in the agent's `refine` step. It always splits the user's full
  question, and the sub-questions are joined into one search query.
- **False-premise check:** the result is recorded in the agent state but does not change
  the decision.
- **Defined but not called:** `cove_revise` (Step 10) and `semantic_entropy` (Step 11).
- **Verifier:** with `USE_LLM_JUDGE = True`, Steps 10 and 14 both use the `qwen3:8b` judge.
  The judge usually returns exactly 0.0 or 1.0, so the risk-coverage sweep has few distinct
  thresholds to choose from.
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
keys and put them in `~/my-rag/.env` (see [Setup](#4-env-optional-for-tracing)).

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
| `python -m common.setup_run` fails at the Langfuse check | `.env` has keys but Langfuse is not running: start Langfuse or remove the keys |
| A long run stopped (sleep, crash) | re-run the same command; Steps 4 and 13 resume |
| Step 15 runs out of memory at 1M | stop Docker / Langfuse and close large apps |
| `du` shows a model twice as big as expected | Hugging Face caches use symlinks; `du -L` counts them twice |

---

## License

MIT. See [LICENSE](LICENSE).
