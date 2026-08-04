# InsuranceLLM — RAG Project Reference

A from-scratch Retrieval-Augmented Generation (RAG) system built over a fictional
insurance company's internal documents (company info, product sheets, client
contracts, employee records). This document is the single source of truth for
what was built, why each decision was made, and how to explain it in an interview.

---

## 1. The problem this project solves

An LLM only knows what was in its training data — it has no access to a specific
company's private documents. RAG fixes this by, at query time, retrieving the
most relevant snippets from your own documents and injecting them into the
prompt, so the LLM answers grounded in real, current, private data instead of
guessing from general training knowledge.

RAG splits into two independent phases:

| Phase | When it runs | What it does | File |
|---|---|---|---|
| **Ingestion** | Offline, once (re-run when docs change) | Turn documents into a searchable vector index | `src/ingest.ipynb` |
| **Retrieval + Generation** | Online, per user query | Search the index, retrieve relevant chunks, ask an LLM to answer using them | `src/chain.ipynb` |

**Why split it this way**: computing an embedding is expensive (a neural network
forward-pass per chunk). Doing that for your entire knowledge base on every
single user question would not scale. Instead: embed everything once, store the
vectors in a database built for fast nearest-neighbor search, and at query time
only embed the (single, short) user question and search the pre-built index.

---

## 2. The data

`knowledge-base/` — 76 markdown files across 4 categories:

- `company/` (4 files) — about, careers, culture, overview
- `products/` (8 files) — one per product: Carllm, Homellm, Healthllm, Lifellm, Bizllm, Claimllm, Rellm, Markellm
- `contracts/` (31 files) — signed B2B contracts between Insurellm and client insurance agencies, each tied to one product
- `employees/` (33 files) — individual HR records

This is a synthetic dataset (fictional company, "-llm" product naming pattern)
built for practicing RAG end-to-end — not real proprietary data.

---

## 3. Ingestion pipeline (`ingest.ipynb`) — step by step

### 3.1 Load documents
```python
loader = DirectoryLoader(KNOWLEDGE_BASE_PATH, glob="**/*.md", loader_cls=TextLoader, ...)
documents = loader.load()
```
`glob="**/*.md"` recurses into every subfolder. Each file becomes one `Document`
object with `.page_content` (raw text) and `.metadata` (`{"source": path}`).
**76 files in → 76 `Document` objects.** Nothing is split or transformed yet.

### 3.2 Enrich metadata
```python
if "company" in source: doc.metadata["doc_type"] = "company"
elif "products" in source: doc.metadata["doc_type"] = "product"
...
```
Plain substring matching on the file path — no ML involved. Adds a `doc_type`
label used later for analysis and (experimentally) for filtered search.
**Known limitation**: brittle by construction — relies on folder names never
containing another category's name as a substring. Fine for this fixed
4-folder structure, would need a real classifier at scale.

### 3.3 Chunk documents
```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_documents(documents)
```
**Why chunk at all:**
1. Embedding models have a maximum input length — long documents get truncated.
2. Retrieval precision — one embedding representing an entire multi-page contract
   is a blurry average of everything in it. A query about "termination clause"
   and one about "pricing" would match that single vector almost equally well.
   Smaller chunks → each vector represents one narrow idea → sharper matches.

**How `RecursiveCharacterTextSplitter` actually works**: tries to split on the
first separator (`"\n\n"`, paragraph breaks). For any resulting piece still over
`chunk_size`, recursively applies the *next* separator (line breaks, then
sentence-ends, then words, then raw characters as a last resort) — always
preferring the most natural boundary that fits under the size limit.

`chunk_overlap=50` repeats the last 50 characters of each chunk at the start of
the next one, so a sentence that straddles a cut point still exists whole in at
least one chunk.

**Result: 76 documents → 879 chunks** (~345 characters average).

### 3.4 Embed
```python
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
```
`all-MiniLM-L6-v2`: a small (6-layer) transformer fine-tuned specifically for
sentence-similarity — its training objective directly optimizes "semantically
similar text → geometrically close vectors." Chosen because it's free, runs
locally on CPU, ~90MB, and outputs 384-dimensional vectors — a reasonable
default with zero API cost for a learning project.

### 3.5 Store
```python
vectorstore = Chroma.from_documents(
    documents=chunks, embedding=embeddings,
    persist_directory=VECTORSTORE_PATH, collection_name="insurancellm"
)
```
This single call: embeds every chunk (879 forward-passes through the model),
stores `(text, vector, metadata)` per chunk, and builds an **HNSW** index
(Hierarchical Navigable Small World graph — the same category of structure
used by most production vector databases) so nearest-neighbor search doesn't
require comparing against every stored vector one by one. Persisted to disk at
`vectorstore/` (SQLite + binary index files) so it survives across sessions.

**Operational gotcha hit during this build**: `Chroma.from_documents` *appends*
rather than replacing when the `persist_directory` already has data. Running
ingestion multiple times without clearing the store first silently produced
duplicate chunks (879 → 5282 → 7040 across repeated runs). Root cause: Jupyter
notebook kernels held file locks on the Chroma SQLite/HNSW files, so even
attempts to delete the folder failed until both notebooks' kernels were
restarted. **Lesson**: ingestion should either (a) wipe `persist_directory`
before rebuilding, or (b) be idempotent (check for existing IDs before
inserting) — this project uses full-rebuild-from-clean as the operating
procedure for now.

### 3.6 Quality checks built into this project

**Retrieval sanity check** — one query, inspect results manually:
```python
vectorstore.similarity_search("What does car insurance cover?", k=3)
```

**Embedding space visualization** — PCA and t-SNE, 384D → 2D, colored by `doc_type`:
- PCA only explained **15.4%** of variance in 2D — expected; PCA is linear and
  high-dimensional sentence embeddings rarely compress well into 2 linear axes.
- t-SNE (non-linear, preserves local neighborhoods) showed employee and company
  chunks forming distinct visual clusters; contract and product chunks heavily
  overlapping — which makes sense, since contracts *are* largely about products.

**Important distinction (interview-relevant)**: t-SNE and PCA are **dimensionality
reduction techniques**, not clustering algorithms. Neither assigns group labels —
they only compress high-dimensional vectors into 2D for visualization. The
"clusters" visible in the plot come from the embedding model already having
placed semantically similar text near each other in the original 384D space;
the colors are pre-existing `doc_type` labels overlaid afterward for visual
validation, not something either algorithm produced.

**Quantitative cluster-quality metrics** (computed directly in 384D, not the
2D projection — more trustworthy than eyeballing a plot):
- **Silhouette score: 0.0388** — near 0 means categories overlap substantially
  in embedding space rather than forming tight, separated clusters (their scale:
  >0.5 well-separated, 0.2–0.5 some structure, <0.2 overlapping).
- **Intra-cluster cosine similarity** (higher = more internally coherent):
  company 0.41, product 0.34, employee 0.33, contract 0.31 — company docs are
  most self-similar (small, focused topic); contracts least (31 different
  contracts spanning 8 different products naturally vary a lot).
- **Outlier detection** — chunks farthest from their category's centroid,
  useful for spotting mistagged or oddly-generic content.

**Why a low silhouette score is not a bug**: it reflects real semantic overlap
in the source text (a contract chunk *should* resemble the product chunk it's
describing), not a flaw in the embedding model. Retrieval quality is judged by
the eval below, not by how visually separated categories look in a plot.

### 3.7 Retrieval evaluation (ground-truth eval)
A 12-question hand-built test set, each mapped to an expected keyword and
`doc_type`, tested at k=1/3/5 with **Hit Rate** and **MRR** (Mean Reciprocal
Rank — rewards the correct chunk appearing higher in the ranked results, not
just anywhere in the top-k).

**Real bug caught here**: the first eval run scored only **58.3%** hit rate.
Root cause was **not** a retrieval problem — the ground-truth question set had
typos matching product names to the wrong spelling (`CarIlm` instead of the
real `Carllm`, `InsuranceLLM` instead of the real `Insurellm`) — capital `I-l`
vs. lowercase `l-l`. Those strings never appeared anywhere in the actual
knowledge base, so the eval was testing against data that didn't exist.
**Lesson**: always suspect the test/eval data before concluding the system
under test is broken — a failing eval score doesn't automatically mean the
thing you're evaluating is at fault.

After fixing the typos: **100% hit rate @1/@3/@5, MRR = 1.0.** Metadata
filtering (restricting search to the expected `doc_type` before ranking) was
also tested and made **zero difference** to accuracy — meaningful finding: it
means unfiltered semantic search alone is already strong enough on this
dataset, so added filtering complexity isn't earning its keep here.

---

## 4. Retrieval + Generation pipeline (`chain.ipynb`)

### 4.1 Load the persisted vectorstore (no re-embedding)
```python
vectorstore = Chroma(persist_directory=VECTORSTORE_PATH, embedding_function=embeddings, collection_name="insurancellm")
```
Reuses the exact same embedding model as ingestion — **critical**: query
vectors and stored vectors must live in the same vector space, or distance
comparisons are meaningless.

### 4.2 Retriever — with a real fix applied

**Initial version** (`vectorstore.as_retriever(search_kwargs={"k": 5})`) always
returns exactly 5 chunks, regardless of whether all 5 are actually relevant.
**Problem found by manually inspecting retrieved chunks** (not by an automated
metric — visual inspection): for the query "who is David Kim," only the true
David Kim chunk was relevant; the other 4 were unrelated people/contracts that
happened to be the "next closest available" vectors, not meaningfully similar.

**Fix**: score-based relative filtering instead of a fixed top-k:
```python
def retrieve_relevant(question, k=5, gap=0.02):
    results = vectorstore.similarity_search_with_relevance_scores(question, k=k)
    best_score = results[0][1]
    return [doc for doc, score in results if (best_score - score) <= gap]
```
Keeps only chunks whose score is close to the best match, instead of padding
to a fixed count. On the David Kim query this cut 5 chunks down to 2, dropping
3 clearly irrelevant ones. `gap=0.02` was chosen empirically from inspecting
real score distributions (best match ≈ -0.0015, next real candidate ≈ -0.005,
clear irrelevant chunks ≈ -0.03 to -0.04) — a tunable hyperparameter, not a
universal constant.

**Interview-relevant framing**: this is "retrieval quality," a distinct concern
from "embedding quality" — even a well-trained embedding model will always
return *something* for top-k search; it's the caller's job to decide whether
"something" is good enough to use.

### 4.3 LLM connection
Originally configured for **DeepSeek** (`ChatOpenAI` with `base_url="https://api.deepseek.com"`
— works because DeepSeek's API is deliberately OpenAI-request-format-compatible).
Switched to **Google Gemini** (`ChatGoogleGenerativeAI`, model `gemini-flash-latest`)
after no DeepSeek key was available — Gemini has a genuinely free tier with no
credit card required. `temperature=0.2` — kept low deliberately, since the goal
is faithful reproduction of retrieved facts, not creative variation.

**Real issue hit**: `gemini-2.0-flash` reported `RESOURCE_EXHAUSTED` with
`limit: 0` on the free tier for this account/region, while `gemini-flash-latest`
worked immediately — free-tier quota availability differs per specific model
name/alias, confirmed by testing directly against the API with `curl` before
concluding it was a code problem.

**Second real issue**: Gemini's response `content` field sometimes returns a
list of content blocks (`[{"type": "text", "text": "...", ...}]`) rather than a
plain string, unlike OpenAI-style models. Fixed by normalizing both possible
shapes down to plain text before returning the answer.

### 4.4 Prompt template — the actual RAG grounding mechanism
```python
prompt = ChatPromptTemplate.from_template(
    """Answer the question using only the context below.
If the answer isn't in the context, say you don't know — do not make anything up.

Context: {context}
Question: {question}
Answer:"""
)
```
This sentence is what makes the system "RAG" rather than a plain chatbot with
extra text pasted in. Without an explicit instruction to refuse when the answer
isn't present, the LLM would blend retrieved context with its own general
training knowledge indistinguishably — defeating the purpose of grounding
answers in verifiable source documents.

**Verified working correctly, not just present**: asked "What does Carllm car
insurance cover?" — the knowledge base only contains marketing copy and B2B
contract terms for Carllm, no actual bullet list of coverage types (collision,
liability, etc.). The system correctly answered "I don't know" rather than
inventing a plausible-sounding coverage list. This is evidence the guardrail
works, not a bug — confirmed by manually inspecting the 5 retrieved chunks and
verifying none contained the requested information.

### 4.5 The chain — connecting retriever, prompt, and LLM
```python
def ask(question):
    docs = retrieve_relevant(question)
    context_text = format_docs(docs)          # join chunks into one text block
    filled_prompt = prompt.invoke({"context": context_text, "question": question})
    response = llm.invoke(filled_prompt)
    return extract_text(response.content)
```
Five sequential steps: retrieve → format into one block → fill the prompt
template → call the LLM → extract plain text from the response. (An LCEL/`|`-
piped version of this same logic also exists and is equivalent — the explicit
function form was used for teaching clarity; LCEL is idiomatic LangChain but
adds a layer of abstraction that obscures what's actually happening
step-by-step.)

---

## 5. Verified results

| Test | Result |
|---|---|
| Ingestion | 76 docs → 879 chunks → 879 embeddings stored, no duplication (after fixing the append-not-replace issue) |
| Retrieval eval (12 ground-truth questions) | 100% hit rate @1/@3/@5, MRR = 1.0 |
| Metadata filtering vs. unfiltered search | No difference in accuracy — unfiltered search already sufficient |
| End-to-end Q&A: DriveSmart contract | Correct, grounded, matches source almost verbatim |
| End-to-end Q&A: David Kim (employee) | Correct, and retrieval noise reduced from 5→2 chunks via relevance filtering |
| End-to-end Q&A: Carllm coverage details | Correctly refused to answer — data genuinely absent from knowledge base |

---

## 6. What's intentionally NOT built (be upfront about this if asked)

- **No incremental re-ingestion** — adding new documents currently requires a
  full rebuild of the vectorstore, not appending just the new/changed files.
  At small scale this is fine (seconds); at large scale it's wasteful.
- **No source citations in the final answer** — the answer text doesn't cite
  which document(s) it drew from; you have to separately inspect retrieved
  chunks to know. (Planned next step.)
- **No conversation memory** — every question is handled independently; there's
  no multi-turn context carried between questions.
- **Single embedding model, never benchmarked against alternatives** — no
  comparison against e.g. OpenAI/Voyage embeddings or a larger sentence-
  transformers model to see if retrieval quality improves.
- **No handling of non-text or very large documents** — only flat markdown
  files under one folder structure; no PDFs, tables, or images.

---

## 7. Likely interview questions and how to answer them

**"Walk me through your RAG pipeline."**
Two phases: offline ingestion (load → chunk → embed → store in Chroma) and
online retrieval+generation (embed the question → similarity search → filter
by relevance → build a grounded prompt → call an LLM). Mention the specific
chunk size/overlap and why.

**"How did you evaluate retrieval quality?"**
Built a 12-question ground-truth set mapping questions to expected
keywords/doc types, measured Hit Rate@k and MRR. Found and fixed a bug where
the eval set itself had typos not present anywhere in the source data — a
lesson in validating your test data before trusting a failing metric.

**"How do you prevent hallucination?"**
Explicit prompt instruction to answer only from provided context and say "I
don't know" otherwise. Verified this actually triggers correctly on a question
the knowledge base couldn't answer, not just assumed it would.

**"What would you improve with more time?"**
Source citations in answers, incremental ingestion instead of full rebuilds,
benchmarking alternative embedding models, adding conversation memory for
multi-turn use, and tightening or dynamically tuning the relevance-score gap
threshold in retrieval.

**"Why did retrieval sometimes return irrelevant chunks?"**
Plain top-k similarity search always returns exactly k results even if only
1-2 are truly relevant — it has no concept of "good enough." Fixed by scoring
all candidates and keeping only those within a relevance gap of the best
match, rather than blindly padding to a fixed count.

**"Why is your silhouette score so low — doesn't that mean your embeddings are bad?"**
No — silhouette score measures category separation, not retrieval quality.
Overlapping categories (e.g., contracts and products) reflect genuine semantic
overlap in the source text, not a flawed embedding space. Retrieval accuracy
(100% hit rate on the eval set) is the metric that actually matters for RAG;
the clustering metrics were an exploratory diagnostic, not a pass/fail gate.

**"PCA vs t-SNE — what's the difference and why use both?"**
Both are dimensionality reduction, not clustering — neither assigns labels.
PCA is linear and fast but only explained 15.4% of variance here, so it
under-represents structure. t-SNE is non-linear and preserves local
neighborhoods, giving a visually clearer (though not perfectly faithful) picture
of how categories relate — used as a qualitative sanity check, with the
silhouette score as the quantitative one.
