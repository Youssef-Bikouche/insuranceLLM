# Insurellm RAG Knowledge Assistant

A Retrieval-Augmented Generation (RAG) system built over a fictional insurance company's internal knowledge base — company info, product sheets, client contracts, and employee records. Ask a question, get an answer grounded in the actual source documents, with citations.

## How it works

1. **Ingestion** (`src/ingest.ipynb`) — loads 76 markdown documents, chunks them, embeds each chunk locally with `sentence-transformers/all-MiniLM-L6-v2`, and stores them in a Chroma vector database. Includes a 12-question retrieval evaluation (Hit Rate, MRR).
2. **Retrieval + Generation** (`src/chain.ipynb`) — embeds the user's question, retrieves the most relevant chunks with a relevance-score filter (drops low-relevance results instead of always returning a fixed top-k), and passes them to Gemini with a grounding prompt that explicitly refuses to answer when the retrieved context doesn't contain the answer.
3. **Embedding analysis** (`src/embedding_analysis.ipynb`) — PCA/t-SNE visualizations and quantitative cluster-quality metrics (silhouette score, intra/inter-cluster similarity) to sanity-check embedding quality.
4. **Chat UI** (`app.py`) — a Gradio web interface wrapping the same retrieval + generation pipeline, so you can ask questions without touching a notebook.

See [`PROJECT_NOTES.md`](PROJECT_NOTES.md) for a deeper write-up of the architecture, design decisions, and real issues hit and fixed during development.

## Stack

Python, LangChain, ChromaDB, `sentence-transformers`, Google Gemini (`langchain-google-genai`), Gradio.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt   # or install packages listed in the notebooks
```

Create a `.env` file in the project root with a [Google AI Studio](https://aistudio.google.com/apikey) API key:

```
GOOGLE_API_KEY=your_key_here
```

## Running it

1. Run `src/ingest.ipynb` top to bottom to build the vector store.
2. Run `src/chain.ipynb` to test retrieval and generation in a notebook, or launch the chat UI:

```bash
python app.py
```

Then open the local URL it prints (usually `http://127.0.0.1:7860`).

## Results

- **Retrieval**: 100% hit rate (@1, @3, @5) and MRR of 1.0 on a 12-question ground-truth evaluation set.
- **Grounding**: verified the system correctly declines to answer ("I don't know") when the retrieved context doesn't contain the requested information, instead of fabricating a plausible-sounding answer.

## Project structure

```
knowledge-base/        source documents (company, products, contracts, employees)
src/
  ingest.ipynb          load -> chunk -> embed -> store, + retrieval evaluation
  chain.ipynb           retrieval + generation chain, tested on real questions
  embedding_analysis.ipynb   embedding-space visualization and quality metrics
app.py                 Gradio chat UI
PROJECT_NOTES.md        architecture deep-dive and design-decision writeup
```
