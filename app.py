"""
Simple chat UI for the Insurellm RAG system.

Run with:
    ./venv/Scripts/python.exe app.py

Then open the local URL it prints (usually http://127.0.0.1:7860).

This is the same retrieval + generation pipeline built in src/chain.ipynb,
just wrapped in a Gradio chat interface instead of notebook cells.
"""

import os
import warnings

import gradio as gr
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

VECTORSTORE_PATH = "vectorstore"
api_key = os.getenv("GOOGLE_API_KEY")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=VECTORSTORE_PATH,
    embedding_function=embeddings,
    collection_name="insurancellm",
)

llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    google_api_key=api_key,
    temperature=0.2,
)

prompt = ChatPromptTemplate.from_template(
    """Answer the question using only the context below.
If the answer isn't in the context, say you don't know — do not make anything up.

Context:
{context}

Question: {question}

Answer:"""
)


def retrieve_relevant(question, k=5, gap=0.02):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        results = vectorstore.similarity_search_with_relevance_scores(question, k=k)

    if not results:
        return []

    best_score = results[0][1]
    kept_chunks = []
    for doc, score in results:
        if (best_score - score) <= gap:
            kept_chunks.append(doc)
    return kept_chunks


def format_docs(docs):
    texts = [doc.page_content for doc in docs]
    return "\n\n".join(texts)


def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)

    return str(content)


def ask(question):
    docs = retrieve_relevant(question)
    context_text = format_docs(docs)

    filled_prompt = prompt.invoke({"context": context_text, "question": question})
    response = llm.invoke(filled_prompt)
    answer = extract_text(response.content)

    source_files = [doc.metadata.get("source", "unknown").split("\\")[-1] for doc in docs]
    unique_sources = sorted(set(source_files))

    return answer, unique_sources


def chat_fn(message, history):
    answer, sources = ask(message)
    if sources:
        answer += "\n\n📚 **Sources:** " + ", ".join(sources)
    return answer


demo = gr.ChatInterface(
    fn=chat_fn,
    title="Insurellm Knowledge Assistant",
    description="Ask about Insurellm's products, contracts, employees, or company info.",
    examples=[
        "What does Carllm cover?",
        "Who is David Kim?",
        "What is the contract with DriveSmart Insurance about?",
    ],
)

if __name__ == "__main__":
    demo.launch()
