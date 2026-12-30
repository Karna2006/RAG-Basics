# RAG Basics

Retrieval-Augmented Generation (RAG) built up from first principles in three Colab notebooks. The series starts with a plain NumPy retriever, moves to a LangChain + Chroma pipeline served over FastAPI with streaming, and then visualises what the embeddings actually capture.

## Notebooks

| Notebook | What it covers | Open |
|----------|----------------|------|
| [`Rag.ipynb`](Rag.ipynb) | RAG from scratch: PDF → text (PyMuPDF) → chunks → embeddings → cosine-similarity top-k → grounded answer. Built with the OpenAI API first, then with local `sentence-transformers` and Gemini. Compares **fixed-size, sentence-based and recursive** chunking on the same queries. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karna2006/RAG-Basics/blob/main/Rag.ipynb) |
| [`Langchain.ipynb`](Langchain.ipynb) | The same pipeline rebuilt with LangChain: custom `Embeddings` wrapper for `all-MiniLM-L6-v2`, a custom Gemini `BaseLLM`, Chroma vector store and an LCEL chain (`retriever │ prompt │ llm │ parser`). Then packages it as a **FastAPI service** (`/upload`, `/query` with token streaming, `/health`), exposed through ngrok. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karna2006/RAG-Basics/blob/main/Langchain.ipynb) |
| [`Rag_visualize.ipynb`](Rag_visualize.ipynb) | Embedding visualisation: projects chunk embeddings from `all-MiniLM-L6-v2` and `all-mpnet-base-v2` to 2-D with UMAP, and draws interactive Plotly scatter plots plus cosine-similarity heatmaps to compare the two models. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karna2006/RAG-Basics/blob/main/Rag_visualize.ipynb) |

## Pipeline

```
PDF ──► PyMuPDF text ──► chunker ──► sentence-transformers ──► vector index
                                                                   │
question ──► embed ──► top-k similar chunks ───────────────────────┘
                              │
                              ▼
                 prompt(context + question) ──► LLM ──► answer
```

## Tech

Python · PyMuPDF · sentence-transformers · NumPy · LangChain (LCEL) · ChromaDB · Google Gemini · OpenAI · FastAPI · ngrok · UMAP · Plotly

## Running

Each notebook is self-contained and written for Google Colab:

1. Click an **Open in Colab** badge above.
2. Add your API key in Colab's **Secrets** panel (`GEMINI_API_KEY`, or `OPENAI_API_KEY` for the first section of `Rag.ipynb`). The notebooks read it with `google.colab.userdata`.
3. Run the cells and upload any PDF when prompted.

For `Langchain.ipynb`'s public endpoint you also need an [ngrok auth token](https://dashboard.ngrok.com/get-started/your-authtoken).

## Next step

The FastAPI service from `Langchain.ipynb` grew into a standalone project: **[doc-chat-api](https://github.com/Karna2006/doc-chat-api)**, a multi-tenant RAG backend using Pinecone, Docker and tests.
