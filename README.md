# RAG Student Assistant

Ask questions about your PDFs and get answers based on their content, with the source passages shown next to each answer. Everything runs locally with [Ollama](https://ollama.com): no API key, and no document leaves your machine.

## Features

- Query one or several PDFs at once, or restrict a question to some of them
- See the source passages and their similarity scores
- Tune the chunk size, overlap and number of sources from the interface
- Compare two retrievers: LangChain + Chroma, or a cosine index written from scratch
- Use it as a Streamlit app or from the command line

The interface is in French.

## How it works

```mermaid
flowchart LR
    A[PDF files] --> B[Text extraction]
    B --> C[Overlapping chunks]
    C --> D[Embeddings]
    D --> E[Similarity search]
    Q[Question] --> E
    E --> F[Prompt with sources]
    F --> G[Local LLM]
    G --> H[Answer]
```

If Chroma or the Ollama embeddings are unavailable, retrieval falls back to the cosine index, which uses the `all-MiniLM-L6-v2` sentence-transformers model.

## Getting started

You need Python 3.10+ and Ollama.

```bash
git clone https://github.com/Asmaelmn/rag-student-assistant.git
cd rag-student-assistant

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.2
ollama pull nomic-embed-text
```

Start the web app:

```bash
streamlit run main.py
```

Or ask a question from the terminal:

```bash
python -m app.cli --pdf data/samples/Rapport___Transformers.pdf --question "Quel est l'objectif du rapport ?"
```

## Configuration

Defaults live in `app/config.py`. Override them with environment variables; the command line also reads a `.env` file (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Model that writes the answers |
| `OLLAMA_EMBEDDING_MODEL` | `nomic-embed-text` | Embeddings used with Chroma |
| `RAG_CHUNK_SIZE` | `120` | Words per chunk |
| `RAG_OVERLAP` | `20` | Words shared by consecutive chunks |
| `RAG_TOP_K` | `3` | Passages given to the model |
| `RAG_USE_LANGCHAIN_CHROMA` | `true` | Set to `false` to use the cosine index |
| `RAG_VECTOR_STORE_DIR` | `data/vector_store` | Where Chroma writes its files |

## Project structure

```
├── main.py                 Streamlit interface
├── app/
│   ├── cli.py              Command-line interface
│   ├── config.py           Settings and environment variables
│   ├── pdf_parser.py       PDF text extraction
│   ├── chunker.py          Overlapping word chunks
│   ├── model_embedding.py  Sentence embeddings
│   ├── vector_store.py     In-memory cosine index
│   ├── retriever.py        Question embedding and search
│   ├── llm_handler.py      Prompts and model calls
│   └── pipeline.py         Full pipeline
├── tests/                  Unit tests
└── data/samples/           Example PDF
```

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

The tests use fake models, so they run without Ollama.

## Limitations

- Scanned PDFs are not supported, because there is no OCR step.
- Documents are re-indexed for every question, which is simple but slow on large files.
- Sources point to a document and a passage, not to a page number.

## License

[MIT](LICENSE)
