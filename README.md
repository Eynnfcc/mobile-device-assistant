# Mobile Device Assistant

A FastAPI service that searches a small phone catalog and extracts structured device details from text.

- **Hybrid search** combines BM25 (exact keywords such as "100W") with sentence embeddings (meaning), merged using Reciprocal Rank Fusion.
- **Extraction** uses an OpenAI model with a strict JSON schema, validated by Pydantic.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Search works without an API key. For `/extract`, copy `.env.example` to `.env` and put a real `OPENAI_API_KEY` in it.

## Run

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try it. The first start downloads the embedding model (`all-MiniLM-L6-v2`, about 90 MB).

| Endpoint | Body | Purpose |
|---|---|---|
| `GET /health` | – | Status check |
| `GET /devices` | – | Full catalog |
| `POST /search` | `{"query": "phone for gaming", "top_k": 3}` | Hybrid search |
| `POST /extract` | `{"text": "OnePlus 12 supports 100W fast charging."}` | Structured details |

`/extract` returns 503 if no API key is set and 502 if the OpenAI call fails.

## Tests

```
pip install pytest httpx
python -m pytest
```

The tests run offline, with fakes for the embedding model and OpenAI.

## Structure

```
app/
  main.py                 API routes and startup
  data/devices.py         Device catalog
  schema/device.py        Request, response and extraction models
  prompts/templates.py    Extraction prompt
  services/search.py      Hybrid search (rank fusion)
  services/extraction.py  OpenAI extraction
  utils/bm25_index.py     Keyword index
  utils/embeddings.py     Embedding index
tests/test_app.py
```
