Intent Search API

FastAPI service that parses natural language shopping queries into structured intents and executes hybrid Elasticsearch search (kNN + keyword with RRF).

Setup

- Create virtualenv or use repo venv
- Install deps:

```
pip install -r requirements.txt
```

- Copy env and fill values:

```
cp .env.example .env
```

Run

- Local dev with auto-reload:

```
./scripts/run_local.sh
```

Service starts on http://localhost:8000

- Endpoint

- POST `/api/search`
  - Body: `{ "query": "suggest items for a toddler who loves to play" }` or `{ "search_text": "suggest items for a toddler who loves to play" }`
  - Returns `results` and `facets` (does intent parsing + ES hybrid search internally)

Notes

- Requires Elasticsearch index with `title_description_embeddings` vector and fields referenced in queries.
- Redis is optional but recommended for intent caching.

