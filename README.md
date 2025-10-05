# 🚀 Hybrid Search Platform (Server-Based)

Production-ready hybrid search for large product catalogs that blends fast keyword search (BM25) with AI semantic vector search, with graceful fallback when embeddings are missing. Server-based setup. No Docker required.

## ✨ Features
- Hybrid search: BM25 + vector kNN + Reciprocal Rank Fusion (RRF)
- Works at scale (millions of products) with partial embedding coverage
- Endpoints for search, validation, and bulk embedding creation
- Server-based run (uvicorn) with simple `.env` configuration

## 📦 Project Layout
```
README.md
requirements.txt
load_env.py
index_mapping.py
hybrid-search.py          # SBERT-based semantic hybrid search API (default)
openai-hybrid-search.py   # OpenAI-embeddings variant (optional)
start_server.sh           # Convenience launcher
scripts/
  setup_sample_data.py    # Create index, ingest sample data, generate embeddings
data/
  sample_products.json    # Minimal demo dataset
```

## ✅ Prerequisites
- Python 3.10+
- An Elasticsearch 8.x server you can reach (managed service or local install)

## 🔐 Environment
Create your `.env` from the template and edit values.
```bash
cp .env.example .env
```

Key variables:
- `ES_URL` (e.g., https://your-es-host:9200)
- `ES_API_KEY` (optional Base64 API key)
- `ES_INDEX_ALIAS` (e.g., products_demo or your live alias)
- Optional for OpenAI variant: `OPENAI_API_KEY`

## 🛠️ Install
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 🗂️ Seed Sample Data (optional demo)
This will create the index with proper mapping and ingest a few demo products, then generate embeddings.
```bash
python scripts/setup_sample_data.py
```

## ▶️ Run the API (server-based)
SBERT-based service (no external AI key required):
```bash
python hybrid-search.py
```

OpenAI-embeddings service (optional):
```bash
python openai-hybrid-search.py
```

Default port is 8001. Docs at `/docs`.

## 🔍 Key Endpoints (prefix: /api/v1)
- `GET /health` — system health
- `GET /resources` — resource snapshot (SBERT service)
- `GET /status` — comprehensive status (SBERT service)
- `GET /index-info` — index diagnostics (SBERT service)
- `POST /search` — enhanced hybrid search
- `POST /search/lexical` — BM25 only
- `POST /search/semantic` — Vector only
- `POST /create-embeddings` — create a few embeddings (SBERT service)
- `POST /create-embeddings-bulk` — bulk embeddings (SBERT service)

## 🧠 How It Works (brief)
1) Clean the query and compute the vector (SBERT/OpenAI)
2) Run BM25 and vector kNN in parallel
3) Fuse results with RRF and deduplicate
4) Fallback to BM25 if embeddings missing/unavailable

## 📈 Scaling Notes
- Vector field `longDescriptionEmbeddings` uses HNSW with cosine similarity
- Bulk embedding endpoints include adaptive batching and resource checks
- Works with partial coverage; hybrid still returns high-quality results

## 🧪 Quick Test
```bash
curl -X POST "http://localhost:8001/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "wireless headphones", "lexical_top_k": 5, "semantic_top_k": 5}'
```

## 🔮 Roadmap (future ideas)
- Personalization and re-ranking based on user behavior
- Faceted filtering (price, brand, category) and aggregations
- Analytics + A/B testing for ranking strategies
- Multi-language support and model upgrades
- Offline embedding pipeline + scheduler

## 📄 License
MIT

— Happy searching!