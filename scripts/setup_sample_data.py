import os
import json
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer

from load_env import load_env_file
from index_mapping import mappings

def main():
    load_env_file()

    es_host = os.getenv("ES_HOST")
    es_api_key = os.getenv("ES_API_KEY")
    index_name = os.getenv("ES_PRODUCTS_INDEX", "products_demo")

    if not es_host or not es_api_key:
        raise RuntimeError("ES_HOST and ES_API_KEY must be set in your .env")

    es = Elasticsearch(hosts=[es_host], api_key=es_api_key, request_timeout=60)

    # Create index with mapping
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    es.indices.create(index=index_name, body={"mappings": mappings})

    # Load sample data
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_products.json")
    with open(os.path.abspath(data_path), "r") as f:
        docs = json.load(f)

    # Index sample docs
    for i, doc in enumerate(docs):
        es.index(index=index_name, id=doc.get("id", i + 1), document=doc)

    # Generate embeddings for description.long using SBERT
    model = SentenceTransformer("all-mpnet-base-v2")

    # Ensure the vector field exists (mapping already defines it)
    for i, doc in enumerate(docs):
        long_desc = (doc.get("description", {}) or {}).get("long", "")
        vector = model.encode(long_desc).tolist() if long_desc else None
        if vector:
            es.update(index=index_name, id=doc.get("id", i + 1), body={"doc": {"longDescriptionEmbeddings": vector}})

    print(f"Index '{index_name}' created with {len(docs)} sample docs and embeddings.")

if __name__ == "__main__":
    main()


