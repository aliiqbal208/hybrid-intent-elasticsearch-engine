import os
from elasticsearch import Elasticsearch
from load_env import load_env_file


def main():
    load_env_file()

    es_url = os.getenv("ES_URL")
    es_api_key = os.getenv("ES_API_KEY")
    index_name = os.getenv("ES_INDEX_ALIAS")

    if not es_url or not index_name:
        raise RuntimeError("ES_URL and ES_INDEX_ALIAS must be set in .env")

    if es_api_key:
        es = Elasticsearch(es_url, api_key=es_api_key, request_timeout=60)
    else:
        es = Elasticsearch(es_url, request_timeout=60)

    # Add vector field mapping for longDescriptionEmbeddings (SBERT, 384 dims)
    mapping_update = {
        "properties": {
            "longDescriptionEmbeddings": {
                "type": "dense_vector",
                "dims": 384,
                "index": True,
                "similarity": "cosine",
                "index_options": {"type": "int8_hnsw", "m": 16, "ef_construction": 100}
            }
        }
    }

    es.indices.put_mapping(index=index_name, body=mapping_update)
    print(f"Added 'longDescriptionEmbeddings' field to index '{index_name}'.")


if __name__ == "__main__":
    main()


