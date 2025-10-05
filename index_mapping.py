# Example index mapping for hybrid search with long description embeddings
# Neutral, production-oriented mapping (no vendor-specific names)

mappings = {
    "properties": {
        "productname": {
            "type": "text",
            "analyzer": "iq_text_base"
        },
        "description": {
            "properties": {
                "long": {
                    "type": "text",
                    "analyzer": "iq_text_base"
                },
                "short": {
                    "type": "text",
                    "analyzer": "iq_text_base"
                }
            }
        },
        "price": {
            "properties": {
                "#text": {
                    "type": "text",
                    "analyzer": "iq_text_base"
                },
                "@currency": {
                    "type": "text",
                    "analyzer": "iq_text_base"
                }
            }
        },
        "longDescriptionEmbeddings": {
            "type": "dense_vector",
            "dims": 384,  # all-MiniLM-L6-v2 produces 384-dimensional vectors
            "index": True,
            "similarity": "cosine",
            "index_options": {
                "type": "int8_hnsw",
                "m": 16,
                "ef_construction": 100
            }
        }
    }
}
