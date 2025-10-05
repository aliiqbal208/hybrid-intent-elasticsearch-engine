from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
from index_mapping import mappings
import pandas as pd
import os
import logging
import psutil
import time
from datetime import datetime
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import uvicorn

# Load environment variables from .env file
try:
    from load_env import load_env_file
    load_env_file()
except ImportError:
    # Fallback if load_env.py is not available
    pass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('hybrid_search.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Hybrid Search API",
    description="Hybrid search combining lexical, semantic, and long description search",
    version="1.0.0"
)

# Create API router with v1 prefix
from fastapi import APIRouter
api_router = APIRouter(prefix="/api/v1")

# Initialize Elasticsearch with environment variables (ES_URL preferred)
try:
    es_url = os.getenv("ES_URL")
    es_api_key = os.getenv("ES_API_KEY")
    if not es_url:
        raise ValueError("ES_URL environment variable must be set")

    if es_api_key:
        es = Elasticsearch(es_url, api_key=es_api_key, timeout=120)
    else:
        es = Elasticsearch(es_url, timeout=120)
    logger.info("Elasticsearch client initialized successfully")
    
    # Test connection with cluster info instead of ping
    try:
        cluster_info = es.info()
        logger.info(f"Successfully connected to Elasticsearch cluster: {cluster_info.get('cluster_name', 'Unknown')}")
    except Exception as conn_error:
        logger.warning(f"Initial connection test failed, but client initialized: {str(conn_error)}")
    
except Exception as e:
    logger.error(f"Failed to connect to Elasticsearch: {str(e)}")
    raise RuntimeError(f"Failed to connect to Elasticsearch: {str(e)}")

# ========================= RESOURCE MONITORING =========================

def get_system_resources():
    """Get current system resource usage"""
    try:
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        return {
            "cpu_percent": cpu_percent,
            "memory_percent": memory.percent,
            "memory_available_gb": memory.available / (1024**3),
            "memory_used_gb": memory.used / (1024**3)
        }
    except Exception as e:
        logger.warning(f"Could not get system resources: {e}")
        return {"cpu_percent": 0, "memory_percent": 0, "memory_available_gb": 0, "memory_used_gb": 0}

def get_adaptive_batch_size(base_batch_size=1000, max_cpu=80, max_memory=85):
    """Calculate adaptive batch size based on system resources"""
    resources = get_system_resources()
    cpu_percent = resources["cpu_percent"]
    memory_percent = resources["memory_percent"]
    
    # Reduce batch size if resources are high
    multiplier = 1.0
    if cpu_percent > max_cpu:
        multiplier *= 0.5
        logger.warning(f"High CPU usage ({cpu_percent}%), reducing batch size")
    elif cpu_percent > max_cpu * 0.8:
        multiplier *= 0.7
        logger.info(f"Moderate CPU usage ({cpu_percent}%), slightly reducing batch size")
    
    if memory_percent > max_memory:
        multiplier *= 0.3
        logger.warning(f"High memory usage ({memory_percent}%), significantly reducing batch size")
    elif memory_percent > max_memory * 0.8:
        multiplier *= 0.6
        logger.info(f"Moderate memory usage ({memory_percent}%), reducing batch size")
    
    adaptive_batch_size = max(50, int(base_batch_size * multiplier))
    logger.info(f"Adaptive batch size: {adaptive_batch_size} (CPU: {cpu_percent}%, Memory: {memory_percent}%)")
    return adaptive_batch_size

def should_pause_processing():
    """Check if processing should be paused due to high resource usage"""
    resources = get_system_resources()
    if resources["cpu_percent"] > 90 or resources["memory_percent"] > 95:
        logger.warning(f"High resource usage detected - CPU: {resources['cpu_percent']}%, Memory: {resources['memory_percent']}%")
        return True
    return False

# ========================= EMBEDDING CREATION =========================

# Initialize S-BERT model - Upgraded to more accurate model
model = SentenceTransformer("all-mpnet-base-v2")

# Performance monitoring
search_performance_stats = {
    "total_searches": 0,
    "avg_response_time": 0.0,
    "last_search_time": 0.0
}

# Function to get embeddings using S-BERT
def get_embedding(text):
    try:
        if pd.isna(text) or text == "":
            return None
        
        # Clean and preprocess the text
        text = str(text).replace("\n", " ").strip()
        if len(text) < 3:  # Skip very short texts
            return None
        
        # Truncate very long texts to improve performance
        if len(text) > 512:  # MPNet max length
            text = text[:512]
        
        # Generate embeddings with optimizations
        return model.encode(
            text, 
            convert_to_tensor=False,
            show_progress_bar=False,
            batch_size=1
        ).tolist()
    except Exception as e:
        logger.error(f"Error generating embedding: {str(e)}")
        return None

# Use the index alias/name from environment variable
index_name = os.getenv("ES_INDEX_ALIAS", "products_index")
logger.info(f"Target index name: {index_name}")

# ========================= VALIDATION FUNCTIONS =========================

def validate_elasticsearch_connection():
    """Validate Elasticsearch connection and basic functionality"""
    try:
        logger.info("Validating Elasticsearch connection...")
        
        # Log the client configuration for debugging
        logger.info(f"Elasticsearch client config: hosts={es_host}, api_version=8.x")
        
        # Test basic connection by trying to get cluster info instead of ping
        try:
            cluster_info = es.info()
            logger.info(f"Connected to Elasticsearch cluster: {cluster_info.get('cluster_name', 'Unknown')}")
            
            return {
                "status": "success",
                "connection": True,
                "cluster_name": cluster_info.get('cluster_name'),
                "version": cluster_info.get('version', {}).get('number'),
                "message": "Elasticsearch connection validated successfully"
            }
            
        except Exception as ping_error:
            logger.warning(f"First attempt failed, trying alternative connection test: {str(ping_error)}")
            
            # Alternative: try to get cluster health
            try:
                cluster_health = es.cluster.health()
                logger.info(f"Alternative connection test successful: {cluster_health.get('status', 'Unknown')}")
                
                return {
                    "status": "success",
                    "connection": True,
                    "cluster_name": cluster_health.get('cluster_name', 'Unknown'),
                    "cluster_status": cluster_health.get('status'),
                    "message": "Elasticsearch connection validated via cluster health"
                }
                
            except Exception as health_error:
                logger.error(f"Both connection methods failed: {str(health_error)}")
                
                # Check if it's a version compatibility issue
                if "media_type_header_exception" in str(health_error) or "compatible-with" in str(health_error):
                    # Try to get more details about the version mismatch
                    error_msg = str(health_error)
                    if "compatible-with=9" in error_msg:
                        return {
                            "status": "error",
                            "connection": False,
                            "error_type": "version_compatibility",
                            "message": f"Version compatibility issue: {str(health_error)}",
                            "suggestion": "Client is using version 9, but server expects 8 or 7. Try setting api_version='8.x'",
                            "client_version": "9.x (detected from error)",
                            "server_expected": "8.x or 7.x"
                        }
                    else:
                        return {
                            "status": "error",
                            "connection": False,
                            "error_type": "version_compatibility",
                            "message": f"Version compatibility issue: {str(health_error)}",
                            "suggestion": "Check API version compatibility between client and server"
                        }
                
                return {
                    "status": "error",
                    "connection": False,
                    "message": f"Cannot connect to Elasticsearch: {str(health_error)}"
                }
        
    except Exception as e:
        logger.error(f"Elasticsearch connection validation failed: {str(e)}")
        return {
            "status": "error",
            "connection": False,
            "message": f"Connection validation failed: {str(e)}"
        }

def validate_index_structure():
    """Validate the target index structure and content"""
    try:
        logger.info(f"Validating index structure for: {index_name}")
        
        # Check if index exists
        if not es.indices.exists(index=index_name):
            logger.warning(f"Index '{index_name}' does not exist")
            return {
                "status": "error",
                "index_exists": False,
                "message": f"Index '{index_name}' not found"
            }
        
        # Get index mapping
        mapping = es.indices.get_mapping(index=index_name)
        logger.info(f"Index mapping retrieved successfully")
        
        # Get index stats
        stats = es.indices.stats(index=index_name)
        doc_count = stats['indices'][index_name]['total']['docs']['count']
        logger.info(f"Index contains {doc_count} documents")
        
        # Get sample documents to analyze structure
        sample_response = es.search(
            index=index_name,
            body={"query": {"match_all": {}}, "size": 3}
        )
        
        sample_docs = sample_response['hits']['hits']
        field_analysis = {}
        
        if sample_docs:
            for doc in sample_docs:
                source = doc['_source']
                for field, value in source.items():
                    if field not in field_analysis:
                        field_analysis[field] = {
                            "type": type(value).__name__,
                            "sample_values": [],
                            "has_description_long": False
                        }
                    
                    if len(field_analysis[field]["sample_values"]) < 2:
                        field_analysis[field]["sample_values"].append(str(value)[:100])
                    
                    # Check for description.long structure
                    if field == "description" and isinstance(value, dict):
                        if "long" in value:
                            field_analysis[field]["has_description_long"] = True
                            field_analysis[field]["description_long_samples"] = [
                                str(value["long"])[:100] if value["long"] else "None"
                            ]
        
        return {
            "status": "success",
            "index_exists": True,
            "document_count": doc_count,
            "mapping": mapping[index_name]['mappings'],
            "field_analysis": field_analysis,
            "sample_documents": [doc['_source'] for doc in sample_docs],
            "message": f"Index structure validated successfully. Found {doc_count} documents."
        }
        
    except Exception as e:
        logger.error(f"Index structure validation failed: {str(e)}")
        return {
            "status": "error",
            "index_exists": False,
            "message": f"Index structure validation failed: {str(e)}"
        }

def validate_embedding_requirements():
    """Validate if the data meets requirements for creating embeddings"""
    try:
        logger.info("Validating embedding requirements...")
        
        # First validate index structure
        index_validation = validate_index_structure()
        if index_validation["status"] != "success":
            return index_validation
        
        # Check if embeddings already exist
        sample_response = es.search(
            index=index_name,
            body={
                "query": {"exists": {"field": "longDescriptionEmbeddings"}},
                "size": 1
            }
        )
        
        embeddings_exist = sample_response['hits']['total']['value'] > 0
        logger.info(f"Embeddings already exist: {embeddings_exist}")
        
        # Count documents with valid long descriptions
        valid_long_desc_query = {
            "query": {
                "bool": {
                    "must": [
                        {"exists": {"field": "description.long"}},
                        {"bool": {
                            "must_not": [
                                {"term": {"description.long": ""}},
                                {"term": {"description.long": None}}
                            ]
                        }}
                    ]
                }
            }
        }
        
        valid_docs_response = es.search(
            index=index_name,
            body={
                **valid_long_desc_query,
                "size": 0
            }
        )
        
        valid_docs_count = valid_docs_response['hits']['total']['value']
        logger.info(f"Documents with valid long descriptions: {valid_docs_count}")
        
        return {
            "status": "success",
            "embeddings_exist": embeddings_exist,
            "valid_long_descriptions": valid_docs_count,
            "can_create_embeddings": valid_docs_count > 0,
            "message": f"Embedding requirements validated. {valid_docs_count} documents can be processed."
        }
        
    except Exception as e:
        logger.error(f"Embedding requirements validation failed: {str(e)}")
        return {
            "status": "error",
            "message": f"Embedding requirements validation failed: {str(e)}"
        }

def get_system_status():
    """Get comprehensive system status"""
    try:
        logger.info("Getting comprehensive system status...")
        
        # Validate connection
        connection_status = validate_elasticsearch_connection()
        
        # Validate index
        index_status = validate_index_structure()
        
        # Validate embedding requirements
        embedding_status = validate_embedding_requirements()
        
        # Overall status
        overall_status = "healthy"
        if connection_status["status"] != "success":
            overall_status = "critical"
        elif index_status["status"] != "success":
            overall_status = "warning"
        elif embedding_status["status"] != "success":
            overall_status = "warning"
        
        return {
            "timestamp": datetime.now().isoformat(),
            "overall_status": overall_status,
            "connection": connection_status,
            "index": index_status,
            "embeddings": embedding_status,
            "environment": {
                "es_host": os.getenv("ES_HOST", "default"),
                "es_index": index_name,
                "api_key_configured": bool(os.getenv("ES_API_KEY"))
            }
        }
        
    except Exception as e:
        logger.error(f"System status check failed: {str(e)}")
        return {
            "timestamp": datetime.now().isoformat(),
            "overall_status": "error",
            "error": str(e)
        }

# Function to read existing data from Elasticsearch
def read_existing_data(limit=None):
    """Read existing data from Elasticsearch index"""
    try:
        logger.info(f"Reading data from index: {index_name}")
        
        # First check if index exists
        if not es.indices.exists(index=index_name):
            logger.error(f"Index '{index_name}' does not exist!")
            return []
        
        # Set size based on limit parameter
        size = limit if limit else 10000
        logger.info(f"Fetching up to {size} documents")
        
        # Get documents from the index
        query = {
            "query": {"match_all": {}},
            "size": size,
            "_source": ["product_name", "description", "price", "tags"]
        }
        
        logger.info("Executing search query...")
        response = es.search(index=index_name, body=query)
        documents = response['hits']['hits']
        
        logger.info(f"Found {len(documents)} existing documents")
        
        # Debug: Log first document structure if available
        if documents:
            logger.info("Sample document structure:")
            first_doc = documents[0]['_source']
            logger.info(f"Keys: {list(first_doc.keys())}")
            if 'description' in first_doc:
                logger.info(f"Description type: {type(first_doc['description'])}")
                if isinstance(first_doc['description'], dict):
                    logger.info(f"Description keys: {list(first_doc['description'].keys())}")
        else:
            logger.warning("No documents found in the index")
        
        return documents
        
    except Exception as e:
        logger.error(f"Error reading existing data: {str(e)}")
        logger.error(f"Full error details: {e}")
        return []

# Function to create embeddings for long descriptions and update existing index
def create_long_description_embeddings():
    """Create embeddings for long descriptions in existing index (limited to first 10 records)"""
    try:
        logger.info("Starting long description embedding creation (limited to first 10 records)...")
        
        # Read existing data (limit to 10 records)
        documents = read_existing_data(limit=10)
        
        if not documents:
            logger.warning("No documents found to update")
            return {"status": "error", "message": "No documents found"}
        
        logger.info(f"Processing {len(documents)} documents for embedding creation")
        
        # Prepare update actions
        update_actions = []
        processed_count = 0
        skipped_count = 0
        
        for i, doc in enumerate(documents):
            doc_id = doc['_id']
            source = doc['_source']
            
            logger.info(f"Processing document {i+1}/{len(documents)}: {doc_id}")
            
            # Get the description.long field
            description_long = None
            if 'description' in source and isinstance(source['description'], dict):
                if 'long' in source['description']:
                    long_desc = source['description']['long']
                    # Check if long description is not null, empty, or whitespace-only
                    if long_desc and isinstance(long_desc, str) and long_desc.strip():
                        description_long = long_desc
                        logger.info(f"Found valid long description (length: {len(long_desc)})")
                    else:
                        logger.info(f"Long description is empty or invalid: {long_desc}")
                else:
                    logger.info("No 'long' field found in description")
            else:
                logger.info("Description field not found or not a dict")
            
            # Create embedding for long description
            if description_long:
                long_desc_embedding = get_embedding(description_long)
                
                if long_desc_embedding is not None:
                    # Prepare update action
                    update_action = {
        "_index": index_name,
                        "_id": doc_id,
                        "_op_type": "update",
                        "doc": {
                            "longDescriptionEmbeddings": long_desc_embedding
                        }
                    }
                    
                    update_actions.append(update_action)
                    processed_count += 1
                    logger.info(f"Prepared embedding for document - Index: {index_name}, ID: {doc_id}")
                    print(f"✅ Generated embedding for - Index: {index_name}, ID: {doc_id}")
                else:
                    logger.warning(f"Failed to create embedding for document {doc_id}")
                    print(f"❌ Failed to create embedding for - Index: {index_name}, ID: {doc_id}")
                    skipped_count += 1
            else:
                logger.info(f"Skipping document {doc_id} - no valid long description")
                skipped_count += 1
        
        logger.info(f"Prepared {len(update_actions)} update actions, skipped {skipped_count}")
        
        # Execute bulk updates
        if update_actions:
            logger.info("Executing bulk updates...")
            
            # Check if the field mapping exists, if not, add it
            try:
                # Try to get current mapping
                current_mapping = es.indices.get_mapping(index=index_name)
                has_field = 'longDescriptionEmbeddings' in current_mapping[index_name]['mappings'].get('properties', {})
                
                if not has_field:
                    logger.warning("Field 'longDescriptionEmbeddings' not found in mapping. Adding field mapping...")
                    # Add the field mapping
                    es.indices.put_mapping(
                        index=index_name,
                        body={
                            "properties": {
                                "longDescriptionEmbeddings": {
                                    "type": "dense_vector",
                                    "dims": 384,
                                    "index": True,
                                    "similarity": "cosine"
                                }
                            }
                        }
                    )
                    logger.info("Successfully added field mapping for longDescriptionEmbeddings")
                
            except Exception as mapping_error:
                logger.warning(f"Could not update field mapping: {str(mapping_error)}")
            
            # Execute the bulk update
            helpers.bulk(es, update_actions)
            logger.info("Successfully updated documents with long description embeddings!")
            
            # Print summary of processed records
            print("\n" + "="*60)
            print("📊 EMBEDDING GENERATION SUMMARY")
            print("="*60)
            print(f"✅ Successfully processed: {processed_count} documents")
            print(f"❌ Skipped: {skipped_count} documents")
            print(f"📁 Total processed: {len(documents)} documents")
            print(f"🏷️  Index: {index_name}")
            print("\n📝 Records with embeddings generated:")
            for action in update_actions:
                print(f"   - Index: {action['_index']}, ID: {action['_id']}")
            print("="*60)
            
            return {
                "status": "success", 
                "message": f"Updated {processed_count} documents with long description embeddings",
                "processed": processed_count,
                "skipped": skipped_count,
                "total_processed": len(documents),
                "processed_records": [{"index": action['_index'], "id": action['_id']} for action in update_actions]
            }
        else:
            logger.warning("No embeddings created - no valid long descriptions found")
            return {
                "status": "warning", 
                "message": "No embeddings created - no valid long descriptions found",
                "processed": 0,
                "skipped": skipped_count,
                "total_processed": len(documents)
            }
        
    except Exception as e:
        error_msg = f"Error updating documents: {str(e)}"
        logger.error(error_msg)
        return {"status": "error", "message": error_msg}

# Function to create new index with updated mappings
def create_updated_index():
    """Create a new index with the updated mappings including longDescriptionEmbeddings"""
    try:
        new_index_name = f"{index_name}_with_embeddings"
        
        # Delete index if it exists
        if es.indices.exists(index=new_index_name):
            es.indices.delete(index=new_index_name)
        
        # Create new index with updated mappings
        es.indices.create(index=new_index_name, body={"mappings": mappings})
        print(f"New index '{new_index_name}' created successfully.")
        
        return new_index_name
        
    except Exception as e:
        print(f"Error creating updated index: {str(e)}")
        return None

# Function to migrate data to new index with embeddings
def migrate_data_with_embeddings():
    """Migrate data to new index with all embeddings"""
    try:
        print("Starting data migration with embeddings...")
        
        # Create new index
        new_index_name = create_updated_index()
        if not new_index_name:
            return {"status": "error", "message": "Failed to create new index"}
        
        # Read existing data
        documents = read_existing_data()
        
        if not documents:
            print("No documents found to migrate")
            return {"status": "error", "message": "No documents found"}
        
        # Prepare migration actions
        migration_actions = []
        processed_count = 0
        
        for doc in documents:
            doc_id = doc['_id']
            source = doc['_source']
            
            # Get description fields
            description_short = None
            description_long = None
            
            if 'description' in source:
                if isinstance(source['description'], dict):
                    if 'short' in source['description']:
                        short_desc = source['description']['short']
                        # Check if short description is not null, empty, or whitespace-only
                        if short_desc and isinstance(short_desc, str) and short_desc.strip():
                            description_short = short_desc
                    
                    if 'long' in source['description']:
                        long_desc = source['description']['long']
                        # Check if long description is not null, empty, or whitespace-only
                        if long_desc and isinstance(long_desc, str) and long_desc.strip():
                            description_long = long_desc
                else:
                    # If description is a string, treat it as short description
                    desc_str = source['description']
                    if desc_str and isinstance(desc_str, str) and desc_str.strip():
                        description_short = desc_str
            
            # Create embeddings
            short_desc_embedding = get_embedding(description_short)
            long_desc_embedding = get_embedding(description_long)
            
            # Prepare migration action
            migration_action = {
                "_index": new_index_name,
                "_id": doc_id,
        "_source": {
                    "productname": source.get("productname", ""),
                    "description": {
                        "long": description_long,
                        "short": description_short
                    },
                    "price": source.get("price", {}),
                    "longDescriptionEmbeddings": long_desc_embedding,
                },
            }
            
            migration_actions.append(migration_action)
            processed_count += 1
        
        print(f"Prepared {len(migration_actions)} migration actions")
        
        # Execute bulk migration
        if migration_actions:
            helpers.bulk(es, new_index_name, migration_actions)
            print(f"Successfully migrated data to '{new_index_name}' with embeddings!")
            
            return {
                "status": "success", 
                "message": f"Migrated {processed_count} documents to {new_index_name}",
                "new_index": new_index_name
            }
        
    except Exception as e:
        error_msg = f"Error migrating data: {str(e)}"
        print(error_msg)
        return {"status": "error", "message": error_msg}

# ========================= SEARCH FUNCTIONS =========================

### Lexical Search Function
def lexical_search(query: str, top_k: int):
    lexical_results = es.search(
        index=index_name,
        body={
            "query": {
                "bool": {
                    "should": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["productname^5", "description.long^2", "description.short"],
                                "type": "best_fields",
                                "fuzziness": "AUTO"
                            }
                        },
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["productname^3", "description.long^1", "description.short"],
                                "type": "phrase_prefix",
                                "boost": 0.5
                            }
                        }
                    ],
                    "minimum_should_match": 1
                }
            },
            "size": top_k,
            "_source": ["productname", "description", "price", "tags"],
            "timeout": "3s",
            "track_total_hits": False
        }
    )

    lexical_hits = lexical_results["hits"]["hits"]
    max_bm25_score = max([hit["_score"] for hit in lexical_hits], default=1.0)

    # Normalize lexical scores
    for hit in lexical_hits:
        hit["_normalized_score"] = hit["_score"] / max_bm25_score

    return lexical_hits

### Semantic Search Function
def semantic_search(query: str, top_k: int):
    try:
        # Generate embeddings for the query using S-BERT
        query_embedding = get_embedding(query)

        # Try native kNN query first (much faster), fallback to script_score if not supported
        try:
            # Use native kNN query with pre-filtering for better performance
            semantic_results = es.search(
                index=index_name,
                body={
                    "knn": {
                        "field": "longDescriptionEmbeddings",
                        "query_vector": query_embedding,
                        "k": top_k,
                        "num_candidates": min(top_k * 20, 1000),  # Limit candidates for better performance
                        "filter": {
                            "exists": {"field": "longDescriptionEmbeddings"}
                        }
                    },
                    "size": top_k,
                    "_source": ["productname", "description", "price", "tags"],
                    "timeout": "3s",
                    "track_total_hits": False,
                    "preference": "_local"  # Prefer local shards for faster response
                }
            )
            logger.info("Used native kNN query for semantic search")
        except Exception as knn_error:
            logger.warning(f"kNN query failed, falling back to script_score: {str(knn_error)}")
            # Fallback to script_score query
            script_query = {
                "script_score": {
                    "query": {"exists": {"field": "longDescriptionEmbeddings"}},
                    "script": {
                        "source": "cosineSimilarity(params.query_embedding, 'longDescriptionEmbeddings') + 1.0",
                        "params": {"query_embedding": query_embedding}
                    }
                }
            }

            semantic_results = es.search(
                index=index_name,
                body={
                    "query": script_query,
                    "size": top_k,
                    "_source": ["productname", "description", "price", "tags"],
                    "timeout": "4s",
                    "track_total_hits": False,
                    "preference": "_local"
                }
            )

        semantic_hits = semantic_results['hits']['hits']
        max_semantic_score = max([hit['_score'] for hit in semantic_hits], default=1.0)

        # Normalize semantic scores
        for hit in semantic_hits:
            hit['_normalized_score'] = hit['_score'] / max_semantic_score

        return semantic_hits
    except Exception as e:
        logger.error(f"Semantic search failed: {str(e)}")
        return []
# Combine lexical and semantic search results using Reciprocal Rank Fusion (RRF).
def reciprocal_rank_fusion(lexical_hits, semantic_hits, k=60):
    """
    k: The rank bias parameter (higher values reduce the impact of rank).
    """
    rrf_scores = {}

    # Process lexical results
    for rank, hit in enumerate(lexical_hits, start=1):
        doc_id = hit['_id']
        score = 1 / (k + rank)  # RRF
        if doc_id in rrf_scores:
            rrf_scores[doc_id]['rrf_score'] += score
        else:
            rrf_scores[doc_id] = {
                'product_name': hit['_source'].get('productname', ''),
                'description': hit['_source'].get('description', {}).get('long', ''),
                'lexical_score': hit['_normalized_score'],
                'semantic_score': 0,
                'rrf_score': score
            }

    # Process semantic results
    for rank, hit in enumerate(semantic_hits, start=1):
        doc_id = hit['_id']
        score = 1 / (k + rank)  # RRF formula
        if doc_id in rrf_scores:
            rrf_scores[doc_id]['rrf_score'] += score
            rrf_scores[doc_id]['semantic_score'] = hit['_normalized_score']
        else:
            rrf_scores[doc_id] = {
                'product_name': hit['_source'].get('productname', ''),
                'description': hit['_source'].get('description', {}).get('long', ''),
                'lexical_score': 0,
                'semantic_score': hit['_normalized_score'],
                'rrf_score': score
            }

    # Sort by the RRF score
    sorted_results = sorted(rrf_scores.values(), key=lambda x: x['rrf_score'], reverse=True)

    return sorted_results

### Hybrid Search Function
def hybrid_search(query: str, lexical_top_k, semantic_top_k):
    try:
        # Get lexical results (always works)
        lexical_hits = lexical_search(query, lexical_top_k)
        logger.info(f"Lexical search returned {len(lexical_hits)} results")
        
        # Get semantic results (only for documents with embeddings)
        semantic_hits = []
        try:
            semantic_hits = semantic_search(query, semantic_top_k)
            logger.info(f"Semantic search returned {len(semantic_hits)} results")
        except Exception as e:
            logger.warning(f"Semantic search failed: {str(e)}")
        
        # Combine using RRF
        if not lexical_hits and not semantic_hits:
            logger.warning("No search results found")
            return []
        
        combined_results = reciprocal_rank_fusion(lexical_hits, semantic_hits, k=60)
        logger.info(f"Hybrid search returned {len(combined_results)} results")
        
        return combined_results
        
    except Exception as e:
        logger.error(f"Hybrid search failed: {str(e)}")
        # Fallback to lexical search only
        try:
            lexical_hits = lexical_search(query, lexical_top_k)
            logger.info(f"Fallback lexical search returned {len(lexical_hits)} results")
            return [{
                'product_name': hit['_source'].get('productname', ''),
                'description': hit['_source'].get('description', {}).get('long', ''),
                'lexical_score': hit['_normalized_score'],
                'semantic_score': 0,
                'rrf_score': hit['_normalized_score']
            } for hit in lexical_hits]
        except Exception as fallback_error:
            logger.error(f"Fallback search also failed: {str(fallback_error)}")
            return []

### Enhanced Hybrid Search with Long Description
def enhanced_hybrid_search(query: str, lexical_top_k, semantic_top_k):
    try:
        import asyncio
        import concurrent.futures
        import time
        
        # Update performance stats
        search_performance_stats["total_searches"] += 1
        
        start_time = time.time()
        
        # Run lexical and semantic searches in parallel
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            # Submit both searches
            lexical_future = executor.submit(lexical_search, query, lexical_top_k)
            semantic_future = executor.submit(semantic_search, query, semantic_top_k)
            
            # Wait for both to complete
            lexical_hits = lexical_future.result()
            semantic_hits = semantic_future.result()
        
        lexical_time = time.time() - start_time
        logger.info(f"Lexical search returned {len(lexical_hits)} results in {lexical_time:.2f}s")
        logger.info(f"Semantic search returned {len(semantic_hits)} results")
        
        # Combine all results using RRF
        if not lexical_hits and not semantic_hits:
            logger.warning("No search results found")
            return []
        
        # Use RRF to combine lexical and semantic results
        combined_results = reciprocal_rank_fusion(lexical_hits, semantic_hits, k=60)
        
        # Deduplicate results by product name to avoid duplicates
        seen_products = set()
        deduplicated_results = []
        
        for result in combined_results:
            product_name = result.get('product_name', '').strip()
            # Use a more robust deduplication key (first 50 chars + last 20 chars)
            if product_name:
                dedup_key = (product_name[:50] + product_name[-20:]) if len(product_name) > 70 else product_name
                if dedup_key not in seen_products:
                    seen_products.add(dedup_key)
                    deduplicated_results.append(result)
        
        total_time = time.time() - start_time
        logger.info(f"Combined search returned {len(combined_results)} results, deduplicated to {len(deduplicated_results)} results in {total_time:.2f}s")
        
        # Update performance stats
        search_performance_stats["last_search_time"] = total_time
        search_performance_stats["avg_response_time"] = (
            (search_performance_stats["avg_response_time"] * (search_performance_stats["total_searches"] - 1) + total_time) 
            / search_performance_stats["total_searches"]
        )
        
        return deduplicated_results

    except Exception as e:
        logger.error(f"Enhanced hybrid search failed: {str(e)}")
        # Fallback to lexical search only
        try:
            lexical_hits = lexical_search(query, lexical_top_k)
            logger.info(f"Fallback lexical search returned {len(lexical_hits)} results")
            return [{
                'product_name': hit['_source'].get('productname', ''),
                'description': hit['_source'].get('description', {}).get('long', ''),
                'lexical_score': hit['_normalized_score'],
                'semantic_score': 0,
                'rrf_score': hit['_normalized_score']
            } for hit in lexical_hits]
        except Exception as fallback_error:
            logger.error(f"Fallback search also failed: {str(fallback_error)}")
            return []

# ========================= BULK PROCESSING FUNCTIONS =========================

def create_embeddings_in_batches(batch_size=1000, max_batches=None, start_from=0):
    """Create embeddings for documents that need them using scroll API with adaptive batching"""
    try:
        # Use adaptive batch sizing based on system resources
        adaptive_batch_size = get_adaptive_batch_size(batch_size)
        logger.info(f"Starting intelligent bulk embedding creation with adaptive batch size: {adaptive_batch_size} (requested: {batch_size})")
        
        # First, count documents that need embeddings
        count_query = {
            "query": {
                "bool": {
                    "must": [
                        {"exists": {"field": "description.long"}}
                    ],
                    "must_not": [
                        {"exists": {"field": "longDescriptionEmbeddings"}}
                    ]
                }
            }
        }
        
        count_response = es.count(index=index_name, body=count_query)
        documents_needing_embeddings = count_response['count']
        
        logger.info(f"Found {documents_needing_embeddings} documents that need embeddings")
        
        if documents_needing_embeddings == 0:
            return {
                "status": "success", 
                "message": "No documents need embeddings - all are already processed!",
                "total_processed": 0,
                "total_skipped": 0,
                "total_batches": 0
            }
        
        # Calculate total batches needed using adaptive batch size
        total_batches = (documents_needing_embeddings + adaptive_batch_size - 1) // adaptive_batch_size
        if max_batches:
            total_batches = min(total_batches, max_batches)
        
        logger.info(f"Will process {total_batches} batches of documents needing embeddings (adaptive batch size: {adaptive_batch_size})")
        
        # Process using scroll API
        total_processed = 0
        total_skipped = 0
        batch_results = []
        batch_num = 0
        
        # Initialize scroll
        scroll_query = {
            "query": {
                "bool": {
                    "must": [
                        {"exists": {"field": "description.long"}}
                    ],
                    "must_not": [
                        {"exists": {"field": "longDescriptionEmbeddings"}}
                    ]
                }
            },
            "_source": ["product_name", "description", "price", "tags"]
        }
        
        # Start scrolling with adaptive batch size
        scroll_response = es.search(
            index=index_name,
            query=scroll_query["query"],
            _source=scroll_query["_source"],
            scroll='5m',
            size=adaptive_batch_size
        )
        
        scroll_id = scroll_response['_scroll_id']
        
        try:
            while scroll_response['hits']['hits'] and batch_num < total_batches:
                batch_num += 1
                
                # Check system resources before processing each batch
                if should_pause_processing():
                    logger.warning("Pausing processing due to high resource usage. Waiting 30 seconds...")
                    time.sleep(30)
                    # Recalculate adaptive batch size
                    adaptive_batch_size = get_adaptive_batch_size(batch_size)
                    logger.info(f"Resuming with new adaptive batch size: {adaptive_batch_size}")
                
                logger.info(f"Processing batch {batch_num}/{total_batches} (batch size: {adaptive_batch_size})")
                
                # Process current batch
                batch_docs = scroll_response['hits']['hits']
                batch_result = process_batch_for_embeddings(batch_docs, batch_num)
                
                if batch_result["status"] == "success":
                    total_processed += batch_result["processed"]
                    total_skipped += batch_result["skipped"]
                    batch_results.append(batch_result)
                    
                    logger.info(f"Batch {batch_num} completed: {batch_result['processed']} processed, {batch_result['skipped']} skipped")
                    print(f"✅ Batch {batch_num}/{total_batches} completed: {batch_result['processed']} processed, {batch_result['skipped']} skipped")
                else:
                    logger.error(f"Batch {batch_num} failed: {batch_result['message']}")
                    print(f"❌ Batch {batch_num}/{total_batches} failed: {batch_result['message']}")
                
                # Get next batch
                scroll_response = es.scroll(scroll_id=scroll_id, scroll='5m')
                
        finally:
            # Clear scroll
            try:
                es.clear_scroll(scroll_id=scroll_id)
            except:
                pass
        
        # Summary
        print("\n" + "="*60)
        print("📊 INTELLIGENT BULK EMBEDDING GENERATION COMPLETE")
        print("="*60)
        print(f"✅ Total processed: {total_processed} documents")
        print(f"❌ Total skipped: {total_skipped} documents")
        print(f"📁 Total batches: {len(batch_results)}")
        print(f"🏷️  Index: {index_name}")
        print(f"🎯 Documents needing embeddings: {documents_needing_embeddings}")
        print("="*60)
        
        return {
            "status": "success",
            "message": f"Intelligent bulk embedding creation completed. Processed {total_processed} documents in {len(batch_results)} batches",
            "total_processed": total_processed,
            "total_skipped": total_skipped,
            "total_batches": len(batch_results),
            "batch_results": batch_results,
            "documents_needing_embeddings": documents_needing_embeddings
        }
        
    except Exception as e:
        error_msg = f"Error in intelligent bulk embedding creation: {str(e)}"
        logger.error(error_msg)
        return {"status": "error", "message": error_msg}

def create_embeddings_batch_range_impl(start_batch, end_batch, batch_size=1000):
    """Create embeddings for a specific range of batches"""
    try:
        logger.info(f"Processing batches {start_batch} to {end_batch} with batch size {batch_size}")
        
        total_processed = 0
        total_skipped = 0
        batch_results = []
        
        for batch_num in range(start_batch, end_batch + 1):
            logger.info(f"Processing batch {batch_num}")
            
            # Get documents for this batch
            from_index = batch_num * batch_size
            batch_docs = get_documents_batch(from_index, batch_size)
            
            if not batch_docs:
                logger.warning(f"No documents found in batch {batch_num}")
                continue
            
            # Process batch
            batch_result = process_batch_for_embeddings(batch_docs, batch_num)
            
            if batch_result["status"] == "success":
                total_processed += batch_result["processed"]
                total_skipped += batch_result["skipped"]
                batch_results.append(batch_result)
                
                logger.info(f"Batch {batch_num} completed: {batch_result['processed']} processed, {batch_result['skipped']} skipped")
                print(f"✅ Batch {batch_num} completed: {batch_result['processed']} processed, {batch_result['skipped']} skipped")
            else:
                logger.error(f"Batch {batch_num} failed: {batch_result['message']}")
                print(f"❌ Batch {batch_num} failed: {batch_result['message']}")
        
        return {
            "status": "success",
            "message": f"Batch range processing completed. Processed {total_processed} documents in {len(batch_results)} batches",
            "total_processed": total_processed,
            "total_skipped": total_skipped,
            "total_batches": len(batch_results),
            "batch_results": batch_results
        }
        
    except Exception as e:
        error_msg = f"Error in batch range processing: {str(e)}"
        logger.error(error_msg)
        return {"status": "error", "message": error_msg}

def get_documents_batch(from_index, batch_size):
    """Get a batch of documents starting from from_index"""
    try:
        query = {
            "query": {"match_all": {}},
            "from": from_index,
            "size": batch_size,
            "_source": ["product_name", "description", "price", "tags"]
        }
        
        response = es.search(index=index_name, body=query)
        return response['hits']['hits']
        
    except Exception as e:
        logger.error(f"Error fetching batch from {from_index}: {str(e)}")
        return []

def process_batch_for_embeddings(documents, batch_num):
    """Process a batch of documents for embeddings"""
    try:
        logger.info(f"Processing batch {batch_num} with {len(documents)} documents")
        
        # Prepare update actions
        update_actions = []
        processed_count = 0
        skipped_count = 0
        
        for doc in documents:
            doc_id = doc['_id']
            source = doc['_source']
            
            # Get the description.long field
            description_long = None
            if 'description' in source and isinstance(source['description'], dict):
                if 'long' in source['description']:
                    long_desc = source['description']['long']
                    if long_desc and isinstance(long_desc, str) and long_desc.strip():
                        description_long = long_desc
            
            # Create embedding for long description
            if description_long:
                long_desc_embedding = get_embedding(description_long)
                
                if long_desc_embedding is not None:
                    update_action = {
                        "_index": index_name,
                        "_id": doc_id,
                        "_op_type": "update",
                        "doc": {
                            "longDescriptionEmbeddings": long_desc_embedding
                        }
                    }
                    
                    update_actions.append(update_action)
                    processed_count += 1
                else:
                    skipped_count += 1
            else:
                skipped_count += 1
        
        # Execute bulk updates if any
        if update_actions:
            # Ensure field mapping exists
            ensure_field_mapping_exists()
            
            # Execute bulk update
            helpers.bulk(es, update_actions)
            logger.info(f"Batch {batch_num}: Successfully updated {processed_count} documents")
        
        return {
            "status": "success",
            "batch_num": batch_num,
            "processed": processed_count,
            "skipped": skipped_count,
            "total": len(documents)
        }
        
    except Exception as e:
        error_msg = f"Error processing batch {batch_num}: {str(e)}"
        logger.error(error_msg)
        return {"status": "error", "message": error_msg}

def ensure_field_mapping_exists():
    """Ensure the longDescriptionEmbeddings field mapping exists"""
    try:
        current_mapping = es.indices.get_mapping(index=index_name)
        has_field = 'longDescriptionEmbeddings' in current_mapping[index_name]['mappings'].get('properties', {})
        
        if not has_field:
            logger.info("Adding field mapping for longDescriptionEmbeddings...")
            es.indices.put_mapping(
                index=index_name,
                body={
                    "properties": {
                        "longDescriptionEmbeddings": {
                            "type": "dense_vector",
                            "dims": 384,
                            "index": True,
                            "similarity": "cosine"
                        }
                    }
                }
            )
            logger.info("Successfully added field mapping")
            
    except Exception as e:
        logger.warning(f"Could not update field mapping: {str(e)}")

# ========================= FASTAPI ENDPOINTS =========================

# Pydantic models for request/response
class SearchRequest(BaseModel):
    query: str
    lexical_top_k: int = 5
    semantic_top_k: int = 5

class SearchResult(BaseModel):
    product_name: str
    description: Optional[str]
    price: Optional[float]
    tags: Optional[str]
    lexical_score: float
    semantic_score: float
    rrf_score: float

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total_results: int

class EmbeddingResponse(BaseModel):
    status: str
    message: str
    new_index: Optional[str] = None
    total_processed: Optional[int] = None
    total_skipped: Optional[int] = None
    total_batches: Optional[int] = None
    documents_needing_embeddings: Optional[int] = None
    batch_results: Optional[List[Dict[str, Any]]] = None

# Resource monitoring endpoint
@api_router.get("/resources")
async def get_resources():
    """Get current system resource usage"""
    try:
        resources = get_system_resources()
        return {
            "timestamp": datetime.now().isoformat(),
            "resources": resources,
            "recommendations": {
                "suggested_batch_size": get_adaptive_batch_size(),
                "should_pause": should_pause_processing(),
                "status": "healthy" if resources["cpu_percent"] < 80 and resources["memory_percent"] < 85 else "warning"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting resources: {str(e)}")

# Health check endpoint
@api_router.get("/health")
async def health_check():
    """Basic health check endpoint"""
    try:
        logger.info("Health check requested")
        
        # Try to get cluster info instead of ping
        try:
            cluster_info = es.info()
            return {
                "status": "healthy", 
                "elasticsearch": "connected", 
                "cluster_name": cluster_info.get('cluster_name', 'Unknown'),
                "timestamp": datetime.now().isoformat()
            }
        except Exception as ping_error:
            # Alternative: try cluster health
            try:
                cluster_health = es.cluster.health()
                return {
                    "status": "healthy", 
                    "elasticsearch": "connected", 
                    "cluster_status": cluster_health.get('status', 'Unknown'),
                    "timestamp": datetime.now().isoformat()
                }
            except Exception as health_error:
                raise HTTPException(status_code=500, detail=f"Elasticsearch connection failed: {str(health_error)}")
                
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Elasticsearch connection failed: {str(e)}")

# System status endpoint
@api_router.get("/status")
async def system_status():
    """Get comprehensive system status"""
    logger.info("System status requested")
    return get_system_status()

# Validation endpoints
@api_router.get("/validate/connection")
async def validate_connection():
    """Validate Elasticsearch connection"""
    logger.info("Connection validation requested")
    return validate_elasticsearch_connection()

@api_router.get("/validate/index")
async def validate_index():
    """Validate index structure and content"""
    logger.info("Index validation requested")
    return validate_index_structure()

@api_router.get("/validate/embeddings")
async def validate_embeddings():
    """Validate embedding requirements"""
    logger.info("Embedding requirements validation requested")
    return validate_embedding_requirements()

# Get index info
@api_router.get("/index-info")
async def get_index_info():
    try:
        if es.indices.exists(index=index_name):
            index_stats = es.indices.stats(index=index_name)
            doc_count = es.count(index=index_name)['count']
            
            # Try to get a sample document to show structure
            sample_doc = None
            try:
                sample_response = es.search(
                    index=index_name,
                    body={"query": {"match_all": {}}, "size": 1}
                )
                if sample_response['hits']['hits']:
                    sample_doc = sample_response['hits']['hits'][0]['_source']
            except Exception as e:
                print(f"Error getting sample document: {e}")
            
            return {
                "index_name": index_name,
                "exists": True,
                "document_count": doc_count,
                "sample_document": sample_doc,
                "stats": index_stats
            }
        else:
            return {
                "index_name": index_name,
                "exists": False,
                "document_count": 0
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting index info: {str(e)}")

# Debug endpoint to test data reading
@api_router.get("/debug/read-data")
async def debug_read_data():
    """Debug endpoint to test data reading"""
    try:
        documents = read_existing_data()
        return {
            "total_documents": len(documents),
            "sample_documents": documents[:2] if documents else [],
            "index_name": index_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Debug read failed: {str(e)}")

# List all available indices
@api_router.get("/debug/list-indices")
async def list_indices():
    """List all available indices in Elasticsearch"""
    try:
        indices = es.cat.indices(format='json')
        return {
            "available_indices": indices,
            "current_target_index": index_name
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing indices: {str(e)}")

# Embedding coverage endpoint
@api_router.get("/embedding-coverage")
async def get_embedding_coverage():
    """Get information about embedding coverage in the index"""
    try:
        # Count total documents
        total_query = {"query": {"match_all": {}}}
        total_response = es.count(index=index_name, body=total_query)
        total_documents = total_response['count']
        
        # Count documents with embeddings
        embeddings_query = {"query": {"exists": {"field": "longDescriptionEmbeddings"}}}
        embeddings_response = es.count(index=index_name, body=embeddings_query)
        documents_with_embeddings = embeddings_response['count']
        
        # Count documents with long descriptions but no embeddings
        missing_embeddings_query = {
            "query": {
                "bool": {
                    "must": [
                        {"exists": {"field": "description.long"}}
                    ],
                    "must_not": [
                        {"exists": {"field": "longDescriptionEmbeddings"}}
                    ]
                }
            }
        }
        missing_response = es.count(index=index_name, body=missing_embeddings_query)
        documents_needing_embeddings = missing_response['count']
        
        coverage_percentage = (documents_with_embeddings / total_documents * 100) if total_documents > 0 else 0
        
        return {
            "total_documents": total_documents,
            "documents_with_embeddings": documents_with_embeddings,
            "documents_needing_embeddings": documents_needing_embeddings,
            "coverage_percentage": round(coverage_percentage, 2),
            "search_capability": {
                "lexical_search": "✅ Always available",
                "semantic_search": f"✅ Available for {documents_with_embeddings} documents",
                "hybrid_search": f"✅ Available with fallback",
                "enhanced_hybrid": f"✅ Available with fallback"
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting embedding coverage: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting embedding coverage: {str(e)}")

# Get first document from Elasticsearch
@api_router.get("/debug/first-document")
async def get_first_document():
    """Get the first document from the target index"""
    try:
        logger.info(f"Fetching first document from index: {index_name}")
        
        # Check if index exists
        if not es.indices.exists(index=index_name):
            raise HTTPException(status_code=404, detail=f"Index '{index_name}' not found")
        
        # Get the first document
        response = es.search(
            index=index_name,
            body={
                "query": {"match_all": {}},
                "size": 1
            }
        )
        
        if not response['hits']['hits']:
            return {
                "message": f"No documents found in index '{index_name}'",
                "index": index_name,
                "total_documents": 0
            }
        
        first_doc = response['hits']['hits'][0]
        
        return {
            "message": "First document retrieved successfully",
            "index": index_name,
            "total_documents": response['hits']['total']['value'],
            "document": {
                "id": first_doc['_id'],
                "score": first_doc['_score'],
                "source": first_doc['_source']
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching first document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching first document: {str(e)}")

# Performance monitoring endpoint
@api_router.get("/performance/stats")
async def get_performance_stats():
    """Get performance statistics"""
    return {
        "search_performance": search_performance_stats,
        "status": "No caching - direct Elasticsearch queries"
    }

# Get document by ID
@api_router.get("/debug/document/{doc_id}")
async def get_document_by_id(doc_id: str):
    """Get a specific document by its ID"""
    try:
        logger.info(f"Fetching document with ID: {doc_id} from index: {index_name}")
        
        # Check if index exists
        if not es.indices.exists(index=index_name):
            raise HTTPException(status_code=404, detail=f"Index '{index_name}' not found")
        
        # Get document by ID
        response = es.get(index=index_name, id=doc_id)
        
        return {
            "message": "Document retrieved successfully",
            "index": index_name,
            "document_id": doc_id,
            "document": {
                "id": response['_id'],
                "source": response['_source']
            }
        }
        
    except Exception as e:
        if "not_found" in str(e).lower():
            raise HTTPException(status_code=404, detail=f"Document with ID '{doc_id}' not found")
        logger.error(f"Error fetching document {doc_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error fetching document: {str(e)}")

# Create long description embeddings endpoint (limited to 10 records)
@api_router.post("/create-embeddings", response_model=EmbeddingResponse)
async def create_embeddings():
    """Create embeddings for long descriptions in existing index (limited to first 10 records)"""
    try:
        result = create_long_description_embeddings()
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating embeddings: {str(e)}")

# Create embeddings for all data (bulk processing) - OPTIMIZED FOR EC2
@api_router.post("/create-embeddings-bulk", response_model=EmbeddingResponse)
async def create_embeddings_bulk(
    batch_size: int = 1000,
    max_batches: int = None,
    start_from: int = 0,
    adaptive: bool = True
):
    """Create embeddings for all long descriptions in batches with EC2 optimization"""
    try:
        # Check system resources before starting
        resources = get_system_resources()
        logger.info(f"Starting bulk embedding creation - CPU: {resources['cpu_percent']}%, Memory: {resources['memory_percent']}%")
        
        if resources["cpu_percent"] > 95 or resources["memory_percent"] > 95:
            raise HTTPException(
                status_code=503, 
                detail=f"System resources too high to start processing. CPU: {resources['cpu_percent']}%, Memory: {resources['memory_percent']}%. Please try again later."
            )
        
        # Use adaptive batching if enabled
        if adaptive:
            suggested_batch_size = get_adaptive_batch_size(batch_size)
            logger.info(f"Adaptive batching enabled - Suggested batch size: {suggested_batch_size} (requested: {batch_size})")
            batch_size = suggested_batch_size
        
        logger.info(f"Starting bulk embedding creation - Batch size: {batch_size}, Max batches: {max_batches}, Start from: {start_from}")
        
        # Run the bulk operation in a thread pool to avoid blocking
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, create_embeddings_in_batches, batch_size, max_batches, start_from)
        
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        
        # Return proper response with all fields
        return EmbeddingResponse(
            status=result["status"],
            message=result["message"],
            total_processed=result.get("total_processed", 0),
            total_skipped=result.get("total_skipped", 0),
            total_batches=result.get("total_batches", 0),
            documents_needing_embeddings=result.get("documents_needing_embeddings", 0),
            batch_results=result.get("batch_results", [])
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in bulk embeddings endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error creating bulk embeddings: {str(e)}")

# Create embeddings only for documents that need them
@api_router.post("/create-embeddings-smart", response_model=EmbeddingResponse)
async def create_embeddings_smart(
    batch_size: int = 1000,
    max_batches: int = None
):
    """Smart endpoint: only process documents that need embeddings"""
    try:
        logger.info(f"Starting smart embedding creation - Batch size: {batch_size}, Max batches: {max_batches}")
        
        result = create_embeddings_in_batches(batch_size, max_batches, 0)
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating smart embeddings: {str(e)}")

# Create embeddings for specific batch range
@api_router.post("/create-embeddings-batch-range", response_model=EmbeddingResponse)
async def create_embeddings_batch_range(
    start_batch: int,
    end_batch: int,
    batch_size: int = 1000
):
    """Create embeddings for a specific range of batches"""
    try:
        logger.info(f"Starting batch range embedding creation - Batches {start_batch} to {end_batch}, Batch size: {batch_size}")
        
        result = create_embeddings_batch_range_impl(start_batch, end_batch, batch_size)
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating batch range embeddings: {str(e)}")

# Migrate data with embeddings endpoint
@api_router.post("/migrate-with-embeddings", response_model=EmbeddingResponse)
async def migrate_data():
    """Migrate data to new index with all embeddings"""
    try:
        result = migrate_data_with_embeddings()
        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error migrating data: {str(e)}")

# Lexical search endpoint
@api_router.post("/search/lexical")
async def search_lexical(request: SearchRequest):
    """Perform lexical search only"""
    try:
        results = lexical_search(request.query, request.lexical_top_k)
        return {
            "query": request.query,
            "search_type": "lexical",
            "results": results,
            "total_results": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lexical search failed: {str(e)}")

# Semantic search endpoint
@api_router.post("/search/semantic")
async def search_semantic(request: SearchRequest):
    """Perform semantic search only"""
    try:
        results = semantic_search(request.query, request.semantic_top_k)
        return {
            "query": request.query,
            "search_type": "semantic",
            "results": results,
            "total_results": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")

# Long description semantic search endpoint (deprecated - same as semantic search)
@api_router.post("/search/long-description")
async def search_long_description(request: SearchRequest):
    """Perform long description semantic search only (same as semantic search)"""
    try:
        # This is the same as semantic search since both use longDescriptionEmbeddings
        results = semantic_search(request.query, request.semantic_top_k)
        return {
            "query": request.query,
            "search_type": "long_description_semantic",
            "results": results,
            "total_results": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Long description search failed: {str(e)}")

# Hybrid search endpoint
@api_router.post("/search/hybrid", response_model=SearchResponse)
async def search_hybrid(request: SearchRequest):
    """Perform hybrid search combining lexical and semantic"""
    try:
        results = hybrid_search(request.query, request.lexical_top_k, request.semantic_top_k)
        
        # Convert to response format
        search_results = []
        for result in results:
            search_results.append(SearchResult(
                product_name=result['product_name'],
                description=result['description'],
                price=None,  # Add if available in your data
                tags=None,   # Add if available in your data
                lexical_score=result['lexical_score'],
                semantic_score=result['semantic_score'],
                rrf_score=result['rrf_score']
            ))
        
        return SearchResponse(
            query=request.query,
            results=search_results,
            total_results=len(search_results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hybrid search failed: {str(e)}")

# Enhanced hybrid search endpoint
@api_router.post("/search/enhanced-hybrid", response_model=SearchResponse)
async def search_enhanced_hybrid(request: SearchRequest):
    """Perform enhanced hybrid search combining lexical and semantic"""
    try:
        results = enhanced_hybrid_search(
            request.query, 
            request.lexical_top_k, 
            request.semantic_top_k
        )
        
        # Convert to response format
        search_results = []
        for result in results:
            search_results.append(SearchResult(
                product_name=result['product_name'],
                description=result['description'],
                price=None,  # Add if available in your data
                tags=None,   # Add if available in your data
                lexical_score=result['lexical_score'],
                semantic_score=result['semantic_score'],
                rrf_score=result['rrf_score']
            ))
        
        return SearchResponse(
            query=request.query,
            results=search_results,
            total_results=len(search_results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhanced hybrid search failed: {str(e)}")

# Main search endpoint (defaults to enhanced hybrid)
@api_router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Main search endpoint - performs enhanced hybrid search"""
    return await search_enhanced_hybrid(request)

# Include the API router in the main app
app.include_router(api_router)

# Root endpoint for API documentation
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Hybrid Search API v1.0.0",
        "docs": "/docs",
        "api_base": "/api/v1",
        "health": "/api/v1/health",
        "resources": "/api/v1/resources"
    }

if __name__ == "__main__":
    port = int(os.getenv("APP_PORT_LOCAL", "8001"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level=log_level)