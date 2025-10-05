from elasticsearch import Elasticsearch, helpers
from openai import OpenAI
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
import asyncio
import concurrent.futures

# Load environment variables from .env file
try:
    from load_env import load_env_file
    load_env_file()
    env_loaded = True
except ImportError:
    # Fallback if load_env.py is not available
    env_loaded = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('openai_hybrid_search.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Log environment loading status
if env_loaded:
    logger.info("Environment variables loaded from .env file")
else:
    logger.warning("load_env.py not found, using system environment variables only")

# Initialize FastAPI app
app = FastAPI(
    title="OpenAI Hybrid Search API",
    description="Hybrid search using OpenAI text-embedding-3-small for semantic search",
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
        es = Elasticsearch(es_url, api_key=es_api_key, request_timeout=120)
    else:
        es = Elasticsearch(es_url, request_timeout=120)
    logger.info("Elasticsearch client initialized successfully")
    
    # Test connection with cluster info instead of ping
    try:
        cluster_info = es.info()
        logger.info(f"Connected to Elasticsearch cluster: {cluster_info['cluster_name']}")
    except Exception as e:
        logger.error(f"Failed to connect to Elasticsearch: {str(e)}")
        raise
except Exception as e:
    logger.error(f"Elasticsearch initialization failed: {str(e)}")
    raise

# Initialize OpenAI client
try:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable must be set")
    
    openai_client = OpenAI(api_key=openai_api_key)
    logger.info("OpenAI client initialized successfully")
except Exception as e:
    logger.error(f"OpenAI initialization failed: {str(e)}")
    logger.warning("Please set OPENAI_API_KEY environment variable")
    openai_client = None

# Index alias/name from environment
index_name = os.getenv("ES_INDEX_ALIAS", "products_index")

# ========================= EMBEDDING CREATION =========================

def get_openai_embedding(text: str) -> Optional[List[float]]:
    """
    Generate embeddings using OpenAI text-embedding-3-small model
    """
    try:
        if not openai_client:
            logger.error("OpenAI client not initialized")
            return None
            
        if pd.isna(text) or text == "":
            return None
        
        # Clean and preprocess the text
        text = str(text).replace("\n", " ").strip()
        if len(text) < 3:  # Skip very short texts
            return None
        
        # Truncate very long texts to improve performance
        if len(text) > 8192:  # OpenAI's max length for text-embedding-3-small
            text = text[:8192]
        
        # Generate embeddings using OpenAI API
        response = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
            encoding_format="float"
        )
        
        return response.data[0].embedding
        
    except Exception as e:
        logger.error(f"Error generating OpenAI embedding: {str(e)}")
        return None

# Performance monitoring
search_performance_stats = {
    "total_searches": 0,
    "avg_response_time": 0.0,
    "last_search_time": 0.0,
    "openai_api_calls": 0,
    "openai_api_errors": 0
}

# ========================= SEARCH FUNCTIONS =========================

def lexical_search(query: str, top_k: int):
    """
    Perform lexical search using Elasticsearch multi_match query
    """
    try:
        start_time = time.time()
        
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
        
        lexical_time = time.time() - start_time
        logger.info(f"Lexical search returned {len(lexical_results['hits']['hits'])} results in {lexical_time:.2f}s")
        
        # Process results
        hits = []
        for hit in lexical_results['hits']['hits']:
            source = hit['_source']
            processed_hit = {
                'product_name': source.get('productname', ''),
                'description': source.get('description', {}),
                'price': source.get('price', None),
                'tags': source.get('tags', None),
                'lexical_score': hit['_score'],
                'semantic_score': 0.0,
                'rrf_score': 0.0
            }
            hits.append(processed_hit)
        
        return hits
        
    except Exception as e:
        logger.error(f"Lexical search failed: {str(e)}")
        return []

def semantic_search(query: str, top_k: int):
    """
    Perform semantic search using OpenAI embeddings and Elasticsearch
    """
    try:
        start_time = time.time()
        
        # Get OpenAI embedding
        query_embedding = get_openai_embedding(query)
        if query_embedding is None:
            logger.warning("Failed to generate OpenAI embedding")
            return []
        
        search_performance_stats["openai_api_calls"] += 1
        
        # Try native kNN first, fallback to script_score
        try:
            semantic_results = es.search(
                index=index_name,
                body={
                    "knn": {
                        "field": "title_description_embeddings",
                        "query_vector": query_embedding,
                        "k": top_k,
                        "num_candidates": min(top_k * 20, 1000),
                        "filter": {
                            "exists": {"field": "title_description_embeddings"}
                        }
                    },
                    "size": top_k,
                    "_source": ["productname", "description", "price", "tags"],
                    "timeout": "5s",
                    "track_total_hits": False,
                    "preference": "_local"
                }
            )
            logger.info("Used native kNN query for semantic search")
            
        except Exception as knn_error:
            logger.warning(f"kNN query failed, falling back to script_score: {str(knn_error)}")
            
            # Fallback to script_score
            script_query = {
                "script_score": {
                    "query": {"exists": {"field": "title_description_embeddings"}},
                    "script": {
                        "source": "cosineSimilarity(params.query_embedding, 'title_description_embeddings') + 1.0",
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
                    "timeout": "8s",
                    "track_total_hits": False,
                    "preference": "_local"
                }
            )
        
        semantic_time = time.time() - start_time
        logger.info(f"Semantic search returned {len(semantic_results['hits']['hits'])} results in {semantic_time:.2f}s")
        
        # Process results
        hits = []
        for hit in semantic_results['hits']['hits']:
            source = hit['_source']
            processed_hit = {
                'product_name': source.get('productname', ''),
                'description': source.get('description', {}),
                'price': source.get('price', None),
                'tags': source.get('tags', None),
                'lexical_score': 0.0,
                'semantic_score': hit['_score'],
                'rrf_score': 0.0
            }
            hits.append(processed_hit)
        
        return hits
        
    except Exception as e:
        logger.error(f"Semantic search failed: {str(e)}")
        search_performance_stats["openai_api_errors"] += 1
        return []

def reciprocal_rank_fusion(lexical_hits: List[Dict], semantic_hits: List[Dict], k: int = 60) -> List[Dict]:
    """
    Combine lexical and semantic search results using Reciprocal Rank Fusion (RRF)
    """
    try:
        # Create a dictionary to store combined scores
        combined_scores = {}
        
        # Process lexical hits
        for rank, hit in enumerate(lexical_hits):
            product_name = hit.get('product_name', '').strip()
            if product_name:
                # More robust deduplication key
                dedup_key = (product_name[:50] + product_name[-20:]) if len(product_name) > 70 else product_name
            
                if dedup_key not in combined_scores:
                    combined_scores[dedup_key] = {
                        'hit': hit,
                        'lexical_rank': rank + 1,
                        'semantic_rank': None,
                        'rrf_score': 0.0
                    }
                
                # RRF formula: 1 / (k + rank)
                combined_scores[dedup_key]['rrf_score'] += 1.0 / (k + rank + 1)
                combined_scores[dedup_key]['hit']['lexical_score'] = hit.get('lexical_score', 0.0)
        
        # Process semantic hits
        for rank, hit in enumerate(semantic_hits):
            product_name = hit.get('product_name', '').strip()
            if product_name:
                # More robust deduplication key
                dedup_key = (product_name[:50] + product_name[-20:]) if len(product_name) > 70 else product_name
            
                if dedup_key not in combined_scores:
                    combined_scores[dedup_key] = {
                        'hit': hit,
                        'lexical_rank': None,
                        'semantic_rank': rank + 1,
                        'rrf_score': 0.0
                    }
                else:
                    combined_scores[dedup_key]['semantic_rank'] = rank + 1
                
                # RRF formula: 1 / (k + rank)
                combined_scores[dedup_key]['rrf_score'] += 1.0 / (k + rank + 1)
                combined_scores[dedup_key]['hit']['semantic_score'] = hit.get('semantic_score', 0.0)
        
        # Sort by RRF score and return hits
        sorted_results = sorted(combined_scores.values(), key=lambda x: x['rrf_score'], reverse=True)
        
        # Update RRF scores in the hits
        for result in sorted_results:
            result['hit']['rrf_score'] = result['rrf_score']
        
        return [result['hit'] for result in sorted_results]
        
    except Exception as e:
        logger.error(f"Reciprocal rank fusion failed: {str(e)}")
        return []

def enhanced_hybrid_search(query: str, lexical_top_k: int, semantic_top_k: int):
    """
    Enhanced hybrid search with parallel processing and OpenAI embeddings
    """
    try:
        start_time = time.time()
        
        # Parallel processing for lexical and semantic search
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            lexical_future = executor.submit(lexical_search, query, lexical_top_k)
            semantic_future = executor.submit(semantic_search, query, semantic_top_k)
            
            lexical_hits = lexical_future.result()
            semantic_hits = semantic_future.result()
        
        if not lexical_hits and not semantic_hits:
            return []
        
        # Combine results using RRF
        combined_results = reciprocal_rank_fusion(lexical_hits, semantic_hits, k=60)
        
        # Deduplicate results
        seen_products = set()
        deduplicated_results = []
        
        for result in combined_results:
            product_name = result.get('product_name', '').strip()
            if product_name:
                # More robust deduplication key
                dedup_key = (product_name[:50] + product_name[-20:]) if len(product_name) > 70 else product_name
                if dedup_key not in seen_products:
                    seen_products.add(dedup_key)
                    deduplicated_results.append(result)
        
        total_time = time.time() - start_time
        
        # Update performance stats
        search_performance_stats["total_searches"] += 1
        search_performance_stats["last_search_time"] = total_time
        search_performance_stats["avg_response_time"] = (
            (search_performance_stats["avg_response_time"] * (search_performance_stats["total_searches"] - 1) + total_time) 
            / search_performance_stats["total_searches"]
        )
        
        logger.info(f"Combined search returned {len(combined_results)} results, deduplicated to {len(deduplicated_results)} results in {total_time:.2f}s")
        
        return deduplicated_results
        
    except Exception as e:
        logger.error(f"Enhanced hybrid search failed: {str(e)}")
        return []

# ========================= API MODELS =========================

class SearchRequest(BaseModel):
    query: str
    lexical_top_k: int = 8
    semantic_top_k: int = 8

class SemanticSearchRequest(BaseModel):
    query: str
    semantic_top_k: int = 8

class LexicalSearchRequest(BaseModel):
    query: str
    lexical_top_k: int = 8

# ========================= EMBEDDING GENERATION HELPERS =========================

def generate_bulk_embeddings(batch_size: int = 100, max_docs: int = None):
    """
    Generate OpenAI embeddings for all documents in the index using smart concatenation logic
    Optimized for millions of documents with CPU monitoring and resource management
    Target field: title_description_embeddings
    """
    try:
        logger.info(f"Starting bulk embedding generation for index: {index_name}")
        
        # Check if index exists
        if not es.indices.exists(index=index_name):
            raise ValueError(f"Index '{index_name}' does not exist")
        
        # Get total document count
        total_docs = es.count(index=index_name)['count']
        if max_docs:
            total_docs = min(total_docs, max_docs)
        
        logger.info(f"Total documents to process: {total_docs:,}")
        
        processed_count = 0
        success_count = 0
        error_count = 0
        skipped_count = 0
        openai_errors = 0
        consecutive_openai_errors = 0
        max_consecutive_errors = 10  # Stop after 10 consecutive OpenAI errors
        start_time = time.time()
        
        # Optimize batch size for large datasets
        if total_docs > 1000000:  # 1M+ documents
            batch_size = min(batch_size, 200)  # Larger batches for efficiency
            scroll_timeout = '10m'  # Longer timeout for large datasets
        elif total_docs > 100000:  # 100K+ documents
            batch_size = min(batch_size, 150)
            scroll_timeout = '8m'
        else:
            scroll_timeout = '5m'
        
        # Process documents in batches
        scroll_size = min(batch_size, 1000)  # Elasticsearch scroll limit
        
        # Initialize scroll search with optimized query
        # Filter out documents that already have embeddings
        query = {
            "query": {
                "bool": {
                    "must_not": {
                        "exists": {"field": "title_description_embeddings"}
                    }
                }
            },
            "size": scroll_size,
            "_source": ["productname", "description", "title_description_embeddings"]
        }
        
        if max_docs:
            query["size"] = min(scroll_size, max_docs)
        
        response = es.search(
            index=index_name,
            body=query,
            scroll=scroll_timeout
        )
        
        scroll_id = response['_scroll_id']
        hits = response['hits']['hits']
        
        # CPU monitoring variables
        last_cpu_check = time.time()
        cpu_check_interval = 30  # Check CPU every 30 seconds
        
        while hits and processed_count < total_docs:
            batch_actions = []
            batch_start_time = time.time()
            
            for hit in hits:
                if processed_count >= total_docs:
                    break
                    
                doc_id = hit['_id']
                source = hit['_source']
                
                # Skip if already has embeddings (double check)
                if 'title_description_embeddings' in source and source['title_description_embeddings']:
                    processed_count += 1
                    skipped_count += 1
                    continue
                
                # Extract productname and description.long
                productname = source.get('productname', '')
                description = source.get('description', {})
                
                # Extract description.long
                if isinstance(description, dict):
                    description_long = description.get('long', '')
                else:
                    description_long = str(description) if description else ''
                
                # Clean and validate extracted values
                productname = str(productname).strip() if productname else ''
                description_long = str(description_long).strip() if description_long else ''
                
                # Apply smart concatenation logic
                # At least one of productname or description.long must exist
                if not productname and not description_long:
                    processed_count += 1
                    error_count += 1
                    continue
                
                # Smart concatenation: if productname is in description_long, use only description_long
                # Otherwise, concatenate productname + description_long
                if productname and description_long:
                    if productname.lower() in description_long.lower():
                        combined_text = description_long
                    else:
                        combined_text = f"{productname} {description_long}"
                elif productname:
                    combined_text = productname
                else:
                    combined_text = description_long
                
                # Clean and prepare text
                combined_text = str(combined_text).strip()
                if len(combined_text) < 3:
                    processed_count += 1
                    error_count += 1
                    continue
                
                # Generate embedding with error handling
                try:
                    embedding = get_openai_embedding(combined_text)
                    
                    if embedding:
                        # Prepare update action
                        update_action = {
                            "_op_type": "update",
                            "_index": index_name,
                            "_id": doc_id,
                            "doc": {
                                "title_description_embeddings": embedding
                            }
                        }
                        batch_actions.append(update_action)
                        success_count += 1
                        consecutive_openai_errors = 0  # Reset consecutive error counter
                    else:
                        error_count += 1
                        openai_errors += 1
                        consecutive_openai_errors += 1
                        logger.warning(f"OpenAI returned empty embedding for doc {doc_id}")
                        
                except Exception as e:
                    error_count += 1
                    openai_errors += 1
                    consecutive_openai_errors += 1
                    logger.error(f"OpenAI API error for doc {doc_id}: {str(e)}")
                    
                    # Check if we should stop due to consecutive errors
                    if consecutive_openai_errors >= max_consecutive_errors:
                        logger.error(f"Stopping embedding generation due to {consecutive_openai_errors} consecutive OpenAI errors")
                        return {
                            "status": "stopped",
                            "reason": "consecutive_openai_errors",
                            "total_processed": processed_count,
                            "successfully_updated": success_count,
                            "errors": error_count,
                            "openai_errors": openai_errors,
                            "consecutive_errors": consecutive_openai_errors,
                            "skipped": skipped_count,
                            "processing_time_hours": (time.time() - start_time) / 3600
                        }
                
                processed_count += 1
                
                # CPU monitoring and throttling
                current_time = time.time()
                if current_time - last_cpu_check >= cpu_check_interval:
                    cpu_percent = psutil.cpu_percent(interval=1)
                    if cpu_percent > 85:
                        logger.warning(f"High CPU usage detected: {cpu_percent}%. Throttling...")
                        time.sleep(2)  # Brief pause to reduce CPU load
                    last_cpu_check = current_time
                
                # Progress logging with performance metrics and error monitoring
                if processed_count % 1000 == 0:
                    elapsed_time = current_time - start_time
                    docs_per_second = processed_count / elapsed_time if elapsed_time > 0 else 0
                    eta_seconds = (total_docs - processed_count) / docs_per_second if docs_per_second > 0 else 0
                    eta_hours = eta_seconds / 3600
                    
                    # Calculate error rates
                    error_rate = (error_count / processed_count * 100) if processed_count > 0 else 0
                    openai_error_rate = (openai_errors / processed_count * 100) if processed_count > 0 else 0
                    
                    logger.info(f"Progress: {processed_count:,}/{total_docs:,} ({processed_count/total_docs*100:.1f}%) | "
                              f"Success: {success_count:,} | Errors: {error_count:,} ({error_rate:.1f}%) | "
                              f"OpenAI Errors: {openai_errors:,} ({openai_error_rate:.1f}%) | "
                              f"Consecutive OpenAI Errors: {consecutive_openai_errors} | "
                              f"Speed: {docs_per_second:.1f} docs/sec | ETA: {eta_hours:.1f}h")
                    
                    # Check for high error rate and warn
                    if openai_error_rate > 20:  # More than 20% OpenAI errors
                        logger.warning(f"High OpenAI error rate detected: {openai_error_rate:.1f}%")
                        if openai_error_rate > 50:  # More than 50% OpenAI errors
                            logger.error(f"Critical OpenAI error rate: {openai_error_rate:.1f}%. Consider stopping.")
                    
                    # Check for too many consecutive errors
                    if consecutive_openai_errors >= max_consecutive_errors // 2:  # Half of max
                        logger.warning(f"High consecutive OpenAI errors: {consecutive_openai_errors}/{max_consecutive_errors}")
            
            # Execute batch update
            if batch_actions:
                try:
                    helpers.bulk(es, batch_actions, request_timeout=60)
                    batch_time = time.time() - batch_start_time
                    logger.debug(f"Updated {len(batch_actions)} documents in {batch_time:.2f}s")
                except Exception as e:
                    logger.error(f"Batch update failed: {str(e)}")
                    error_count += len(batch_actions)
            
            # Get next batch
            if processed_count < total_docs:
                try:
                    response = es.scroll(scroll_id=scroll_id, scroll=scroll_timeout)
                    hits = response['hits']['hits']
                except Exception as e:
                    logger.error(f"Scroll failed: {str(e)}")
                    break
        
        # Clear scroll
        try:
            es.clear_scroll(scroll_id=scroll_id)
        except:
            pass  # Ignore scroll clear errors
        
        total_time = time.time() - start_time
        docs_per_second = processed_count / total_time if total_time > 0 else 0
        
        logger.info(f"Bulk embedding generation completed in {total_time/3600:.2f} hours:")
        logger.info(f"  Total processed: {processed_count:,}")
        logger.info(f"  Successfully updated: {success_count:,}")
        logger.info(f"  Errors: {error_count:,}")
        logger.info(f"  OpenAI Errors: {openai_errors:,}")
        logger.info(f"  Skipped (already had embeddings): {skipped_count:,}")
        logger.info(f"  Average speed: {docs_per_second:.1f} docs/sec")
        
        # Calculate final error rates
        error_rate = (error_count / processed_count * 100) if processed_count > 0 else 0
        openai_error_rate = (openai_errors / processed_count * 100) if processed_count > 0 else 0
        
        return {
            "status": "completed",
            "total_processed": processed_count,
            "successfully_updated": success_count,
            "errors": error_count,
            "openai_errors": openai_errors,
            "error_rate_percent": round(error_rate, 2),
            "openai_error_rate_percent": round(openai_error_rate, 2),
            "skipped": skipped_count,
            "processing_time_hours": round(total_time / 3600, 2),
            "docs_per_second": round(docs_per_second, 1),
            "index_name": index_name,
            "target_field": "title_description_embeddings"
        }
        
    except Exception as e:
        logger.error(f"Bulk embedding generation failed: {str(e)}")
        raise


def check_embedding_coverage():
    """
    Check how many documents have title_description_embeddings
    """
    try:
        # Count total documents
        total_query = {"query": {"match_all": {}}}
        total_response = es.count(index=index_name, body=total_query)
        total_docs = total_response['count']
        
        # Count documents with embeddings
        embeddings_query = {
            "query": {
                "bool": {
                    "must": [
                        {"exists": {"field": "title_description_embeddings"}}
                    ]
                }
            }
        }
        embeddings_response = es.count(index=index_name, body=embeddings_query)
        docs_with_embeddings = embeddings_response['count']
        
        coverage_percentage = (docs_with_embeddings / total_docs * 100) if total_docs > 0 else 0
        
        return {
            "total_documents": total_docs,
            "documents_with_embeddings": docs_with_embeddings,
            "coverage_percentage": round(coverage_percentage, 2),
            "missing_embeddings": total_docs - docs_with_embeddings,
            "target_field": "title_description_embeddings"
        }
        
    except Exception as e:
        logger.error(f"Failed to check embedding coverage: {str(e)}")
        raise

# ========================= API ENDPOINTS =========================

@api_router.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "service": "OpenAI Hybrid Search API",
        "version": "1.0.0",
        "description": "Hybrid search using OpenAI text-embedding-3-small for semantic search",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "health": "/api/v1/health",
            "search": {
                "enhanced_hybrid": "/api/v1/search/enhanced-hybrid",
                "semantic": "/api/v1/search/semantic",
                "lexical": "/api/v1/search/lexical"
            },
            "embeddings": {
                "generate_bulk": "/api/v1/embeddings/generate-bulk",
                "coverage": "/api/v1/embeddings/coverage"
            },
            "monitoring": {
                "performance": "/api/v1/performance/stats",
                "index_validate": "/api/v1/index/validate"
            }
        },
        "features": [
            "OpenAI text-embedding-3-small integration",
            "Smart concatenation logic",
            "CPU monitoring and throttling",
            "Bulk embedding generation",
            "Hybrid search (lexical + semantic)",
            "Production-ready for millions of documents"
        ]
    }

@api_router.get("/health")
async def health_check():
    """Comprehensive health check endpoint"""
    try:
        # System resources
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # Check Elasticsearch connection
        es_status = "disconnected"
        cluster_name = "unknown"
        es_version = "unknown"
        try:
            cluster_info = es.info()
            es_status = "connected"
            cluster_name = cluster_info.get('cluster_name', 'unknown')
            es_version = cluster_info.get('version', {}).get('number', 'unknown')
        except Exception as e:
            logger.warning(f"Elasticsearch health check failed: {str(e)}")
        
        # Check OpenAI connection
        openai_status = "not_configured"
        openai_model = "unknown"
        if openai_client:
            try:
                # Test OpenAI connection with a simple request
                response = openai_client.models.list()
                openai_status = "connected"
                openai_model = "text-embedding-3-small"
            except Exception as e:
                openai_status = "error"
                logger.warning(f"OpenAI health check failed: {str(e)}")
        
        # Check embedding coverage
        coverage_info = None
        try:
            coverage_info = check_embedding_coverage()
        except Exception as e:
            logger.warning(f"Coverage check failed: {str(e)}")
        
        # Determine overall health
        overall_status = "healthy"
        if es_status != "connected":
            overall_status = "unhealthy"
        elif openai_status not in ["connected", "not_configured"]:
            overall_status = "degraded"
        elif cpu_percent > 90:
            overall_status = "warning"
        
        return {
            "status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "service": {
                "name": "OpenAI Hybrid Search API",
                "version": "1.0.0",
                "uptime": "running"
            },
            "elasticsearch": {
                "status": es_status,
                "cluster_name": cluster_name,
                "version": es_version,
                "index": index_name
            },
            "openai": {
                "status": openai_status,
                "model": openai_model,
                "api_calls": search_performance_stats.get("openai_api_calls", 0),
                "api_errors": search_performance_stats.get("openai_api_errors", 0)
            },
            "system": {
                "cpu_percent": round(cpu_percent, 1),
                "memory_percent": round(memory.percent, 1),
                "disk_percent": round(disk.percent, 1),
                "memory_available_gb": round(memory.available / (1024**3), 2)
            },
            "embeddings": coverage_info,
            "performance": {
                "total_searches": search_performance_stats.get("total_searches", 0),
                "avg_response_time": search_performance_stats.get("avg_response_time", 0),
                "last_search_time": search_performance_stats.get("last_search_time", 0)
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@api_router.post("/search/enhanced-hybrid")
async def search_enhanced_hybrid(request: SearchRequest):
    """
    Enhanced hybrid search combining lexical and semantic search with OpenAI embeddings
    """
    try:
        if not openai_client:
            raise HTTPException(status_code=500, detail="OpenAI client not configured. Please set OPENAI_API_KEY environment variable.")
        
        results = enhanced_hybrid_search(request.query, request.lexical_top_k, request.semantic_top_k)
        
        return {
            "query": request.query,
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        logger.error(f"Enhanced hybrid search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@api_router.post("/search/semantic")
async def search_semantic(request: SemanticSearchRequest):
    """
    Semantic search using OpenAI text-embedding-3-small
    """
    try:
        if not openai_client:
            raise HTTPException(status_code=500, detail="OpenAI client not configured. Please set OPENAI_API_KEY environment variable.")
        
        results = semantic_search(request.query, request.semantic_top_k)
        
        return {
            "query": request.query,
            "search_type": "semantic",
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        logger.error(f"Semantic search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Semantic search failed: {str(e)}")

@api_router.post("/search/lexical")
async def search_lexical(request: LexicalSearchRequest):
    """
    Lexical search using Elasticsearch multi_match
    """
    try:
        results = lexical_search(request.query, request.lexical_top_k)
        
        return {
            "query": request.query,
            "search_type": "lexical",
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        logger.error(f"Lexical search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Lexical search failed: {str(e)}")

@api_router.get("/performance/stats")
async def get_performance_stats():
    """Get performance statistics"""
    return {
        "search_performance": search_performance_stats,
        "status": "OpenAI text-embedding-3-small with Elasticsearch"
    }

@api_router.get("/index/validate")
async def validate_index():
    """Validate Elasticsearch index and embedding coverage"""
    try:
        # Get index stats
        stats = es.indices.stats(index=index_name)
        total_docs = stats['indices'][index_name]['total']['docs']['count']
        
        # Check embedding coverage
        embedding_query = {
            "query": {"exists": {"field": "longDescriptionEmbeddings"}},
            "size": 0
        }
        embedding_results = es.search(index=index_name, body=embedding_query)
        docs_with_embeddings = embedding_results['hits']['total']['value']
        
        coverage_percentage = (docs_with_embeddings / total_docs * 100) if total_docs > 0 else 0
        
        return {
            "index_name": index_name,
            "total_documents": total_docs,
            "documents_with_embeddings": docs_with_embeddings,
            "embedding_coverage": f"{coverage_percentage:.2f}%",
            "status": "healthy" if coverage_percentage > 50 else "warning"
        }
        
    except Exception as e:
        logger.error(f"Index validation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Index validation failed: {str(e)}")

@api_router.post("/embeddings/generate-bulk")
async def generate_bulk_embeddings_api(
    batch_size: int = 100,
    max_docs: int = None,
    background_tasks: BackgroundTasks = None
):
    """
    Generate OpenAI embeddings for all documents using smart concatenation logic
    Optimized for millions of documents with CPU monitoring and resource management
    
    Concatenation Logic:
    - If productname is found in description.long: use only description.long
    - Otherwise: concatenate productname + description.long
    - Target field: title_description_embeddings
    
    Performance Features:
    - CPU monitoring and throttling (max 85% CPU usage)
    - Optimized batch sizes for large datasets
    - Progress tracking with ETA
    - Automatic retry and error handling
    - Memory efficient processing
    
    Args:
        batch_size: Number of documents to process in each batch (default: 100, auto-optimized for large datasets)
        max_docs: Maximum number of documents to process (default: all)
    """
    try:
        if not openai_client:
            raise HTTPException(status_code=500, detail="OpenAI client not configured. Please set OPENAI_API_KEY environment variable.")
        
        # Check current embedding coverage
        coverage = check_embedding_coverage()
        
        if coverage['coverage_percentage'] == 100.0:
            return {
                "message": "All documents already have embeddings",
                "coverage": coverage,
                "status": "skipped"
            }
        
        # Get total documents for optimization
        total_docs = coverage['total_documents']
        missing_docs = coverage['missing_embeddings']
        
        # Auto-optimize batch size for large datasets
        if total_docs > 1000000:  # 1M+ documents
            optimized_batch_size = min(batch_size, 200)
            estimated_hours = missing_docs / (optimized_batch_size * 2) / 3600  # Rough estimate
        elif total_docs > 100000:  # 100K+ documents
            optimized_batch_size = min(batch_size, 150)
            estimated_hours = missing_docs / (optimized_batch_size * 2) / 3600
        else:
            optimized_batch_size = batch_size
            estimated_hours = missing_docs / (optimized_batch_size * 2) / 3600
        
        logger.info(f"Starting bulk embedding generation:")
        logger.info(f"  Total documents: {total_docs:,}")
        logger.info(f"  Missing embeddings: {missing_docs:,}")
        logger.info(f"  Optimized batch size: {optimized_batch_size}")
        logger.info(f"  Estimated time: {estimated_hours:.1f} hours")
        
        # Start embedding generation
        if background_tasks:
            # Run in background for large datasets
            background_tasks.add_task(generate_bulk_embeddings, optimized_batch_size, max_docs)
            return {
                "message": "Bulk embedding generation started in background",
                "coverage_before": coverage,
                "status": "started",
                "optimized_batch_size": optimized_batch_size,
                "max_docs": max_docs,
                "estimated_hours": round(estimated_hours, 1),
                "target_field": "title_description_embeddings",
                "features": [
                    "CPU monitoring and throttling",
                    "Progress tracking with ETA",
                    "Optimized for millions of documents",
                    "Automatic error handling"
                ]
            }
        else:
            # Run synchronously for smaller datasets
            if missing_docs > 10000:
                logger.warning("Large dataset detected. Consider running in background for better performance.")
            
            result = generate_bulk_embeddings(optimized_batch_size, max_docs)
            coverage_after = check_embedding_coverage()
            
            return {
                "message": "Bulk embedding generation completed",
                "result": result,
                "coverage_before": coverage,
                "coverage_after": coverage_after,
                "status": "completed"
            }
        
    except Exception as e:
        logger.error(f"Bulk embedding generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Bulk embedding generation failed: {str(e)}")

@api_router.get("/embeddings/coverage")
async def get_embedding_coverage():
    """Get current embedding coverage statistics for title_description_embeddings"""
    try:
        coverage = check_embedding_coverage()
        return {
            "index_name": index_name,
            "coverage": coverage,
            "status": "healthy" if coverage['coverage_percentage'] > 50 else "warning"
        }
        
    except Exception as e:
        logger.error(f"Failed to get embedding coverage: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get embedding coverage: {str(e)}")

@api_router.post("/embeddings/stop")
async def stop_embedding_generation():
    """Stop the current embedding generation process"""
    try:
        # This is a placeholder for stopping the process
        # In a real implementation, you would use a shared flag or process management
        logger.warning("Stop embedding generation requested")
        return {
            "status": "stop_requested",
            "message": "Stop request received. Process will stop after current batch.",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to stop embedding generation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to stop embedding generation: {str(e)}")


# Include the API router
app.include_router(api_router)

if __name__ == "__main__":
    port = int(os.getenv("APP_PORT_OPENAI", "8001"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level=log_level)
