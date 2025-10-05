from __future__ import annotations

from typing import Any, Dict, List

import json
import logging
import re
from fastapi import APIRouter

from .clients import get_elasticsearch, get_openai, get_redis
from .constants import OCCASION_MAPPINGS, RELATIONSHIP_MAPPINGS
from .intent_models import SearchRequest, SearchResponse
from .settings import settings


router = APIRouter(prefix="/search", tags=["search"])
logger = logging.getLogger(__name__)


def _build_filters_from_context(parsed_context: Dict[str, Any], query_text: str) -> Dict[str, Any]:
    """Build ES filters strictly from the single OpenAI-parsed context payload."""
    intent = parsed_context.get("intent", "search")
    filters = parsed_context.get("filters", {}) or {}
    age_min = parsed_context.get("age_min")
    age_max = parsed_context.get("age_max")
    gender = parsed_context.get("gender")
    interests = parsed_context.get("interests") or []
    lifestyle_categories = parsed_context.get("lifestyle_categories") or []
    lifestyle_keywords = parsed_context.get("lifestyle_keywords") or []
    exclude_categories = parsed_context.get("exclude_categories") or []
    relationship_term = (parsed_context.get("relationship") or "").strip().lower()
    occasion = parsed_context.get("occasion")
    price_preference = parsed_context.get("price_preference")

    # Enrich gender/age using relationship, if OpenAI returned one
    if relationship_term and relationship_term in RELATIONSHIP_MAPPINGS:
        rel = RELATIONSHIP_MAPPINGS[relationship_term]
        if not gender and rel.get("gender"):
            gender = rel["gender"]
        if age_min is None and rel.get("age_min") is not None:
            age_min = rel["age_min"]
        if age_max is None and rel.get("age_max") is not None:
            age_max = rel["age_max"]

    bool_filter: Dict[str, Any] = {"bool": {"must": [], "should": [], "filter": []}}

    # Age filters
    if age_min is not None or age_max is not None:
        if age_max is not None:
            bool_filter["bool"]["must"].append({"range": {"start_age": {"lte": age_max}}})
        if age_min is not None:
            bool_filter["bool"]["must"].append({"range": {"end_age": {"gte": age_min}}})

    # Gender filter
    if gender:
        bool_filter["bool"]["filter"].append({"term": {"gender": gender}})

    # Basic filters
    if "category" in filters and filters["category"]:
        bool_filter["bool"]["filter"].append({"terms": {"category.primary.enum": [filters["category"]]}})
    if "brand" in filters and filters["brand"]:
        bool_filter["bool"]["filter"].append({"terms": {"brand.enum": [filters["brand"]]}})
    if "price_min" in filters or "price_max" in filters:
        price: Dict[str, Any] = {}
        if filters.get("price_min") is not None:
            price["gte"] = filters["price_min"]
        if filters.get("price_max") is not None:
            price["lte"] = filters["price_max"]
        if price:  # Only add if we have at least one price constraint
            bool_filter["bool"]["filter"].append({"range": {"actualPrice": price}})

    # Exclusions from OpenAI
    if exclude_categories:
        bool_filter["bool"].setdefault("must_not", [])
        exclude_mapping = {
            "kids": [
                {"terms": {"category.primary.enum": ["Toys", "Kids", "Baby"]}},
                {"terms": {"keywords.enum": ["kids", "children", "toddler", "baby"]}},
                {"range": {"end_age": {"lte": 12}}},
                {"multi_match": {
                    "query": "kids kid children child toddler baby play set toy toys",
                    "fields": ["productname^3", "description.long^2", "keywords"],
                    "type": "best_fields",
                    "operator": "or"
                }}
            ],
            "adult-only": [
                {"terms": {"category.primary.enum": ["Alcohol", "Tobacco", "Adult"]}},
                {"terms": {"keywords.enum": ["adult", "mature", "professional", "business"]}},
                {"range": {"start_age": {"gte": 18}}}
            ],
            "senior-specific": [
                {"terms": {"keywords.enum": ["senior", "elderly", "old"]}},
                {"range": {"start_age": {"gte": 60}}}
            ]
        }
        for exclude_cat in exclude_categories:
            if exclude_cat in exclude_mapping:
                bool_filter["bool"]["must_not"].extend(exclude_mapping[exclude_cat])

    # Interest and lifestyle boosts (soft)
    if interests and len(interests) > 0:
        bool_filter["bool"]["should"].append({"terms": {"keywords.enum": interests, "boost": 1.5}})
    if lifestyle_keywords and len(lifestyle_keywords) > 0:
        bool_filter["bool"]["should"].append({"terms": {"keywords.enum": lifestyle_keywords, "boost": 2.0}})

    if lifestyle_categories:
        lifestyle_category_mapping = {
            "sports": ["Sports", "Fitness", "Outdoor"],
            "tech": ["Electronics", "Computers", "Gadgets"],
            "fashion": ["Fashion", "Clothing", "Accessories"],
            "beauty": ["Beauty", "Health", "Personal Care"],
            "home": ["Home & Garden", "Furniture", "Kitchen"],
            "hobby": ["Books", "Music", "Arts & Crafts"],
            "professional": ["Office", "Business", "Professional"]
        }
        relevant_categories = set()
        for lifestyle in lifestyle_categories:
            if lifestyle in lifestyle_category_mapping:
                relevant_categories.update(lifestyle_category_mapping[lifestyle])
        if relevant_categories:
            bool_filter["bool"]["should"].append({
                "terms": {"category.primary.enum": list(relevant_categories), "boost": 2.5}
            })

    # Occasion boost
    if occasion and occasion.strip():
        bool_filter["bool"]["should"].append({"terms": {"keywords.enum": [occasion], "boost": 1.5}})

    # Price preference boost
    if price_preference:
        price_boosts = {
            "budget": {"range": {"actualPrice": {"lte": 50, "boost": 1.5}}},
            "mid-range": {"range": {"actualPrice": {"gte": 50, "lte": 200, "boost": 1.5}}},
            "premium": {"range": {"actualPrice": {"gte": 200, "boost": 1.5}}}
        }
        if price_preference in price_boosts:
            bool_filter["bool"]["should"].append(price_boosts[price_preference])

    # Recommendation intent boost
    if intent == "recommendation":
        bool_filter["bool"]["should"].append({"range": {"rating": {"gte": 4.0, "boost": 1.5}}})
        bool_filter["bool"]["should"].append({
            "terms": {"category.primary.enum": ["Jewelry", "Home & Garden", "Fashion", "Beauty", "Toys"], "boost": 1.2}
        })

    return bool_filter


async def _extract_lifestyle_context(query: str, openai_client) -> Dict[str, Any]:
    """Use OpenAI to extract lifestyle and persona context from query."""
    try:
        system_prompt = (
            "You are an expert at analyzing shopping queries to extract lifestyle and persona context. "
            "Return ONLY valid JSON with these keys: target_age_group, lifestyle_categories, exclude_categories, lifestyle_keywords. "
            "\n- target_age_group: 'kids' | 'adults' | 'seniors' | 'mixed' | null"
            "\n- lifestyle_categories: array of relevant categories like ['sports', 'tech', 'fashion', 'beauty', 'home', 'hobby', 'professional']"
            "\n- exclude_categories: array of categories to exclude like ['kids', 'adult-only', 'senior-specific']"
            "\n- lifestyle_keywords: array of specific lifestyle terms found in the query"
            "\n- target_gender: 'male' | 'female' | 'unisex' | null"
            "\n- activity_level: 'high' | 'moderate' | 'low' | null"
            "\n- price_preference: 'budget' | 'mid-range' | 'premium' | null"
        )
        
        user_prompt = f"Analyze this shopping query for lifestyle context: '{query}'"
        
        completion = openai_client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        
        content = completion.choices[0].message.content or "{}"
        result = json.loads(content)
        
        # Convert to our expected format
        return {
            "is_kids_target": result.get("target_age_group") == "kids",
            "is_adult_target": result.get("target_age_group") == "adults",
            "is_senior_target": result.get("target_age_group") == "seniors",
            "lifestyle_keywords": result.get("lifestyle_categories", []),
            "exclude_categories": result.get("exclude_categories", []),
            "lifestyle_terms": result.get("lifestyle_keywords", []),
            "target_gender": result.get("target_gender"),
            "activity_level": result.get("activity_level"),
            "price_preference": result.get("price_preference")
        }
        
    except Exception as e:
        logger.error(f"Error extracting lifestyle context: {e}")
        # Fallback to basic detection
        ql = query.lower()
        return {
            "is_kids_target": any(term in ql for term in ["kids", "child", "toddler", "baby"]),
            "is_adult_target": any(term in ql for term in ["father", "dad", "mother", "mom", "husband", "wife"]),
            "is_senior_target": any(term in ql for term in ["grandfather", "grandmother", "grandpa", "grandma"]),
            "lifestyle_keywords": [],
            "exclude_categories": [],
            "lifestyle_terms": [],
            "target_gender": None,
            "activity_level": None,
            "price_preference": None
        }


def _preprocess_query(query: str) -> str:
    """Clean query for better matching by removing common words and normalizing."""
    # Remove common stop words that cause false matches
    stop_words = {
        "i", "want", "to", "send", "give", "buy", "get", "find", "look", "for", "my", "me", "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "can", "this", "that", "these", "those"
    }
    
    # Normalize and split
    words = re.findall(r'\b\w+\b', query.lower())
    
    # Filter out stop words and short words
    meaningful_words = [w for w in words if len(w) > 2 and w not in stop_words]
    
    return " ".join(meaningful_words)


@router.post("")
async def search(request: SearchRequest) -> SearchResponse:
    es = get_elasticsearch()
    openai = get_openai()
    cache = get_redis()

    # Comprehensive intent and context parsing with cache
    cache_key = f"intent:{request.query.strip().lower()}"
    parsed_context: Dict[str, Any] | None = None
    cached = cache.get(cache_key)
    if cached:
        try:
            parsed_context = json.loads(cached)
        except Exception:
            parsed_context = None
    if parsed_context is None:
        system_prompt = (
            "You are an expert shopping query analyzer. Extract ALL context from the query in ONE JSON response. "
            "Return ONLY valid JSON with these keys:"
            "\n- intent: 'search' | 'recommendation' | 'comparison' | 'informational'"
            "\n- target_age_group: 'kids' | 'adults' | 'seniors' | 'mixed' | null"
            "\n- age_min/age_max: numbers or null (infer from context: toddler=1-3, kid=4-12, teen=13-17, adult=18+, senior=60+)"
            "\n- gender: 'male' | 'female' | 'unisex' | null (infer from relationships: father/dad=male, mother/mom=female, etc.)"
            "\n- relationship: detected relationship like 'father', 'mother', 'son', 'daughter', 'friend', etc."
            "\n- lifestyle_categories: array like ['sports', 'tech', 'fashion', 'beauty', 'home', 'hobby', 'professional']"
            "\n- lifestyle_keywords: array of specific lifestyle terms from query"
            "\n- exclude_categories: array of what to exclude like ['kids', 'adult-only', 'senior-specific']"
            "\n- interests: array of attribute words like ['gaming', 'playful', 'eco-friendly', 'romantic']"
            "\n- activity_level: 'high' | 'moderate' | 'low' | null"
            "\n- price_preference: 'budget' | 'mid-range' | 'premium' | null"
            "\n- filters: object with category, brand, price_min, price_max"
            "\n- comparison_items: array of product names if comparing"
            "\n- occasion: detected occasion like 'birthday', 'anniversary', 'christmas', etc."
            "\n- urgency: 'immediate' | 'soon' | 'flexible' | null"
            "\n- gift_context: true if this is clearly a recommendation use-case"
            "\n\nIMPORTANT: For 'father' queries, set target_age_group to 'adults' and exclude_categories to ['kids']. "
            "For 'cricket' and 'gym' queries, set lifestyle_categories to ['sports'] and lifestyle_keywords to ['cricket', 'gym', 'fitness']."
        )
        prompt = f"Analyze this shopping query comprehensively: '{request.query}'"
        try:
            logger.info(f"Calling OpenAI with prompt: {prompt}")
            completion = openai.chat.completions.create(
                model=settings.openai_chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
            )
            content = completion.choices[0].message.content or "{}"
            logger.info(f"OpenAI response: {content}")
            parsed_context = json.loads(content)
            
            # Check if OpenAI returned meaningful data, if not use fallback
            logger.info(f"OpenAI returned exclude_categories: {parsed_context.get('exclude_categories')}")
            if not parsed_context.get("exclude_categories") and ("father" in request.query.lower() or "dad" in request.query.lower()):
                logger.info("OpenAI didn't return exclude_categories for father query, using fallback")
                ql = request.query.lower()
                parsed_context.update({
                    "target_age_group": "adults",
                    "age_min": 35, 
                    "age_max": 70,
                    "gender": "male",
                    "relationship": "father",
                    "lifestyle_categories": ["sports"] if any(term in ql for term in ["cricket", "gym", "fitness"]) else [],
                    "lifestyle_keywords": [term for term in ["cricket", "gym", "fitness"] if term in ql],
                    "exclude_categories": ["kids"],
                    "gift_context": True
                })
                logger.info(f"Updated context with fallback: {parsed_context}")
        except Exception as e:
            logger.error(f"Error parsing context: {e}")
            # Fallback with better defaults for father queries
            ql = request.query.lower()
            if "father" in ql or "dad" in ql:
                parsed_context = {
                    "intent": "search", 
                    "target_age_group": "adults",
                    "age_min": 35, 
                    "age_max": 70,
                    "gender": "male",
                    "relationship": "father",
                    "lifestyle_categories": ["sports"] if any(term in ql for term in ["cricket", "gym", "fitness"]) else [],
                    "lifestyle_keywords": [term for term in ["cricket", "gym", "fitness"] if term in ql],
                    "exclude_categories": ["kids"],
                    "interests": [],
                    "activity_level": None,
                    "price_preference": None,
                    "filters": {},
                    "comparison_items": [],
                    "occasion": None,
                    "urgency": None,
                    "gift_context": True
                }
            else:
                parsed_context = {
                    "intent": "search", 
                    "target_age_group": None,
                    "age_min": None, 
                    "age_max": None,
                    "gender": None,
                    "relationship": None,
                    "lifestyle_categories": [],
                    "lifestyle_keywords": [],
                    "exclude_categories": [],
                    "interests": [],
                    "activity_level": None,
                    "price_preference": None,
                    "filters": {},
                    "comparison_items": [],
                    "occasion": None,
                    "urgency": None,
                    "gift_context": False
                }
        try:
            cache.setex(cache_key, 3600, json.dumps(parsed_context))
        except Exception:
            pass
    
    # Debug: Log the parsed context
    print(f"DEBUG: Parsed context: {json.dumps(parsed_context, indent=2)}")
    logger.info(f"Parsed context: {json.dumps(parsed_context, indent=2)}")

    comparison_items: List[str] = parsed_context.get("comparison_items") or []
    if parsed_context.get("intent") == "comparison" and comparison_items:
        results = []
        for item in comparison_items:
            comp = {"query": {"match": {"productname": item}}}
            hits = es.search(index=settings.es_index_alias, body=comp)
            if hits.get("hits", {}).get("hits"):
                results.append(hits["hits"]["hits"][0])
        return SearchResponse(results=results)

    # Use parsed context for all filtering
    interests = parsed_context.get("interests") or []
    lifestyle_keywords = parsed_context.get("lifestyle_keywords") or []
    all_keywords = interests + lifestyle_keywords
    
    # Preprocess query to remove noise words
    cleaned_query = _preprocess_query(request.query)
    q_text = f"{cleaned_query} {' '.join(all_keywords)} {parsed_context.get('filters', {}).get('category','')}".strip()
    embedding = openai.embeddings.create(
        model=settings.openai_embeddings_model,
        input=q_text,
    ).data[0].embedding

    es_filter = _build_filters_from_context(parsed_context, request.query)
    logger.info(f"ES filter: {json.dumps(es_filter, indent=2)}")

    # Extract must_not clauses from es_filter to apply to main query
    main_must_not = [{"terms": {"category.primary.enum": ["Music", "Books", "Movies", "Software"]}}]
    if es_filter.get("bool", {}).get("must_not"):
        main_must_not.extend(es_filter["bool"]["must_not"])

    es_query = {
        "knn": {
            "field": "title_description_embeddings",
            "query_vector": embedding,
            "k": 50,
            "num_candidates": 500,
            "filter": es_filter,
        },
        "query": {
            "bool": {
                "filter": es_filter,
                "should": [
                    {
                        "multi_match": {
                            "query": cleaned_query,
                            "fields": ["productname^3", "description.long^2", "keywords^2", "brand"],
                            "type": "best_fields",
                            "operator": "and",
                            "minimum_should_match": "75%",
                            "boost": 2.0
                        }
                    },
                    {
                        "multi_match": {
                            "query": request.query,
                            "fields": ["productname^2", "description.long", "keywords", "brand"],
                            "type": "phrase_prefix",
                            "boost": 1.0
                        }
                    },
                    {
                        "multi_match": {
                            "query": request.query,
                            "fields": ["productname", "description.long", "keywords", "brand"],
                            "type": "cross_fields",
                            "operator": "or",
                            "boost": 0.8
                        }
                    }
                ],
                "must_not": main_must_not,
                "minimum_should_match": 1
            }
        },
        "rank": {"rrf": {"rank_window_size": 50}},
        "_source": [
            "productname",
            "actualPrice",
            "category.primary",
            "keywords",
            "imageurl",
            "brand",
            "rating",
        ],
        "aggs": {
            "prices": {"histogram": {"field": "actualPrice", "interval": 50}},
            "brands": {"terms": {"field": "brand.enum"}},
            "categories": {"terms": {"field": "category.primary.enum"}},
        },
        "size": 20,
    }

    # Log the full ES query before execution
    try:
        logger.info("ES search index=%s query=%s", settings.es_index_alias, json.dumps(es_query, ensure_ascii=False, default=str))
    except Exception:
        logger.info("ES search index=%s query=(unserializable)", settings.es_index_alias)

    resp = es.search(index=settings.es_index_alias, body=es_query)
    results = resp.get("hits", {}).get("hits", [])
    
    # If no results with strict filters, try a more relaxed search
    if not results:
        logger.info("No results with strict filters, trying relaxed search...")
        
        # Create a more relaxed query without strict filters
        relaxed_query = {
            "knn": {
                "field": "title_description_embeddings",
                "query_vector": embedding,
                "k": 50,
                "num_candidates": 500,
            },
            "query": {
                "bool": {
                    "should": [
                        {
                            "multi_match": {
                                "query": cleaned_query,
                                "fields": ["productname^3", "description.long^2", "keywords^2", "brand"],
                                "type": "best_fields",
                                "operator": "or",
                                "boost": 2.0
                            }
                        },
                        {
                            "multi_match": {
                                "query": request.query,
                                "fields": ["productname^2", "description.long", "keywords", "brand"],
                                "type": "phrase_prefix",
                                "boost": 1.0
                            }
                        }
                    ],
                    "must_not": [
                        {"terms": {"category.primary.enum": ["Music", "Books", "Movies", "Software"]}}
                    ],
                    "minimum_should_match": 1
                }
            },
            "rank": {"rrf": {"rank_window_size": 50}},
            "_source": [
                "productname",
                "actualPrice", 
                "category.primary",
                "keywords",
                "imageurl",
                "brand",
                "rating",
            ],
            "size": 20,
        }
        
        # Log the relaxed query
        try:
            logger.info("Relaxed ES search query=%s", json.dumps(relaxed_query, ensure_ascii=False, default=str))
        except Exception:
            logger.info("Relaxed ES search query=(unserializable)")
            
        resp = es.search(index=settings.es_index_alias, body=relaxed_query)
        results = resp.get("hits", {}).get("hits", [])
        logger.info(f"Relaxed search returned {len(results)} results")
    
    return SearchResponse(results=results, facets=resp.get("aggregations"))


