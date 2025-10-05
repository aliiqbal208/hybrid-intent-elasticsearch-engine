from __future__ import annotations

from functools import lru_cache
from typing import Optional

from elasticsearch import Elasticsearch
from openai import OpenAI
import redis

from .config import get_settings


@lru_cache()
def get_elasticsearch() -> Elasticsearch:
    settings = get_settings()
    if settings.es_api_key:
        return Elasticsearch(settings.es_url, api_key=settings.es_api_key)
    return Elasticsearch(settings.es_url)


@lru_cache()
def get_openai() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.openai_api_key)


_redis_client: Optional[redis.Redis] = None


def get_redis() -> redis.Redis:
    global _redis_client
    if _redis_client is None:
        settings = get_settings()
        _redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            decode_responses=True,
        )
    return _redis_client


