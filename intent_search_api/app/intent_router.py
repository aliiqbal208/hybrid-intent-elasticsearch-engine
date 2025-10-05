from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from .clients import get_openai, get_redis
from .config import get_settings
from .intent_models import QueryRequest, IntentResult


router = APIRouter(prefix="/parse-intent", tags=["intent"])


INTENT_SYSTEM_PROMPT = (
    "You are an API that extracts structured shopping intent from arbitrary natural language. "
    "Return ONLY valid compact JSON with these keys: intent, age_min, age_max, gender, interests, filters, comparison_items. "
    "\n- intent: one of ['search','recommendation','comparison','informational']"
    "\n- age_min/age_max: numbers or null (infer toddler=1-3, kid=4-12, teen=13-17, adult=18+)"
    "\n- gender: 'male' | 'female' | 'unisex' or null"
    "\n- interests: array of short attribute words (e.g., 'gaming','playful','eco-friendly')"
    "\n- filters: object with optional keys: category, brand, price_min, price_max"
    "\n- comparison_items: array of product names if user is comparing"
)


def _normalize_query_for_cache(query: str) -> str:
    return query.strip().lower()


@router.post("")
async def parse_intent(request: QueryRequest) -> IntentResult:
    settings = get_settings()
    cache = get_redis()
    cache_key = f"intent:{_normalize_query_for_cache(request.query)}"
    cached = cache.get(cache_key)
    if cached:
        try:
            return IntentResult.model_validate_json(cached)
        except Exception:
            pass

    client = get_openai()
    user_prompt = f"Query: {request.query}\nReturn JSON only."
    try:
        completion = client.chat.completions.create(
            model=settings.openai_chat_model,
            messages=[
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = completion.choices[0].message.content or "{}"
        # Ensure strict JSON
        data: Dict[str, Any] = json.loads(content)
        result = IntentResult(**data)
    except Exception as exc:  # Fallback to minimal structure
        result = IntentResult(intent="search")

    # Cache for 1 hour
    try:
        cache.setex(cache_key, 3600, result.model_dump_json())
    except Exception:
        pass

    return result


