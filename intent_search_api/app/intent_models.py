from __future__ import annotations

from typing import List, Literal, Optional, Dict, Any
from pydantic import BaseModel, Field, model_validator


IntentType = Literal["search", "recommendation", "comparison", "informational"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)


class IntentResult(BaseModel):
    intent: IntentType = "search"
    age_min: Optional[float] = None
    age_max: Optional[float] = None
    gender: Optional[Literal["male", "female", "unisex"]] = None
    interests: List[str] = []
    filters: Dict[str, Any] = {}
    comparison_items: List[str] = []


class SearchRequest(BaseModel):
    # Accept either `query` or `search_text` from clients
    query: Optional[str] = Field(default=None, min_length=1)
    search_text: Optional[str] = Field(default=None, alias="search_text")

    @model_validator(mode="after")
    def coalesce_query(cls, values: "SearchRequest") -> "SearchRequest":
        if not values.query and values.search_text:
            values.query = values.search_text
        if not values.query:
            raise ValueError("Either 'query' or 'search_text' must be provided and non-empty")
        return values


class SearchResponse(BaseModel):
    results: Any
    facets: Optional[Any] = None


