from __future__ import annotations

from .config import get_settings

# Load settings once at startup and share across modules
settings = get_settings()


