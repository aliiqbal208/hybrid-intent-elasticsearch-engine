import utils.clients
import utils.http_session
import logging
from fastapi import FastAPI
from .search_router import router as search_router
from .settings import settings

import utils.transport
import utils.session
def create_app() -> FastAPI:
    # Configure logging once
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=(logging.DEBUG if settings.debug else logging.INFO))

    app = FastAPI(title="Intent Search API", version="0.1.0")
    app.include_router(search_router, prefix="/api")
    return app


app = create_app()


