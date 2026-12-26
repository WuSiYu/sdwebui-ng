"""FastAPI `/sdapi/v1/*` compatibility layer and `/api/studio/*` Antigravity Studio API."""

from .routes import build_api_router, mount_sdapi
from .studio import build_studio_router, mount_studio_api

__all__ = ["build_api_router", "build_studio_router", "mount_sdapi", "mount_studio_api"]
