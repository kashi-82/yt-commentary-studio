"""Launch the local studio: python -m studio"""

from __future__ import annotations

import uvicorn

from studio.config import settings


def main() -> None:
    settings.ensure_dirs()
    uvicorn.run(
        "studio.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
