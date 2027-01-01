"""Private Compose network entry point. Host publication is loopback-only."""

import os
from pathlib import Path

import uvicorn

from spamshield.api import create_app
from spamshield.database import migrate
from spamshield.diagnostics import probe
from spamshield.settings import configuration

if __name__ == "__main__":
    settings = configuration(Path("configs/runtime.toml"))
    if os.environ.get("REQUIRE_CUDA") == "1":
        probe("cuda", settings)
    migrate()
    uvicorn.run(
        create_app(settings),
        host="0.0.0.0",
        port=8000,
        access_log=False,
        proxy_headers=False,
        limit_concurrency=32,
    )
