"""Run the server: ``python -m autonav``."""

import uvicorn

from .config import get_settings


def main() -> None:
    s = get_settings()
    uvicorn.run("autonav.api.app:create_app", factory=True, host=s.server.host, port=s.server.port, log_config=None)


if __name__ == "__main__":
    main()
