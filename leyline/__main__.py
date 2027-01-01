"""Start a single local gateway."""

import argparse

import uvicorn

from .app import create_app
from .config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the YAML configuration")
    parser.add_argument("--check", action="store_true", help="Validate configuration and exit")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        print(f"Valid configuration with {len(config.routes)} routes")
        return
    uvicorn.run(create_app(config=config), host=config.listen_host, port=config.listen_port)


if __name__ == "__main__":
    main()
