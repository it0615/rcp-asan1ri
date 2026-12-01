"""Serve the isolated candidate on loopback using the shared private chat UI and archive."""
import argparse
from functools import partial
from pathlib import Path

import uvicorn
from tools.asan_ontology.chat import runtime_arguments
from tools.asan_ontology.serve import create_app
from .chat import open_followup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.add_argument(
        "--port",
        type=int,
        default=19979,
        help="19979 for Mac, 19980 for a separate RTX candidate",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Enable private raw request and response retention for this benchmark",
    )
    args = parser.parse_args()
    factory = partial(
        open_followup,
        args.model_port,
        args.embedding_port,
        args.graph_path,
        args.trace_dir,
    )
    uvicorn.run(create_app(factory), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
