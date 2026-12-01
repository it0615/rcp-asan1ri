"""Try the revised visitor guide with a continuing conversation on standard input."""

import argparse
from pathlib import Path
import sys

from tools.graphrag_rebuild.__main__ import MODEL
from tools.graphrag_rebuild.dense import load_dense_index
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator
from .revision import RevisionGuide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--dense-index", type=Path)
    parser.add_argument("--model-port", type=int, default=18973)
    parser.add_argument("--embedding-port", type=int, default=18974)
    parser.add_argument("--persona", choices=("아루", "다온"), default="아루")
    args = parser.parse_args()
    generator = LlamaCppGenerator({"port": args.model_port, "model": MODEL, "timeout_seconds": 90})
    dense = load_dense_index(args.dense_index, args.embedding_port, args.database) if args.dense_index else None
    state = {}
    with RevisionGuide(args.database, generator=generator, dense=dense) as guide:
        for line in sys.stdin:
            if not line.strip():
                continue
            reply = guide.ask(line.strip(), state, persona=args.persona)
            print(reply["answer"], flush=True)
            for item in reply["items"]:
                for q in item["quotes"]:
                    print(f"  [{q['title']} · {q['id']}] {q['quote']}", flush=True)


if __name__ == "__main__":
    main()
