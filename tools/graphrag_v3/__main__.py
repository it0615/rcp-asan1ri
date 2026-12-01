"""Start or continue an isolated Asan 1-ri visitor session on the research ledger."""
import argparse
import json
from pathlib import Path

from tools.graphrag_rebuild.__main__ import MODEL, _private_json
from tools.graphrag_rebuild.dense import load_dense_index
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator
from .guide import ConversationGuide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("question")
    parser.add_argument("--session", type=Path)
    parser.add_argument("--persona", choices=("아루", "다온"))
    parser.add_argument("--model-port", type=int, default=18973)
    parser.add_argument("--embedding-port", type=int, default=18974)
    parser.add_argument("--dense-index", type=Path)
    args = parser.parse_args()
    generator = LlamaCppGenerator({"port": args.model_port, "model": MODEL, "timeout_seconds": 90})
    dense = load_dense_index(args.dense_index, args.embedding_port, args.database) if args.dense_index else None
    state = json.loads(args.session.read_bytes()) if args.session and args.session.exists() else {}
    with ConversationGuide(args.database, generator=generator, dense=dense) as guide:
        result = guide.ask(args.question, state, persona=args.persona)
    if args.session:
        _private_json(args.session, state)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
