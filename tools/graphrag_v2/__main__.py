"""Run the local dialogue candidate on the existing read-only evidence ledger."""
import argparse
import json
from pathlib import Path

from tools.graphrag_rebuild.__main__ import MODEL, _private_json
from tools.graphrag_rebuild.dense import load_dense_index
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator

from .retrieval import ResearchGuide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "ask"):
        action = commands.add_parser(name)
        action.add_argument("database", type=Path)
        action.add_argument("question")
        action.add_argument("--dense-index", type=Path)
        action.add_argument("--embedding-port", type=int, default=18974)
        action.add_argument("--no-graph", action="store_true")
        if name == "ask":
            action.add_argument("--model-port", type=int, required=True)
            action.add_argument("--model", default=MODEL)
            action.add_argument("--session", type=Path)
            action.add_argument("--persona", choices=("아루", "다온", "aru", "daon", "doyun", "seoyeon"))
            action.add_argument("--no-plan", action="store_true")
    args = parser.parse_args()
    dense = load_dense_index(args.dense_index, args.embedding_port, args.database) if args.dense_index else None
    generator = None
    if args.command == "ask":
        generator = LlamaCppGenerator({"model": args.model, "port": args.model_port, "timeout_seconds": 90})
    with ResearchGuide(args.database, use_graph=not args.no_graph, dense=dense, generator=generator,
                       plan_queries=args.command == "ask" and not args.no_plan) as guide:
        if args.command == "search":
            rows = guide.search(args.question)
            result = [r.citation(r.text, 0, len(r.text)) for r in rows]
        else:
            state = json.loads(args.session.read_bytes()) if args.session and args.session.exists() else {}
            result = guide.ask(args.question, state, persona=args.persona)
            if args.session:
                _private_json(args.session, state)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
