"""Build or use the isolated Asan 1-ri interview-scene candidate."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from tools.graphrag_rebuild.__main__ import MODEL, _private_json
from tools.graphrag_rebuild.dense import load_dense_index
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator
from .dense import build_scene_dense, load_scene_dense


BASE = Path(__file__).resolve().parents[2] / "output/graphrag-rebuild-20261129"
LEDGER = BASE / "candidate-v1/research.sqlite3"
DOCUMENT_INDEX = BASE / "candidate-v1/dense.npz"
CANDIDATE = BASE / "selective-v5"


@contextmanager
def open_guide(generator, embedding_port, *, ledger=LEDGER, document_index=DOCUMENT_INDEX, candidate=CANDIDATE):
    from .scenes import SceneStore
    from .guide import SelectiveGuide
    db = Path(candidate) / "scenes.sqlite3"
    catalog = SceneStore(db, ledger=ledger)
    scene_dense = load_scene_dense(Path(candidate) / "scene-dense.npz", db, catalog, embedding_port)
    dense = load_dense_index(document_index, embedding_port, ledger)
    with SelectiveGuide(ledger, generator=generator, dense=dense, scenes=catalog, scene_dense=scene_dense) as guide:
        yield guide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build scenes and their lexical-search text and vectors")
    ask = commands.add_parser("ask", help="Answer one turn, optionally continuing a saved visitor session")
    for sub in (build, ask):
        sub.add_argument("--ledger", type=Path, default=LEDGER)
        sub.add_argument("--candidate", type=Path, default=CANDIDATE)
        sub.add_argument("--embedding-port", type=int, default=18974)
    ask.add_argument("question")
    ask.add_argument("--persona", choices=("아루", "다온"))
    ask.add_argument("--session", type=Path)
    ask.add_argument("--document-index", type=Path, default=DOCUMENT_INDEX)
    ask.add_argument("--model-port", type=int, default=18973)
    args = parser.parse_args()
    if args.command == "build":
        from .scenes import SceneStore, build_scenes
        args.candidate.mkdir(parents=True, exist_ok=True)
        db = args.candidate / "scenes.sqlite3"
        if not db.exists():
            build_scenes(args.ledger, db)
        catalog = SceneStore(db, ledger=args.ledger)
        result = build_scene_dense(db, catalog, args.candidate / "scene-dense.npz", args.embedding_port)
    else:
        session = args.session
        state = json.loads(session.read_bytes()) if session and session.is_file() else {}
        generator = LlamaCppGenerator({"port": args.model_port, "model": MODEL, "timeout_seconds": 90})
        with open_guide(generator, args.embedding_port, ledger=args.ledger, document_index=args.document_index,
                        candidate=args.candidate) as guide:
            result = guide.ask(args.question, state, persona=args.persona)
        if session:
            _private_json(session, state)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
