"""Run the isolated interview candidate with direction-aware scene selection."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from tools.graphrag_rebuild.__main__ import MODEL, _private_json
from tools.graphrag_rebuild.dense import load_dense_index
from tools.graphrag_v5.__main__ import CANDIDATE, DOCUMENT_INDEX, LEDGER
from tools.graphrag_v5.dense import load_scene_dense
from tools.graphrag_v5.scenes import SceneStore
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator
from .guide import ContextGuide


@contextmanager
def open_guide(generator, embedding_port, *, ledger=LEDGER, document_index=DOCUMENT_INDEX, candidate=CANDIDATE):
    db = Path(candidate) / "scenes.sqlite3"
    catalog = SceneStore(db, ledger=ledger)
    scene_dense = load_scene_dense(Path(candidate) / "scene-dense.npz", db, catalog, embedding_port)
    dense = load_dense_index(document_index, embedding_port, ledger)
    with ContextGuide(ledger, generator=generator, dense=dense, scenes=catalog, scene_dense=scene_dense) as guide:
        yield guide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ask = parser.add_subparsers(dest="command", required=True).add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--persona", choices=("아루", "다온"))
    ask.add_argument("--session", type=Path)
    ask.add_argument("--model-port", type=int, default=18973)
    ask.add_argument("--embedding-port", type=int, default=18974)
    ask.add_argument("--candidate", type=Path, default=CANDIDATE)
    args = parser.parse_args()
    state = json.loads(args.session.read_bytes()) if args.session and args.session.is_file() else {}
    generator = LlamaCppGenerator({"port":args.model_port, "model":MODEL, "timeout_seconds":90})
    with open_guide(generator, args.embedding_port, candidate=args.candidate) as guide:
        result = guide.ask(args.question, state, persona=args.persona)
    if args.session:
        _private_json(args.session, state)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
