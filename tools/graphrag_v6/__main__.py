"""Ask the isolated 27B+MTP archive candidate a Korean visitor question."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from tools.graphrag_rebuild.__main__ import _private_json
from tools.graphrag_rebuild.dense import load_dense_index
from tools.graphrag_v5.__main__ import BASE, CANDIDATE, DOCUMENT_INDEX, LEDGER
from tools.graphrag_v5.dense import load_scene_dense
from tools.graphrag_v5.scenes import SceneStore
from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator
from .guide import ArchiveGuide

INDEX = BASE / "v6-live/index"


@contextmanager
def open_guide(
    generator,
    embedding_port,
    *,
    ledger=LEDGER,
    document_index=DOCUMENT_INDEX,
    candidate=CANDIDATE,
    index_dir=INDEX,
):
    scenes_db = Path(candidate) / "scenes.sqlite3"
    catalog = SceneStore(scenes_db, ledger=ledger)
    scene_dense = load_scene_dense(
        Path(candidate) / "scene-dense.npz", scenes_db, catalog, embedding_port
    )
    dense = load_dense_index(document_index, embedding_port, ledger)
    with ArchiveGuide(
        ledger,
        generator=generator,
        dense=dense,
        scenes=catalog,
        scene_dense=scene_dense,
        index_dir=index_dir,
    ) as guide:
        yield guide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ask = parser.add_subparsers(dest="action", required=True).add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--persona", choices=("아루", "다온"), default="아루")
    ask.add_argument("--session", type=Path)
    ask.add_argument("--model-port", type=int, default=19831)
    ask.add_argument("--embedding-port", type=int, default=19974)
    args = parser.parse_args()
    session = (
        json.loads(args.session.read_bytes())
        if args.session and args.session.exists()
        else {}
    )
    from tools.persona_chat.llama_cpp_generation import _loopback_transport

    model = LlamaCppGenerator(
        {"model": "mtp", "port": args.model_port, "timeout_seconds": 90},
        transport=lambda r, t: _loopback_transport(
            r, 360 if r.get_method() == "POST" else t
        ),
    )
    with open_guide(model, args.embedding_port) as guide:
        result = guide.ask(args.question, session, persona=args.persona)
    if args.session:
        _private_json(args.session, session)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
