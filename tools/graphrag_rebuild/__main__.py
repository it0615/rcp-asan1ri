"""Build, inspect, search and replay the independent Asan 1-ri research graph."""

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from tools.persona_chat.llama_cpp_generation import LlamaCppGenerator

from .context import build_context
from .dense import build_dense_index, load_dense_index
from .graph import build_claim_graph
from .ledger import build_ledger
from .retrieval import ResearchGuide


ROOT = Path(__file__).resolve().parents[2]
MODEL = "rcp-rebuild-qwen9b"


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _private_json(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        staging = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _document_windows(text, size=1700, overlap=220):
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + size // 2, end)
            if boundary != -1:
                end = boundary + 1
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = end - overlap


def _index_document_snapshots(db_path):
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        sources = db.execute("SELECT id,metadata_json FROM source_revision WHERE kind='web' ORDER BY id").fetchall()
        count = 0
        for revision, record in sources:
            metadata = json.loads(record)
            text_path = Path(metadata["text_snapshot_path"])
            raw = text_path.read_bytes()
            digest = sha256(raw).hexdigest()
            if digest != metadata["text_snapshot"]["sha256"]:
                raise ValueError("web text changed since source registration")
            text = raw.decode("utf-8")
            for start, end in _document_windows(text):
                ident = "WD-" + sha256(f"{revision}:{digest}:{start}:{end}".encode()).hexdigest()[:28]
                passage = text[start:end]
                locator = {"start": start, "end": end, "unit": "unicode_code_point",
                           "title": metadata["title"], "text_snapshot_path": str(text_path), "text_sha256": digest}
                db.execute("INSERT INTO evidence_span VALUES (?,?,?,?,?,?,?,?)",
                           (ident, revision, "web_capture", passage, passage, "document", "source_anchored",
                            json.dumps(locator, ensure_ascii=False, sort_keys=True)))
                count += 1
        return count


def _open(db_path):
    db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def build_candidate(root, output, asr):
    root, output, asr = Path(root), Path(output), Path(asr)
    asr_pin = _digest(asr)
    output.mkdir(mode=0o700, parents=False)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=output) as directory:
        target = Path(directory) / "research.sqlite3"
        summary = {"ledger": build_ledger(root, target)}
        summary["searchable_web_windows"] = _index_document_snapshots(target)
        summary["context"] = build_context(root, target, asr)
        summary["graph"] = build_claim_graph(root, target)
        if _digest(asr) != asr_pin:
            raise ValueError("ASR checkpoint changed during build")
        with closing(_open(target)) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("frozen research database failed integrity checks")
        manifest = {
            "schema_version": 1, "mode": "local_research", "database": target.name,
            "database_sha256": _digest(target),
            "context_asr_sha256": asr_pin, "context_asr_path": str(asr.resolve()),
            "implementation": {p.name: _digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "summary": summary,
        }
        target.rename(output / target.name)
        _private_json(output / "manifest.json", manifest)
    return manifest


def verify_candidate(output, *, inputs=False):
    manifest = json.loads((output / "manifest.json").read_bytes())
    database = output / manifest["database"]
    if _digest(database) != manifest["database_sha256"]:
        raise ValueError("research database hash mismatch")
    with closing(_open(database)) as db:
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("research database integrity check failed")
        if inputs:
            pins = db.execute("SELECT path,sha256 FROM snapshot_pin ORDER BY path")
            for path, expected in pins:
                if _digest(path) != expected:
                    raise ValueError(f"source pin mismatch: {path}")
            if _digest(manifest["context_asr_path"]) != manifest["context_asr_sha256"]:
                raise ValueError("ASR checkpoint hash mismatch")
    return {"database_sha256": manifest["database_sha256"], "integrity": "ok", "input_pins_checked": inputs}


def inspect(db_path, ident):
    with closing(_open(db_path)) as db:
        source = db.execute("SELECT * FROM source_revision WHERE id=?", (ident,)).fetchone()
        if source:
            return {"source": dict(source), "spans": db.execute(
                "SELECT count(*) FROM evidence_span WHERE revision_id=?", (ident,)).fetchone()[0]}
        span = db.execute("SELECT * FROM evidence_span WHERE id=?", (ident,)).fetchone()
        if span:
            revision = db.execute("SELECT * FROM source_revision WHERE id=?", (span["revision_id"],)).fetchone()
            context = db.execute("SELECT * FROM context_transcript WHERE segment_id=?", (ident,)).fetchone()
            related = db.execute("SELECT * FROM context_link WHERE anchor_id=? ORDER BY ABS(gap_seconds),neighbor_id", (ident,))
            review = db.execute("SELECT * FROM evidence_review WHERE evidence_id=? ORDER BY kind", (ident,))
            return {"span": dict(span), "source": dict(revision),
                    "restored_transcript": dict(context) if context else None,
                    "context_links": [dict(r) for r in related], "review": [dict(r) for r in review]}
        composed = db.execute("SELECT * FROM context_interviewer_turn WHERE turn_id=?", (ident,)).fetchone()
        if composed:
            return {"context_interviewer_turn": dict(composed)}
        missing = db.execute("SELECT * FROM source_inventory WHERE id=?", (ident,)).fetchone()
        if missing:
            return {"inventory": dict(missing)}
        claim = db.execute("SELECT * FROM claim WHERE id=?", (ident,)).fetchone()
        if claim:
            return {"claim": dict(claim), "evidence": [dict(row) for row in db.execute(
                "SELECT * FROM claim_evidence WHERE claim_id=? ORDER BY evidence_id,start_offset", (ident,))]}
    raise ValueError("unknown source, span, context, or claim ID")


def _catalog(db_path, kind, text, limit, offset):
    with closing(_open(db_path)) as db:
        return [dict(row) for row in db.execute(
            """SELECT i.* FROM source_inventory i LEFT JOIN source_revision r ON r.id=i.id
               WHERE (?='' OR i.kind=?) AND
               (?='' OR INSTR(COALESCE(r.metadata_json, i.detail_json) || i.uri, ?) > 0)
               ORDER BY i.kind,i.id LIMIT ? OFFSET ?""", (kind, kind, text, text, limit, offset))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--root", type=Path, default=ROOT)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--asr", required=True, type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("output", type=Path)
    verify.add_argument("--inputs", action="store_true")
    for name in ("inspect", "catalog", "search", "ask", "embed"):
        action = commands.add_parser(name)
        action.add_argument("database", type=Path)
        if name == "inspect":
            action.add_argument("id")
        elif name == "catalog":
            action.add_argument("--kind", default="")
            action.add_argument("--contains", default="")
            action.add_argument("--limit", type=int, default=40)
            action.add_argument("--offset", type=int, default=0)
        elif name == "embed":
            action.add_argument("output", type=Path)
            action.add_argument("--embedding-port", type=int, required=True)
        else:
            action.add_argument("question")
            action.add_argument("--no-graph", action="store_true")
            action.add_argument("--dense-index", type=Path)
            action.add_argument("--embedding-port", type=int, default=18974)
            if name == "ask":
                action.add_argument("--model-port", type=int, required=True)
                action.add_argument("--model", default=MODEL)
                action.add_argument("--session", type=Path)
                action.add_argument("--no-plan", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        data = build_candidate(args.root, args.output, args.asr)
    elif args.command == "verify":
        data = verify_candidate(args.output, inputs=args.inputs)
    elif args.command == "inspect":
        data = inspect(args.database, args.id)
    elif args.command == "catalog":
        data = _catalog(args.database, args.kind, args.contains, args.limit, args.offset)
    elif args.command == "embed":
        data = build_dense_index(args.database, args.output, args.embedding_port)
    else:
        dense = load_dense_index(args.dense_index, args.embedding_port, args.database) if args.dense_index else None
        generator = None
        if args.command == "ask":
            generator = LlamaCppGenerator({"port": args.model_port, "model": args.model, "timeout_seconds": 70})
        with ResearchGuide(args.database, use_graph=not args.no_graph, generator=generator, dense=dense,
                           plan_queries=args.command == "ask" and not args.no_plan) as guide:
            if args.command == "search":
                data = [row.citation(row.text, 0, len(row.text)) for row in guide.search(args.question)]
            else:
                session = json.loads(args.session.read_bytes()) if args.session and args.session.exists() else {}
                data = guide.ask(args.question, session)
                if args.session:
                    _private_json(args.session, session)
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
