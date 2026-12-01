"""Frozen lexical passages and dense vectors for the locally available Asan archive."""

from collections import Counter
from contextlib import closing
from functools import lru_cache
from hashlib import file_digest, sha256
import argparse
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from tools.graphrag_v2.retrieval import _terms
from tools.graphrag_v5.__main__ import BASE, LEDGER
from tools.persona_chat.public_semantic import LlamaCppEmbedding

OUT = BASE / "skills-ontology"
ACCESSIONS = BASE / "materials/accessions.json"
SCENES = BASE / "selective-v5/scenes.sqlite3"
SCENE_INDEX = BASE / "selective-v5/scene-dense.npz"
FORMAT = 1


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ro(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def policy(kind, role, status):
    if kind == "audio" and role == "resident" and status == "reviewed":
        return "reviewed_resident"
    return {
        "book": "unreviewed_ocr", "web": "source_document", "web_capture": "source_document",
        "public_catalog": "dated_catalog", "photo": "caption_only", "consent_template": "instrument_only",
        "questionnaire": "instrument_only", "blank_workflow_template": "instrument_only",
    }.get(kind, "editorial_only" if kind.startswith("editorial_") or kind.endswith("_workflow") else "context_only")


def _ledger_rows(db):
    revisions = {r["id"]: (r["source_id"], r["uri"], json.loads(r["metadata_json"])) for r in
                 db.execute("SELECT * FROM source_revision")}
    query = """
        SELECT e.*,v.parent_id,v.layer,ct.text AS restored_text,ct.status AS restored_status,
               ct.source AS restored_source,ct.unit AS restored_unit
        FROM evidence_span e LEFT JOIN evidence_variant v ON v.evidence_id=e.id
        LEFT JOIN context_transcript ct ON ct.segment_id=e.id
        WHERE trim(e.text) <> '' OR trim(ct.text) <> '' ORDER BY e.id
    """
    for r in db.execute(query):
        source, uri, meta = revisions[r["revision_id"]]
        loc = json.loads(r["locator_json"])
        body = r["text"]
        status = r["status"]
        layer = r["layer"] or "evidence_span"
        if not body.strip() and r["restored_text"]:
            body = r["restored_text"]
            status = r["restored_status"]
            layer = "context_transcript"
            loc["text_layer"] = {"table": layer, "segment_id": r["id"], "source": r["restored_source"],
                                 "unit": r["restored_unit"]}
        title = loc.get("title") or meta.get("title") or meta.get("book") or ""
        yield (r["id"], r["revision_id"], source, r["kind"], r["role"], status, title, body, uri,
               loc, layer, r["parent_id"])
    audio = {source: (rev, uri, meta) for rev, (source, uri, meta) in revisions.items()
             if meta.get("num_samples") and meta.get("files")}
    for r in db.execute("SELECT * FROM context_interviewer_turn WHERE trim(text)<>'' ORDER BY turn_id"):
        rev, uri, meta = audio[r["source_id"]]
        loc = {key: r[key] for key in ("source_id", "start_sample", "end_sample", "sample_rate", "speaker_id")}
        loc["components"] = json.loads(r["component_ids_json"])
        loc["text_layer"] = {"table": "context_interviewer_turn", "turn_id": r["turn_id"], "status": r["status"]}
        yield (r["turn_id"], rev, r["source_id"], "audio", "interviewer", r["status"], meta["title"],
               r["text"], uri, loc, "context_interviewer_turn", None)


def _accession_rows(path):
    for record in json.loads(Path(path).read_bytes())["records"]:
        passages = record.get("passages", [])
        if not passages:
            continue
        if digest(record["path"]) != record["sha256"]:
            raise ValueError("Source revision changed: " + record["id"])
        for item in passages:
            if item["text"].strip():
                loc = dict(item["position"], document_path=record["path"], sha256=record["sha256"])
                yield ("accession:" + item["id"], record["id"] + "@" + record["sha256"], record["id"],
                       record["tier"], "survey_instrument" if record["tier"] == "blank_workflow_template" else "editor",
                       record["availability"], record["title"], item["text"], record["path"], loc,
                       "accession_passage", None)


def intervals(text, width=420, overlap=72):
    start = 0
    while start < len(text):
        end = min(len(text), start + width)
        if end < len(text):
            for sep in ("\n", ". ", " "):
                last = text.rfind(sep, end - min(95, width // 4), end)
                if last >= 0:
                    end = last + len(sep)
                    break
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


@lru_cache(maxsize=10000)
def split_tokens(text):
    words, grams = [], []
    for t in _terms(text):
        (words if t.startswith("w:") else grams).append(t[2:])
    return " ".join(words), " ".join(grams)


SCHEMA = """
CREATE TABLE record(
 id TEXT PRIMARY KEY, revision TEXT NOT NULL, source TEXT NOT NULL, kind TEXT NOT NULL,
 role TEXT NOT NULL, status TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, uri TEXT NOT NULL,
 locator TEXT NOT NULL, layer TEXT NOT NULL, parent_id TEXT, policy TEXT NOT NULL);
CREATE TABLE passage(
 pid INTEGER PRIMARY KEY, rid TEXT NOT NULL REFERENCES record(id), start INTEGER NOT NULL,
 end INTEGER NOT NULL, vector_row INTEGER NOT NULL, UNIQUE(rid,start), CHECK(start<end));
CREATE INDEX passage_record ON passage(rid);
CREATE VIRTUAL TABLE lookup USING fts5(words,grams,title,content='');
"""


def build_index(out=OUT, *, ledger=LEDGER, accessions=ACCESSIONS, port=19974):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    model = LlamaCppEmbedding(port, timeout=45)
    source_hash = digest(ledger)
    accession_hash = digest(accessions)
    input_hash = sha256(json_text([FORMAT, source_hash, accession_hash, model.profile]).encode()).hexdigest()
    receipt_file = out / "retrieval-receipt.json"
    if receipt_file.exists():
        previous = json.loads(receipt_file.read_bytes())
        if previous["input_hash"] == input_hash and all(digest(out / name) == expected for name, expected in previous["files"].items()):
            return previous
    with tempfile.TemporaryDirectory(dir=out, prefix=".retrieval-build-") as temp:
        tmp = Path(temp)
        database = tmp / "retrieval.sqlite3"
        vectors_path = tmp / "retrieval-vectors.npy"
        sources, policies, tokens = Counter(), Counter(), Counter()
        unique = {}
        vector_texts = []
        with closing(sqlite3.connect(database)) as target, closing(ro(ledger)) as source:
            target.executescript(SCHEMA)
            target.execute("PRAGMA foreign_keys=ON")
            from itertools import chain
            pid = 0
            for row in chain(_ledger_rows(source), _accession_rows(accessions)):
                ident, revision, sid, kind, role, status, title, body, uri, loc, layer, parent = row
                support = policy(kind, role, status)
                target.execute("INSERT INTO record VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (ident, revision, sid, kind, role, status, title, body, uri, json_text(loc), layer, parent, support))
                sources[kind] += 1
                policies[support] += 1
                for start, end in intervals(body):
                    pid += 1
                    snippet = body[start:end]
                    normalized = " ".join(snippet.split())
                    idx = unique.get(normalized)
                    if idx is None:
                        idx = len(vector_texts)
                        unique[normalized] = idx
                        vector_texts.append(normalized)
                    words, grams = split_tokens(snippet)
                    title_words, _ = split_tokens(title)
                    target.execute("INSERT INTO passage VALUES(?,?,?,?,?)", (pid, ident, start, end, idx))
                    target.execute("INSERT INTO lookup(rowid,words,grams,title) VALUES(?,?,?,?)",
                                   (pid, words, grams, title_words))
                    tokens[kind] += 1
            target.execute("INSERT INTO lookup(lookup) VALUES('optimize')")
            target.commit()
        print(f"Indexed {sum(sources.values())} records, {pid} passages, {len(vector_texts)} distinct vectors.", flush=True)
        matrix = np.lib.format.open_memmap(vectors_path, mode="w+", dtype=np.float16,
                                           shape=(len(vector_texts), model.dimension))
        for start in range(0, len(vector_texts), 64):
            block = vector_texts[start:start + 64]
            matrix[start:start + len(block)] = model.encode_documents(block)
            if start % 1024 == 0:
                print(f"Qwen3 embedded {start + len(block)}/{len(vector_texts)}", flush=True)
        matrix.flush()
        del matrix
        if digest(ledger) != source_hash or digest(accessions) != accession_hash:
            raise ValueError("Source changed while indexing")
        receipt = {"version": FORMAT, "input_hash": input_hash, "ledger_sha256": source_hash,
                   "accessions_sha256": accession_hash, "encoder": model.profile, "dimension": model.dimension,
                   "lexical_records": sum(sources.values()), "passages": pid, "unique_dense_vectors": len(unique),
                   "records_by_kind": dict(sources), "passages_by_kind": dict(tokens), "records_by_policy": dict(policies),
                   "files": {p.name: digest(p) for p in (database, vectors_path)}}
        (tmp / receipt_file.name).write_text(json_text(receipt) + "\n")
        for p in [database, vectors_path, tmp / receipt_file.name]:
            p.chmod(0o600)
            os.replace(p, out / p.name)
        return receipt


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=OUT)
    args.add_argument("--embedding-port", type=int, default=19974)
    opts = args.parse_args()
    print(json_text(build_index(opts.out, port=opts.embedding_port)))
