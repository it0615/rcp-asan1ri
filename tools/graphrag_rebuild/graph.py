"""Carry audited source anchors and typed candidate claims into a new graph."""

from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from hashlib import file_digest
from itertools import permutations
import json
from pathlib import Path
import re
import sqlite3

CANONICAL = Path("output/asan1ri-web-20261107/combined-data-v1/knowledge-graph")
NAVIGATION = Path("output/classification-review-20261107/navigation-graph")
_ENTITY_TYPES = {"Person", "Reporter", "Organization", "Place", "Event", "Activity", "Role",
                 "Value", "TimeExpression", "Object", "Unknown", "CanonicalEntity", "EventSeries", "EventOccurrence"}
_RELATIONS = {"subject", "object", "occurredAt", "describesActivity", "timeQualifier", "valueQualifier"}
_CONFIRMED_NAVIGATION = {"memberOfCanonical", "recordOf"}
_SCHEMA = """
CREATE TABLE claim (
    id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, predicate TEXT NOT NULL,
    text TEXT NOT NULL, state TEXT NOT NULL, original_state TEXT NOT NULL,
    assertion_json TEXT NOT NULL CHECK(json_valid(assertion_json)),
    provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json))
);
CREATE TABLE claim_evidence (
    claim_id TEXT NOT NULL REFERENCES claim(id), evidence_id TEXT NOT NULL REFERENCES evidence_span(id),
    quote TEXT NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL,
    relation TEXT NOT NULL CHECK(relation = 'supports_candidate'),
    PRIMARY KEY (claim_id,evidence_id, start_offset, end_offset)
);
CREATE TABLE claim_evidence_disposition (
    claim_id TEXT NOT NULL REFERENCES claim(id), original_evidence_id TEXT NOT NULL,
    quote TEXT NOT NULL, state TEXT NOT NULL,
    PRIMARY KEY (claim_id, original_evidence_id, quote)
);
CREATE TABLE entity (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL,
    state TEXT NOT NULL, record_json TEXT NOT NULL CHECK(json_valid(record_json))
);
CREATE TABLE claim_entity (
    claim_id TEXT NOT NULL REFERENCES claim(id), entity_id TEXT NOT NULL REFERENCES entity(id),
    relation TEXT NOT NULL, PRIMARY KEY (claim_id, entity_id, relation)
);
CREATE TABLE entity_relation (
    subject_id TEXT NOT NULL REFERENCES entity(id), object_id TEXT NOT NULL REFERENCES entity(id),
    relation TEXT NOT NULL, PRIMARY KEY(subject_id, object_id, relation)
);
CREATE TABLE entity_navigation (
    origin_id TEXT NOT NULL, entity_id TEXT NOT NULL REFERENCES entity(id), relation TEXT NOT NULL,
    record_json TEXT NOT NULL CHECK(json_valid(record_json)), PRIMARY KEY (origin_id, entity_id, relation)
);
CREATE TABLE claim_neighbor (
    anchor_id TEXT NOT NULL REFERENCES evidence_span(id),
    neighbor_id TEXT NOT NULL REFERENCES evidence_span(id), relation TEXT NOT NULL,
    PRIMARY KEY(anchor_id,neighbor_id,relation), CHECK(anchor_id != neighbor_id)
);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _pinned_rows(folder, names):
    manifest_path = folder / "manifest.json"
    manifest_sha = _sha(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    data = []
    for name in names:
        path = folder / name
        if _sha(path) != manifest["outputs"][name]:
            raise ValueError(f"claim input pin mismatch: {name}")
        data.append(_read_lines(path))
    return data, manifest_sha


def _match(source, quote):
    # Preserve the characters and offsets of the frozen evidence text.
    components = quote.split()
    if not components:
        return None
    return re.search(r"\s+".join(re.escape(part) for part in components), source)


@contextmanager
def _transaction(db):
    db.execute("SAVEPOINT claim_build")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK TO claim_build")
        raise
    finally:
        db.execute("RELEASE claim_build")


def project_claims(db, nodes, edges, *, nav_nodes=(), nav_edges=(), source_pin=""):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='claim'").fetchone():
        raise ValueError("claim graph already exists")
    spans = {row[0]: (row[1], row[2]) for row in db.execute("SELECT id,text,role FROM evidence_span")}
    claims = {row["id"]: row for row in nodes if row["type"] == "Statement"}
    entities = {row["id"]: row for row in [*nodes, *nav_nodes] if row["type"] in _ENTITY_TYPES}
    dispositions = Counter()
    accepted = defaultdict(set)

    with _transaction(db):
        for statement in _SCHEMA.strip().rstrip(";").split(";"):
            db.execute(statement)
        for ident, row in sorted(claims.items()):
            assertion = row["assertion"]
            memory_id = row["memory_id"]
            db.execute("INSERT INTO claim VALUES (?,?,?,?,?,?,?,?)", (
                ident, memory_id, assertion["predicate"], assertion["text"],
                "migration_candidate" if row["status"] == "supported" else "held",
                row["status"], _json(assertion), _json({
                    "canonical_manifest_sha256": source_pin, "review": row.get("review"),
                    "normalized_qualifiers": row.get("normalized_qualifiers"),
                    "source_uncertainty": row.get("source_uncertainty"),
                    "time_precision": row.get("time_precision"),
                }),
            ))
            for entry in row["evidence"]:
                evidence_id, quote = entry["id"], entry["quote"]
                source = spans.get(evidence_id)
                match = _match(source[0], quote) if source else None
                if not source:
                    state = "missing_span"
                elif source[1] in {"interviewer", "other", "unconfirmed_speaker"}:
                    state = "context_only"
                elif not match:
                    state = "quote_not_in_ledger_revision"
                else:
                    state = "anchored"
                    db.execute("INSERT OR IGNORE INTO claim_evidence VALUES (?,?,?,?,?,?)", (
                        ident, evidence_id, match[0], match.start(), match.end(), "supports_candidate"))
                    if row["status"] == "supported":
                        accepted[ident].add(evidence_id)
                db.execute("INSERT OR IGNORE INTO claim_evidence_disposition VALUES (?,?,?,?)",
                           (ident, evidence_id, quote, state))
                dispositions[state] += 1

        for ident, row in sorted(entities.items()):
            label = row.get("label") or row.get("record", {}).get("raw") or row.get("predicate") or row["type"]
            db.execute("INSERT INTO entity VALUES (?,?,?,?,?)", (
                ident, row["type"], str(label), "candidate" if row.get("candidate") else "recorded", _json(row)))
        for row in edges:
            start, end, relation = row["from"], row["to"], row["relation"]
            if start in claims and end in entities and relation in _RELATIONS:
                db.execute("INSERT OR IGNORE INTO claim_entity VALUES (?,?,?)", (start, end, relation))
            elif start in entities and end in entities and relation in _RELATIONS | {"activitySubject", "activityObject"}:
                db.execute("INSERT OR IGNORE INTO entity_relation VALUES (?,?,?)", (start, end, relation))

        navigation_evidence = defaultdict(set)
        for row in nav_edges:
            start, end, relation = row["from"], row["to"], row["relation"]
            adjudication = row.get("adjudication", {})
            if end not in entities or relation not in _CONFIRMED_NAVIGATION or adjudication.get("decision") != "confirmed":
                continue
            db.execute("INSERT OR IGNORE INTO entity_navigation VALUES (?,?,?,?)", (start, end, relation, _json(row)))
            anchored = set(adjudication.get("evidence_ids", ())) & spans.keys()
            if relation == "memberOfCanonical":
                anchored.intersection_update(evidence for claim in adjudication.get("statement_ids", ())
                                             for evidence in accepted.get(claim, ()))
            navigation_evidence[end].update(ident for ident in anchored if spans[ident][0])

        neighbors = {(src, dst, "co_evidence") for ids in accepted.values() for src, dst in permutations(ids, 2)}
        for ids in navigation_evidence.values():
            # Very broad entities remain navigable but do not fan out every candidate.
            if 1 < len(ids) <= 80:
                neighbors.update((src, dst, "shared_resolved_entity") for src, dst in permutations(ids, 2))
        db.executemany("INSERT INTO claim_neighbor VALUES (?,?,?)", sorted(neighbors))
    return {
        "claims": len(claims), "linked_supported_candidates": len(accepted), "entities": len(entities),
        "links": dict(dispositions), "neighbor_relations": dict(Counter(edge[2] for edge in neighbors)),
    }


def build_claim_graph(root, target):
    (nodes, edges), canonical_sha = _pinned_rows(Path(root) / CANONICAL, ("nodes.jsonl", "edges.jsonl"))
    (nav_nodes, nav_edges), navigation_sha = _pinned_rows(Path(root) / NAVIGATION, ("nodes.jsonl", "edges.jsonl"))
    with closing(sqlite3.connect(target)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        result = project_claims(db, nodes, edges, nav_nodes=nav_nodes, nav_edges=nav_edges, source_pin=canonical_sha)
        if db.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("claim graph foreign-key violation")
    return result | {"canonical_manifest_sha256": canonical_sha, "navigation_manifest_sha256": navigation_sha}
