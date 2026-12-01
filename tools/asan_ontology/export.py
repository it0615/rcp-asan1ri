"""Stream a standalone private JSON-LD 1.1 archive and verify its graph closure.

Run python3 -m tools.asan_ontology.export to export the pinned local database.
The inline context never needs the network. Source-qualified statements, literal
mentions, and navigation remain different record types. IDs are stable within
the input edition, including path identity for physical file occurrences.
"""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import quote

from .build import DEFAULT, open_ontology

NS = "urn:asan1ri:archive:v1:"
CONTEXT = {"@version": 1.1, "@vocab": NS + "vocab:"}
OUTPUT = DEFAULT.with_suffix(".jsonld")
RECEIPT = "ontology-jsonld-validation.json"


def js(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identifier(group, *parts):
    # Physical paths can be long, and relational keys can contain any Unicode.
    if len(parts) == 1 and group != "file":
        tail = quote(str(parts[0]), safe="-_.~:")
    else:
        tail = hashlib.sha256(js(parts).encode()).hexdigest()
    return NS + group + ":" + tail


def ref(group, *parts):
    return {"@id": identifier(group, *parts)}


def meta(obj):
    return {"@value": obj, "@type": "@json"}


def row(group, keys, kind, source_table, **fields):
    return {
        "@id": identifier(group, *keys),
        "@type": kind,
        "sourceTable": source_table,
        **{k: v for k, v in fields.items() if v is not None},
    }


def _sources(db):
    for (source,) in db.execute("SELECT DISTINCT source_id FROM revision ORDER BY 1"):
        yield row(
            "source", [source], "SourceRecord", "distinct_source", originalId=source
        )
    for r in db.execute(
        """SELECT r.*,l.metadata_json FROM revision r LEFT JOIN ledger.source_revision l
                            ON l.id=r.id ORDER BY r.id"""
    ):
        yield row(
            "revision",
            [r["id"]],
            "SourceRevision",
            "revision",
            originalId=r["id"],
            source=ref("source", r["source_id"]),
            sourceKind=r["kind"],
            sourceUri=r["uri"],
            sha256=r["sha256"],
            register=r["origin"],
            sourceMetadata=meta(json.loads(r["metadata_json"]))
            if r["metadata_json"]
            else None,
        )
    for speaker, rev, src in db.execute(
        """SELECT DISTINCT e.speaker_id,e.revision_id,r.source_id FROM evidence e
              JOIN revision r ON r.id=e.revision_id WHERE e.speaker_id IS NOT NULL ORDER BY 1,2"""
    ):
        yield row(
            "speaker",
            [rev, speaker],
            "RecordedSpeaker",
            "distinct_speaker",
            originalId=speaker,
            revision=ref("revision", rev),
            source=ref("source", src),
        )
    for r in db.execute(
        """SELECT e.*,l.locator_json,a.locator,
        CASE e.text_origin WHEN 'accession_text' THEN a.text WHEN 'context_transcript' THEN c.text ELSE l.text END original_text,
        c.status context_status,c.source transcript_source
        FROM evidence e LEFT JOIN ledger.evidence_span l ON l.id=e.id
        LEFT JOIN accession_text a ON a.id=e.id LEFT JOIN ledger.context_transcript c ON c.segment_id=e.id ORDER BY e.id"""
    ):
        locator = r["locator_json"] or r["locator"]
        yield row(
            "evidence",
            [r["id"]],
            "EvidenceSpan",
            "evidence",
            originalId=r["id"],
            revision=ref("revision", r["revision_id"]),
            sourceKind=r["kind"],
            role=r["role"],
            reviewStatus=r["status"],
            eligibility=r["eligibility"],
            hasText=bool(r["has_text"]),
            text=r["original_text"],
            textOrigin=r["text_origin"],
            locator=meta(json.loads(locator)) if locator else None,
            speaker=ref("speaker", r["revision_id"], r["speaker_id"])
            if r["speaker_id"]
            else None,
            recordedPersonId=r["person_id"],
            startSample=r["start_sample"],
            endSample=r["end_sample"],
            sampleRate=r["sample_rate"],
            pageLabel=r["page"],
            contextTranscriptStatus=r["context_status"],
            contextTranscriptSource=r["transcript_source"],
        )
    for r in db.execute("SELECT * FROM raw_file ORDER BY path"):
        yield row(
            "file",
            [r["path"]],
            "PhysicalFile",
            "raw_file",
            path=r["path"],
            expectedSha256=r["expected_sha256"],
            verifiedSha256=r["actual_sha256"],
            byteSize=r["bytes"],
            availability=r["availability"],
            folder=r["discovered_in"],
        )
    for r in db.execute("SELECT * FROM input_file ORDER BY name"):
        yield row(
            "input",
            [r["name"]],
            "FrozenInput",
            "input_file",
            name=r["name"],
            path=r["path"],
            sha256=r["sha256"],
        )
    for r in db.execute("SELECT * FROM inventory ORDER BY id"):
        yield row(
            "inventory",
            [r["id"]],
            "InventoryRecord",
            "inventory",
            originalId=r["id"],
            sourceKind=r["kind"],
            sourceUri=r["uri"],
            disposition=r["disposition"],
            revision=ref("revision", r["revision_id"]) if r["revision_id"] else None,
            inventoryDetail=meta(json.loads(r["details"])),
        )
    for r in db.execute("SELECT * FROM accession ORDER BY id"):
        yield row(
            "accession",
            [r["id"]],
            "Accession",
            "accession",
            originalId=r["id"],
            tier=r["tier"],
            title=r["title"],
            sourceUri=r["uri"],
            availability=r["availability"],
            revision=ref("revision", r["revision_id"]) if r["revision_id"] else None,
            accessionDetail=meta(json.loads(r["details"])),
        )
    for r in db.execute(
        "SELECT * FROM ledger.usage_decision ORDER BY revision_id,scope"
    ):
        yield row(
            "usage",
            [r["revision_id"], r["scope"]],
            "UsageDecision",
            "ledger.usage_decision",
            revision=ref("revision", r["revision_id"]),
            scope=r["scope"],
            status=r["status"],
            basis=meta(json.loads(r["basis_json"])),
        )


def _entities(db):
    for r in db.execute(
        """SELECT n.*,c.predicate,c.subject_id,c.object_id,c.polarity,c.experience,c.time_scope,c.value_scope,
        c.uncertainty,c.original_state,lc.text claim_text,lc.provenance_json,le.record_json
        FROM node n LEFT JOIN claim c ON n.id=c.id LEFT JOIN ledger.claim lc ON c.id=lc.id
        LEFT JOIN ledger.entity le ON n.id=le.id ORDER BY n.id"""
    ):
        fields = {"originalId": r["id"], "label": r["label"], "state": r["state"]}
        if r["kind"] == "Statement":
            fields.update(
                predicate=r["predicate"],
                subject=ref("node", r["subject_id"]),
                object=ref("node", r["object_id"]),
                originalState=r["original_state"],
                originalCandidateText=r["claim_text"],
                polarity=r["polarity"],
                experience=r["experience"],
                timeScope=meta(json.loads(r["time_scope"])),
                valueScope=meta(json.loads(r["value_scope"])),
                uncertainty=meta(json.loads(r["uncertainty"])),
                reviewProvenance=meta(json.loads(r["provenance_json"])),
            )
        if r["record_json"]:
            rec = json.loads(r["record_json"])
            for k in (
                "scope",
                "normalized",
                "record",
                "activity_kind",
                "declared_kind",
                "narrator_id",
            ):
                if rec.get(k) is not None:
                    fields[k] = (
                        meta(rec[k]) if isinstance(rec[k], (dict, list)) else rec[k]
                    )
        if r["kind"] == "TimeExpression" and r["state"] == "literal_only":
            # A year embedded in a quoted expression need not be the event's date.
            m = re.fullmatch(
                r"(\d{4})(년대|년도?|년\d{1,2}월(?:\d{1,2}일)?|[-./]\d{1,2}[-./]\d{1,2})",
                r["label"],
            )
            if m:
                fields["literalYear"] = int(m[1])
        yield row("node", [r["id"]], ["ArchiveNode", r["kind"]], "node", **fields)
    for p, domain, target in db.execute("SELECT * FROM signature ORDER BY 1,2,3"):
        yield row(
            "signature",
            [p, domain, target],
            "RelationSignature",
            "signature",
            predicate=p,
            domainKind=domain,
            rangeKind=target,
        )
    for r in db.execute("SELECT * FROM edge ORDER BY origin,predicate,target,layer"):
        yield row(
            "edge",
            [r["origin"], r["predicate"], r["target"], r["layer"]],
            "QualifiedGraphRelation",
            "edge",
            origin=ref("node", r["origin"]),
            target=ref("node", r["target"]),
            predicate=r["predicate"],
            signature=ref("signature", r["predicate"], r["domain"], r["range"]),
            domainKind=r["domain"],
            rangeKind=r["range"],
            layer=r["layer"],
            relationState=r["state"],
        )
    for cid, eid, lo, hi, txt in db.execute(
        "SELECT * FROM support ORDER BY claim_id,evidence_id,start_offset,end_offset"
    ):
        yield row(
            "support",
            [cid, eid, lo, hi],
            "ClaimEvidenceAnchor",
            "support",
            claim=ref("node", cid),
            evidence=ref("evidence", eid),
            startOffset=lo,
            endOffset=hi,
            quote=txt,
            offsetUnit="Unicode code point; half-open",
            scope="exact quote anchor for imported assertion",
        )
    for eid, node, lo, hi, txt, kind in db.execute(
        "SELECT * FROM mention ORDER BY evidence_id,node_id,start_offset,end_offset"
    ):
        yield row(
            "mention",
            [eid, node, lo, hi],
            "LiteralMention",
            "mention",
            evidence=ref("evidence", eid),
            mentionedNode=ref("node", node),
            literal=txt,
            startOffset=lo,
            endOffset=hi,
            offsetUnit="Unicode code point; half-open",
            mentionKind=kind,
            scope="literal match only",
        )
    for left, right, rule, scope in db.execute(
        "SELECT * FROM conflict_candidate ORDER BY left_id,right_id,rule"
    ):
        yield row(
            "conflict",
            [left, right, rule],
            "ConflictCandidate",
            "conflict_candidate",
            leftClaim=ref("node", left),
            rightClaim=ref("node", right),
            rule=rule,
            reviewScope=meta(json.loads(scope)),
            state="requires_review",
        )


def _scenes(db):
    for r in db.execute("SELECT * FROM scene ORDER BY id"):
        yield row(
            "scene",
            [r["id"]],
            "OralScene",
            "scene",
            originalId=r["id"],
            revision=ref("revision", r["revision_id"]),
            speaker=ref("speaker", r["revision_id"], r["speaker_id"]),
            recordedPersonId=r["person_id"],
            startSample=r["start_sample"],
            endSample=r["end_sample"],
            sampleRate=r["sample_rate"],
            boundary=r["boundary"],
            questionStatus=r["question_status"],
        )
    for r in db.execute("SELECT * FROM scene_member ORDER BY evidence_id"):
        yield row(
            "member",
            [r["evidence_id"]],
            "SceneMember",
            "scene_member",
            evidence=ref("evidence", r["evidence_id"]),
            scene=ref("scene", r["scene_id"]),
            position=r["position"],
            role=r["role"],
            tags=meta(json.loads(r["tags_json"])),
        )
    for r in db.execute("SELECT * FROM route ORDER BY origin,target,relation,via"):
        relation, via = r["relation"], r["via"]
        namespace = (
            "revision"
            if relation == "same_web_offsets"
            else "scene"
            if relation == "same_reviewed_scene"
            else None
            if relation == "scene_continuation"
            else "node"
        )
        yield row(
            "route",
            [r["origin"], r["target"], relation, via],
            "EvidenceNavigationRoute",
            "route",
            origin=ref("evidence", r["origin"]),
            target=ref("evidence", r["target"]),
            predicate=relation,
            via=ref(namespace, via) if namespace else None,
            viaLabel=None if namespace else via,
            score=r["score"],
            scope="retrieval only",
        )
    for r in db.execute(
        "SELECT * FROM ledger.context_interviewer_turn ORDER BY turn_id"
    ):
        yield row(
            "context-turn",
            [r["turn_id"]],
            "InterviewerContext",
            "ledger.context_interviewer_turn",
            originalId=r["turn_id"],
            source=ref("source", r["source_id"]),
            recordedSpeakerId=r["speaker_id"],
            startSample=r["start_sample"],
            endSample=r["end_sample"],
            sampleRate=r["sample_rate"],
            transcript=r["text"],
            status=r["status"],
            role="interviewer",
            scope="context only",
        )


def _relations(db):
    # All named tuple fields constitute a stable incidence identity. The identifiers
    # are namespaced even when different input collections reuse a raw string ID.
    specs = [
        (
            "revision_file",
            "RevisionFile",
            "revision_id,path,relation",
            {"revision_id": ("revision", "revision"), "path": ("file", "file")},
            {},
        ),
        (
            "evidence_file",
            "EvidenceFile",
            "evidence_id,path,relation",
            {"evidence_id": ("evidence", "evidence"), "path": ("file", "file")},
            {},
        ),
        (
            "evidence_node",
            "EvidenceNodeLink",
            "evidence_id,node_id",
            {"evidence_id": ("evidence", "evidence"), "node_id": ("node", "node")},
            {},
        ),
        (
            "accession_link",
            "RelatedAccession",
            "origin,target",
            {"origin": ("origin", "accession"), "target": ("target", "accession")},
            {},
        ),
        (
            "disposition",
            "AnchorDisposition",
            "evidence_id,claim_id,note",
            {"evidence_id": ("evidence", "evidence"), "claim_id": ("claim", "node")},
            {},
        ),
        (
            "adjacency",
            "TurnAdjacency",
            "origin,target,relation",
            {"origin": ("origin", "evidence"), "target": ("target", "evidence")},
            {"scope": "recorded adjacency only"},
        ),
        (
            "ledger.evidence_variant",
            "TranscriptOrReadingVariant",
            "evidence_id,parent_id,layer",
            {
                "evidence_id": ("variant", "evidence"),
                "parent_id": ("parentEvidence", "evidence"),
            },
            {},
        ),
        (
            "ledger.context_external_link",
            "ExternalTranscriptAlignment",
            "external_id,segment_id",
            {
                "external_id": ("unconfirmedTranscript", "evidence"),
                "segment_id": ("audioSpan", "evidence"),
            },
            {"scope": "candidate overlap only"},
        ),
        (
            "ledger.context_interviewer_component",
            "ContextTurnComponent",
            "turn_id,segment_id",
            {
                "turn_id": ("contextTurn", "context-turn"),
                "segment_id": ("component", "evidence"),
            },
            {},
        ),
        (
            "ledger.context_composed_question_link",
            "PossibleQuestionAnswerLink",
            "anchor_id,turn_id",
            {
                "anchor_id": ("residentAnchor", "evidence"),
                "turn_id": ("interviewerTurn", "context-turn"),
            },
            {"scope": "context only"},
        ),
    ]
    for table, kind, key, refs, constants in specs:
        for r in db.execute("SELECT * FROM " + table + " ORDER BY " + key):
            attrs = {k: r[k] for k in r.keys() if k not in refs}
            attrs.update(
                {name: ref(ns, r[column]) for column, (name, ns) in refs.items()}
            )
            yield row(
                "relation-" + table.replace(".", "-"),
                [r[k] for k in key.split(",")],
                kind,
                table,
                **attrs,
                **constants,
            )
    for r in db.execute(
        "SELECT * FROM ledger.evidence_review ORDER BY evidence_id,kind"
    ):
        yield row(
            "review",
            [r["evidence_id"], r["kind"]],
            "SourceReview",
            "ledger.evidence_review",
            evidence=ref("evidence", r["evidence_id"]),
            reviewKind=r["kind"],
            provenance=meta(json.loads(r["provenance_json"])),
        )
    for name, value in db.execute("SELECT * FROM build_summary ORDER BY name"):
        yield row(
            "audit",
            [name],
            "DatabaseAuditMetric",
            "build_summary",
            name=name,
            value=meta(json.loads(value)),
        )


def _records(db, edition):
    yield row(
        "edition",
        [edition],
        "ArchiveEdition",
        "edition",
        sqliteSha256=edition,
        scope="local private oral-history research",
        schemaVersion=1,
        coordinateConvention="Unicode code points [start,end), PCM sample frames [start,end)",
    )
    yield from _sources(db)
    yield from _entities(db)
    yield from _scenes(db)
    yield from _relations(db)


def write_graph(path, db, edition):
    with path.open("wb") as f:
        f.write(("{" + '"@context":' + js(CONTEXT) + ',"@graph":[\n').encode())
        first = True
        for r in _records(db, edition):
            if not first:
                f.write(b",\n")
            first = False
            f.write(js(r).encode())
        f.write(b"\n]}\n")
        f.flush()
        os.fsync(f.fileno())


def _iterfile(path):
    # Parse the self-contained JSON array incrementally. Each output node occupies
    # one physical line, even where a quotation includes embedded LF or NUL.
    with path.open("rb") as f:
        expected = ("{" + '"@context":' + js(CONTEXT) + ',"@graph":[\n').encode()
        if next(f, None) != expected:
            raise ValueError("Unexpected JSON-LD header")
        for line in f:
            if line.endswith(b",\n"):
                yield json.loads(line[:-2])
                continue
            yield json.loads(line)
            if next(f, None) != b"]}\n" or f.read(1):
                raise ValueError("Malformed final JSON-LD delimiter")
            return
    raise ValueError("Unterminated JSON-LD graph")


def _links(record):
    # All nested arbitrary source objects are typed JSON literals. They must
    # never be interpreted as graph edges or merged into identities.
    return [
        v["@id"] for v in record.values() if isinstance(v, dict) and set(v) == {"@id"}
    ]


def validate(path, db, edition):
    counts = Counter()
    types = Counter()
    states = Counter()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, closing(
        sqlite3.connect(Path(tmp) / "audit.sqlite3")
    ) as check:
        check.execute("PRAGMA journal_mode=OFF")
        check.execute("PRAGMA synchronous=OFF")
        check.executescript(
            """CREATE TABLE n(id TEXT PRIMARY KEY,kind TEXT,state TEXT,role TEXT);
               CREATE TABLE endpoint(id TEXT PRIMARY KEY); CREATE TABLE witness(id TEXT PRIMARY KEY,text TEXT);
               CREATE TABLE anchor(target TEXT,start INT,end INT,quote TEXT); CREATE TABLE typed(source TEXT,domain TEXT,target TEXT,range TEXT);"""
        )
        for rec in _iterfile(path):
            typ = rec["@type"]
            kind = typ[-1] if isinstance(typ, list) else typ
            if not rec["@id"].startswith(NS) or not isinstance(kind, str):
                raise ValueError("Invalid archive identifier or type")
            check.execute(
                "INSERT INTO n VALUES (?,?,?,?)",
                (rec["@id"], kind, rec.get("state"), rec.get("role")),
            )
            check.executemany(
                "INSERT OR IGNORE INTO endpoint VALUES (?)", [(s,) for s in _links(rec)]
            )
            types[kind] += 1
            counts[rec["sourceTable"]] += 1
            if kind == "ArchiveEdition" and rec["sqliteSha256"] != edition:
                raise ValueError("Wrong archive edition")
            if kind == "EvidenceSpan":
                check.execute(
                    "INSERT INTO witness VALUES (?,?)",
                    (rec["@id"], rec.get("text") or ""),
                )
                if rec.get("role") in {
                    "interviewer",
                    "other",
                    "unconfirmed_speaker",
                } and rec.get("eligibility") not in {"context_only", "source_only"}:
                    raise ValueError("Unconfirmed speech promoted to factual testimony")
            elif kind in {"ClaimEvidenceAnchor", "LiteralMention"}:
                check.execute(
                    "INSERT INTO anchor VALUES (?,?,?,?)",
                    (
                        rec["evidence"]["@id"],
                        rec["startOffset"],
                        rec["endOffset"],
                        rec.get("quote", rec.get("literal")),
                    ),
                )
                if kind == "LiteralMention" and rec["scope"] != "literal match only":
                    raise ValueError("Promoted literal mention")
            elif kind == "QualifiedGraphRelation":
                check.execute(
                    "INSERT INTO typed VALUES (?,?,?,?)",
                    (
                        rec["origin"]["@id"],
                        rec["domainKind"],
                        rec["target"]["@id"],
                        rec["rangeKind"],
                    ),
                )
            elif kind == "Statement":
                states[rec["state"]] += 1
                if rec["state"] not in {"migration_candidate", "held"}:
                    raise ValueError("Unsupported promotion of a migrated statement")
            elif (
                kind == "InventoryRecord"
                and rec["disposition"] == "missing"
                and "revision" in rec
            ):
                raise ValueError("Missing source represented as acquired revision")
        dangling = check.execute(
            "SELECT count(*) FROM endpoint e LEFT JOIN n ON n.id=e.id WHERE n.id IS NULL"
        ).fetchone()[0]
        wrong = check.execute(
            "SELECT count(*) FROM typed t JOIN n a ON t.source=a.id JOIN n b ON t.target=b.id WHERE a.kind!=t.domain OR b.kind!=t.range"
        ).fetchone()[0]
        check.create_function(
            "exact_slice",
            4,
            lambda t, a, b, q: t is not None and 0 <= a < b <= len(t) and t[a:b] == q,
        )
        bad = check.execute(
            "SELECT count(*) FROM anchor a LEFT JOIN witness w ON w.id=a.target WHERE NOT exact_slice(w.text,a.start,a.end,a.quote)"
        ).fetchone()[0]
        referenced = check.execute("SELECT count(*) FROM endpoint").fetchone()[0]
        if dangling or wrong or bad:
            raise ValueError(
                f"Graph closure/typing/span errors: {dangling}, {wrong}, {bad}"
            )
    # These SQL tables are embedded one-to-one into more expressive records.
    if types["Statement"] != db.execute("SELECT count(*) FROM claim").fetchone()[0]:
        raise ValueError("Claim projection mismatch")
    if counts["evidence"] != db.execute("SELECT count(*) FROM evidence").fetchone()[0]:
        raise ValueError("Evidence denominator changed")
    expected = {
        "edition": 1,
        "distinct_source": db.execute(
            "SELECT count(DISTINCT source_id) FROM revision"
        ).fetchone()[0],
        "distinct_speaker": db.execute(
            "SELECT count(*) FROM (SELECT DISTINCT revision_id,speaker_id FROM evidence WHERE speaker_id IS NOT NULL)"
        ).fetchone()[0],
    }
    tables = [
        r[0]
        for r in db.execute("SELECT name FROM main.sqlite_master WHERE type='table'")
    ]
    ledger_tables = [
        "usage_decision",
        "evidence_variant",
        "evidence_review",
        "context_external_link",
        "context_interviewer_turn",
        "context_interviewer_component",
        "context_composed_question_link",
    ]
    for name in [t for t in tables if t not in {"claim", "accession_text"}] + [
        "ledger." + t for t in ledger_tables
    ]:
        expected[name] = db.execute("SELECT count(*) FROM " + name).fetchone()[0]
    if any(counts[k] != n for k, n in expected.items()) or set(counts) - set(expected):
        raise ValueError("JSON-LD/SQLite row totals differ")
    return {
        "records": sum(counts.values()),
        "distinct_referenced_endpoints": referenced,
        "dangling_endpoints": dangling,
        "invalid_relation_domain_or_range": wrong,
        "invalid_source_offsets": bad,
        "source_table_counts": dict(sorted(expected.items())),
        "types": dict(sorted(types.items())),
        "assertion_states": dict(sorted(states.items())),
        "embedded_sql_tables": {
            "claim": "fields on Statement nodes",
            "accession_text": "original text/locator on EvidenceSpan",
        },
    }


def export(database=DEFAULT, destination=OUTPUT, verify_only=False):
    database = Path(database).resolve()
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination == database or destination.suffix != ".jsonld":
        raise ValueError("Choose a .jsonld file distinct from the source database")
    digest = checksum(database)
    with closing(open_ontology(database)) as db, tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".jsonld-"
    ) as tmp:
        artifact = destination if verify_only else Path(tmp) / destination.name
        if not verify_only:
            write_graph(artifact, db, digest)
        audit = validate(artifact, db, digest)
        if checksum(database) != digest:
            raise ValueError("Source database changed during export")
        receipt = {
            "format": "JSON-LD 1.1 with inline offline context",
            "artifact": destination.name,
            "artifact_bytes": artifact.stat().st_size,
            "sha256": checksum(artifact),
            "source_database_sha256": digest,
            **audit,
        }
        if not verify_only:
            note = Path(tmp) / RECEIPT
            note.write_text(
                json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
            )
            for f in (artifact, note):
                os.chmod(f, 0o600)
            os.replace(artifact, destination)
            os.replace(note, destination.with_name(RECEIPT))
        return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    result = export(args.database, args.out, args.verify_only)
    print(
        js(
            {
                k: result[k]
                for k in (
                    "artifact",
                    "artifact_bytes",
                    "sha256",
                    "records",
                    "dangling_endpoints",
                    "invalid_relation_domain_or_range",
                    "invalid_source_offsets",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
