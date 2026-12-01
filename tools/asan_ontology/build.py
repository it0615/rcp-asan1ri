"""Build the local source-first Asan oral-history ontology and inspect its anchors.

python3 -m tools.asan_ontology.build
python3 -m tools.asan_ontology.build --inspect SRC001-SEG000005

The graph stores selectors, typed incidences and semantic status. Verbatim ledger
rows and original review records stay in the pinned read-only ledger. Mentions,
adjacencies, catalog classifications and imported claims are discovery layers.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "output/graphrag-rebuild-20261129"
DEFAULT = FOLDER / "skills-ontology/ontology.sqlite3"
LEDGER = FOLDER / "candidate-v1/research.sqlite3"
SCENES = FOLDER / "selective-v5/scenes.sqlite3"
MATERIALS = FOLDER / "materials/accessions.json"
KG = ROOT / "output/asan1ri-web-20261107/combined-data-v1/knowledge-graph/graph.sqlite3"
NAV = ROOT / "output/classification-review-20261107/navigation-graph"
SCHEMA_VERSION = 1
DATE = re.compile(
    r"(?<!\d)(?:1[0-9]{3}|20[0-9]{2})\s*년(?:대|도|(?:\s*(?:1[0-2]|0?[1-9])\s*월(?:\s*(?:3[01]|[12]\d|0?[1-9])\s*일)?))?|(?<!\d)(?:1\d{3}|20\d{2})[-./](?:1[0-2]|0?[1-9])[-./](?:3[01]|[12]\d|0?[1-9])(?!\d)"
)
DDL = """
CREATE TABLE input_file(name TEXT PRIMARY KEY,path TEXT NOT NULL,sha256 TEXT NOT NULL);
CREATE TABLE revision(id TEXT PRIMARY KEY,source_id TEXT NOT NULL,kind TEXT NOT NULL,uri TEXT,
                      sha256 TEXT NOT NULL,origin TEXT NOT NULL);
CREATE TABLE evidence(id TEXT PRIMARY KEY,revision_id TEXT NOT NULL REFERENCES revision,kind TEXT NOT NULL,
    role TEXT NOT NULL,status TEXT NOT NULL,eligibility TEXT NOT NULL,has_text INT NOT NULL,
    speaker_id TEXT,person_id TEXT,start_sample INTEGER,end_sample INTEGER,sample_rate INTEGER,page TEXT,
    text_origin TEXT NOT NULL);
CREATE INDEX evidence_revision ON evidence(revision_id);
CREATE TABLE accession(id TEXT PRIMARY KEY,tier TEXT NOT NULL,title TEXT NOT NULL,uri TEXT,
    availability TEXT NOT NULL,revision_id TEXT REFERENCES revision,details TEXT NOT NULL);
CREATE TABLE accession_link(origin TEXT REFERENCES accession,target TEXT REFERENCES accession,PRIMARY KEY(origin,target));
CREATE TABLE accession_text(id TEXT PRIMARY KEY REFERENCES evidence,text TEXT NOT NULL,locator TEXT NOT NULL);
CREATE TABLE inventory(id TEXT PRIMARY KEY,kind TEXT NOT NULL,uri TEXT,disposition TEXT NOT NULL,
    revision_id TEXT REFERENCES revision,details TEXT NOT NULL);
CREATE TABLE raw_file(path TEXT PRIMARY KEY,expected_sha256 TEXT,actual_sha256 TEXT,bytes INTEGER,
    availability TEXT NOT NULL,discovered_in TEXT);
CREATE TABLE revision_file(revision_id TEXT REFERENCES revision,path TEXT REFERENCES raw_file,
    relation TEXT NOT NULL,PRIMARY KEY(revision_id,path,relation));
CREATE TABLE evidence_file(evidence_id TEXT REFERENCES evidence,path TEXT REFERENCES raw_file,
    relation TEXT NOT NULL,PRIMARY KEY(evidence_id,path,relation));
CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT NOT NULL,label TEXT NOT NULL,state TEXT NOT NULL,
    UNIQUE(id,kind));
CREATE TABLE signature(predicate TEXT,domain TEXT,range TEXT,PRIMARY KEY(predicate,domain,range));
CREATE TABLE edge(origin TEXT NOT NULL,domain TEXT NOT NULL,predicate TEXT NOT NULL,target TEXT NOT NULL,
    range TEXT NOT NULL,layer TEXT NOT NULL,state TEXT NOT NULL,
    FOREIGN KEY(origin,domain) REFERENCES node(id,kind),FOREIGN KEY(target,range) REFERENCES node(id,kind),
    FOREIGN KEY(predicate,domain,range) REFERENCES signature,
    PRIMARY KEY(origin,predicate,target,layer));
CREATE INDEX edge_target ON edge(target,predicate);
CREATE TABLE support(claim_id TEXT REFERENCES claim,evidence_id TEXT REFERENCES evidence,
    start_offset INTEGER NOT NULL,end_offset INTEGER NOT NULL,quote TEXT NOT NULL,
    PRIMARY KEY(claim_id,evidence_id,start_offset,end_offset));
CREATE INDEX support_by_evidence ON support(evidence_id);
CREATE TABLE claim(id TEXT PRIMARY KEY REFERENCES node,predicate TEXT NOT NULL,state TEXT NOT NULL,
    subject_id TEXT REFERENCES node,object_id TEXT REFERENCES node,polarity TEXT NOT NULL,experience TEXT NOT NULL,
    time_scope TEXT NOT NULL,value_scope TEXT NOT NULL,uncertainty TEXT NOT NULL,original_state TEXT NOT NULL);
CREATE TABLE disposition(evidence_id TEXT REFERENCES evidence,claim_id TEXT REFERENCES claim,note TEXT NOT NULL,
    PRIMARY KEY(evidence_id,claim_id,note));
CREATE TABLE evidence_node(evidence_id TEXT REFERENCES evidence,node_id TEXT REFERENCES node,PRIMARY KEY(evidence_id,node_id));
CREATE TABLE scene(id TEXT PRIMARY KEY, revision_id TEXT REFERENCES revision,speaker_id TEXT,person_id TEXT,
    start_sample INTEGER,end_sample INTEGER,sample_rate INTEGER,boundary TEXT,question_status TEXT);
CREATE TABLE scene_member(evidence_id TEXT PRIMARY KEY REFERENCES evidence,scene_id TEXT REFERENCES scene,
    position INTEGER,role TEXT,tags_json TEXT);
CREATE INDEX by_scene ON scene_member(scene_id,position);
CREATE TABLE adjacency(origin TEXT REFERENCES evidence,target TEXT REFERENCES evidence,relation TEXT,
    gap_samples INTEGER,state TEXT,PRIMARY KEY(origin,target,relation));
CREATE TABLE route(origin TEXT REFERENCES evidence,target TEXT REFERENCES evidence,relation TEXT,via TEXT,
    score REAL NOT NULL,PRIMARY KEY(origin,target,relation,via));
CREATE INDEX route_lookup ON route(origin,score DESC,target);
CREATE TABLE mention(evidence_id TEXT REFERENCES evidence,node_id TEXT REFERENCES node,start_offset INTEGER,end_offset INTEGER,
    literal TEXT NOT NULL,kind TEXT NOT NULL,PRIMARY KEY(evidence_id,node_id,start_offset,end_offset));
CREATE INDEX mention_lookup ON mention(node_id,evidence_id);
CREATE TABLE conflict_candidate(left_id TEXT REFERENCES claim,right_id TEXT REFERENCES claim,
    rule TEXT,scope TEXT NOT NULL,PRIMARY KEY(left_id,right_id,rule),CHECK(left_id<right_id));
CREATE TABLE build_summary(name TEXT PRIMARY KEY,value_json TEXT NOT NULL);
"""


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read(path):
    return json.loads(path.read_bytes())


def _lines(path):
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f if line.strip())


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=8)
def _checked_hash(path, fingerprint):
    return _hash(Path(path))


def _uri(path):
    return Path(path).resolve().as_uri() + "?mode=ro&immutable=1"


def open_ontology(path=None):
    from .archive_path import archive_path
    db = sqlite3.connect(_uri(path or DEFAULT), uri=True)
    db.row_factory = sqlite3.Row
    try:
        row = db.execute(
            "SELECT path,sha256 FROM input_file WHERE name='ledger'"
        ).fetchone()
        ledger_path = archive_path(row[0])
        stat = ledger_path.stat()
        signature = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        if _checked_hash(ledger_path, signature) != row[1]:
            raise ValueError("Ontology and source ledger differ")
        db.execute("ATTACH DATABASE ? AS ledger", (_uri(ledger_path),))
        db.execute("PRAGMA query_only=ON")
        return db
    except BaseException:
        db.close()
        raise


def _eligibility(kind, status, text):
    if not text or not text.strip():
        return "source_only"
    if kind == "audio" and status == "reviewed":
        return "attributed_resident"
    return {
        "book": "provisional_ocr",
        "web_capture": "captured_document",
        "web": "captured_document",
        "public_catalog": "dated_catalog",
        "photo": "caption_only",
        "questionnaire": "workflow_only",
        "consent_template": "workflow_only",
    }.get(kind, "context_only")


def _inputs(db):
    paths = {
        "ledger": LEDGER,
        "scenes": SCENES,
        "kg": KG,
        "accessions": MATERIALS,
        "ledger_manifest": LEDGER.with_name("manifest.json"),
        "navigation_manifest": NAV / "manifest.json",
        "nav_nodes": NAV / "nodes.jsonl",
        "nav_edges": NAV / "edges.jsonl",
        "navigation_adjudications": NAV / "adjudications.jsonl",
        "navigation_reviews": NAV / "classification_reviews.jsonl",
    }
    nav = _read(paths["navigation_manifest"])
    pins = {
        "ledger": _read(paths["ledger_manifest"])["database_sha256"],
        "kg": nav["source_outputs"]["graph.sqlite3"],
        **{
            name: nav["outputs"][paths[name].name]
            for name in (
                "nav_nodes",
                "nav_edges",
                "navigation_adjudications",
                "navigation_reviews",
            )
        },
    }
    for name, path in paths.items():
        actual = _hash(path)
        if name in pins and pins[name] != actual:
            raise ValueError(f"Input digest differs: {name}")
        db.execute("INSERT INTO input_file VALUES (?,?,?)", (name, str(path), actual))
    for alias, path in (("ledger", LEDGER), ("sdb", SCENES), ("kg", KG)):
        db.execute(f"ATTACH DATABASE ? AS {alias}", (_uri(path),))
    scene_ledger = db.execute(
        "SELECT value FROM sdb.metadata WHERE key='ledger_sha256'"
    ).fetchone()
    if not scene_ledger or scene_ledger[0] != pins["ledger"]:
        raise ValueError("Scene membership belongs to a different source ledger")


def _copy_ledger(db):
    db.execute(
        """INSERT INTO revision SELECT id,source_id,kind,uri,sha256,'ledger' FROM ledger.source_revision"""
    )
    db.execute(
        """INSERT INTO inventory SELECT i.id,i.kind,i.uri,i.disposition,r.id,i.detail_json
                  FROM ledger.source_inventory i LEFT JOIN revision r ON r.id=i.id OR
                  (i.kind='unresolved' AND r.id=json_extract(i.detail_json,'$.resolution_source_revision_id'))"""
    )
    db.create_function("eligibility", 3, _eligibility)
    db.execute(
        """INSERT INTO evidence SELECT e.id,e.revision_id,e.kind,e.role,e.status,
        CASE WHEN length(trim(c.text))>0 AND length(trim(e.text))=0 THEN 'context_only'
             ELSE eligibility(e.kind,e.status,e.text) END,
        (length(trim(e.text))>0 OR coalesce(length(trim(c.text))>0,0)),
        json_extract(locator_json,'$.speaker_id'),json_extract(locator_json,'$.person_id'),
        coalesce(json_extract(locator_json,'$.start_sample'),json_extract(locator_json,'$.start_hint_sample')),
        coalesce(json_extract(locator_json,'$.end_sample'),json_extract(locator_json,'$.end_hint_sample')),
        json_extract(locator_json,'$.sample_rate'),coalesce(json_extract(locator_json,'$.printed_page'),
        json_extract(locator_json,'$.page'),json_extract(locator_json,'$.pdf_page_number')),
        CASE WHEN length(trim(c.text))>0 AND length(trim(e.text))=0 THEN 'context_transcript' ELSE 'evidence_span' END
        FROM ledger.evidence_span e LEFT JOIN ledger.context_transcript c ON e.id=c.segment_id"""
    )
    records = _read(MATERIALS)["records"]
    for r in records:
        rev = None
        if r.get("path"):
            rev = f"{r['id']}@{r['sha256']}"
            db.execute(
                "INSERT INTO revision VALUES (?,?,?,?,?,?)",
                (rev, r["id"], r["tier"], r["path"], r["sha256"], "accession"),
            )
        db.execute(
            "INSERT INTO accession VALUES (?,?,?,?,?,?,?)",
            (
                r["id"],
                r["tier"],
                r["title"],
                r.get("path", r.get("uri")),
                r["availability"],
                rev,
                _dump({k: v for k, v in r.items() if k not in {"passages", "related"}}),
            ),
        )
        for p in r.get("passages", []):
            key = "accession:" + p["id"]
            db.execute(
                "INSERT INTO evidence VALUES (?,?,?,?,?,?,1,NULL,NULL,NULL,NULL,NULL,?,'accession_text')",
                (
                    key,
                    rev,
                    r["tier"],
                    "editorial_or_workflow",
                    "local_file_verified",
                    "context_only",
                    p["position"].get("editorial_section_page"),
                ),
            )
            db.execute(
                "INSERT INTO accession_text VALUES (?,?,?)",
                (key, p["text"], _dump(p["position"])),
            )
    for r in records:
        db.executemany(
            "INSERT INTO accession_link VALUES (?,?)",
            [(r["id"], v) for v in r["related"]],
        )
    db.execute(
        """INSERT INTO scene SELECT id,revision_id,speaker_id,person_id,start_sample,end_sample,sample_rate,
                  boundary,question_status FROM sdb.scene"""
    )
    db.execute(
        "INSERT INTO scene_member SELECT evidence_id,scene_id,position,role,tags_json FROM sdb.member"
    )
    db.execute(
        "INSERT INTO adjacency SELECT anchor_id,neighbor_id,relation,gap_samples,status FROM ledger.context_link"
    )
    # All interviewer alignments, transcription variants and review records remain accessible as ledger.*.
    db.execute(
        """INSERT INTO route SELECT a.evidence_id,b.evidence_id,'same_reviewed_scene',a.scene_id,0.86
                  FROM scene_member a JOIN scene_member b ON a.scene_id=b.scene_id
                  WHERE a.evidence_id!=b.evidence_id AND abs(a.position-b.position)<=2"""
    )
    db.execute(
        """INSERT INTO route SELECT earlier_row,later_row,'scene_continuation',relation,0.82 FROM sdb.continuity
                  UNION SELECT later_row,earlier_row,'scene_continuation',relation,0.82 FROM sdb.continuity"""
    )


def _assets(db):
    # The input ledger pins all previously inventoried local byte streams. Also enumerate
    # original collection directories so files added after the frozen register are visible.
    pins = dict(db.execute("SELECT path,sha256 FROM ledger.snapshot_pin"))
    bindings = set()
    roots = [
        ROOT / "data/original",
        ROOT / "output/interview-intake/asan1ri-session2-20261023/data/original",
        Path.home() / "Desktop/rcp/아산1리",
        Path.home() / "Desktop/아산1리",
        Path.home() / "Downloads/인터뷰 이미지&영상 원본 데이터",
        Path.home() / "Downloads/drive-download-20260920T022808Z-1-001",
    ]

    def bind(rev, path, relation, expected=None):
        if path:
            path = str(path)
            old = pins.setdefault(path, expected)
            if old and expected and old != expected:
                raise ValueError("Conflicting checksums for source " + path)
            bindings.add((rev, path, relation))

    for rev, kind, uri, digest, meta in db.execute(
        "SELECT id,kind,uri,sha256,metadata_json FROM ledger.source_revision"
    ):
        m = json.loads(meta)
        if uri.startswith("/"):
            bind(rev, uri, "original", digest)
        if kind == "audio":
            for name, item in m["files"].items():
                bind(rev, item["path"], name, item["sha256"])
        if kind == "book_page":
            bind(rev, m["ocr_path"], "ocr_layers", m["ocr_sha256"])
        if kind == "web":
            for k in ("raw_snapshot", "text_snapshot"):
                bind(rev, m[k + "_path"], k, m[k]["sha256"])
        if kind == "public_catalog":
            bind(rev, m["catalog_path"], "catalog_projection", digest)
        if kind == "photo":
            for p in m["paths"]:
                bind(rev, p, "original_or_identical_copy", digest)
    for rev, uri, digest in db.execute(
        "SELECT id,uri,sha256 FROM revision WHERE origin='accession'"
    ):
        bind(rev, uri, "accessioned_file", digest)
    discovered = {}
    for root in roots:
        if root.exists():
            for f in sorted(root.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    discovered[str(f)] = str(root)
    # Normalize NFC/NFD only to match byte-identical filesystem spellings; keep every frozen path.
    import unicodedata

    def norm(p):
        return unicodedata.normalize("NFC", p)

    recorded = {norm(k): k for k in pins}
    discoveries = {recorded.get(norm(k), k): v for k, v in discovered.items()}
    rows = []
    for p in sorted(pins.keys() | discoveries.keys()):
        f = Path(p)
        expected = pins.get(p)
        if f.is_file():
            actual = _hash(f)
            state = (
                "verified"
                if actual == expected
                else (
                    "unregistered_local_file" if not expected else "checksum_mismatch"
                )
            )
            size = f.stat().st_size
        else:
            actual = None
            state = "missing"
            size = None
        rows.append((p, expected, actual, size, state, discoveries.get(p)))
    db.executemany("INSERT INTO raw_file VALUES (?,?,?,?,?,?)", rows)
    db.executemany("INSERT INTO revision_file VALUES (?,?,?)", sorted(bindings))
    # Selector-level links distinguish the actual PCM parent, original page,
    # OCR layer and ASR artifact from the aggregate source revision.
    for field, relation in (
        ("path", "audio_pcm"),
        ("artifact_path", "asr_artifact"),
        ("image_path", "page_image"),
        ("ocr_path", "ocr_record"),
        ("catalog_path", "catalog_record"),
        ("text_snapshot_path", "captured_text"),
        ("document_path", "template_document"),
    ):
        db.execute(
            """INSERT OR IGNORE INTO evidence_file SELECT e.id,r.path,?
            FROM ledger.evidence_span e JOIN raw_file r ON r.path=json_extract(e.locator_json,?)""",
            (relation, "$." + field),
        )
    if any(row[4] == "checksum_mismatch" for row in rows):
        raise ValueError("One or more pinned files differ from their frozen digest")


def _historical_graph(db):
    db.execute(
        """INSERT INTO node SELECT id,type,coalesce(json_extract(payload,'$.label'),
        json_extract(payload,'$.record.raw'),json_extract(payload,'$.predicate'),id),
        CASE WHEN type='Statement' THEN coalesce(json_extract(payload,'$.status'),'candidate')
             WHEN json_extract(payload,'$.candidate') THEN 'source_scoped_candidate' ELSE 'recorded' END FROM kg.nodes"""
    )
    db.execute(
        "UPDATE node SET state='migration_candidate' WHERE kind='Statement' AND state='supported'"
    )
    for r in _lines(NAV / "nodes.jsonl"):
        db.execute(
            "INSERT OR IGNORE INTO node VALUES (?,?,?,?)",
            (r["id"], r["type"], r.get("label", r["id"]), "navigation_only"),
        )
    kinds = dict(db.execute("SELECT id,kind FROM node"))

    def add_edges(rows, layer):
        batch = []
        signatures = set()
        for a, p, b, s in rows:
            sig = (p, kinds[a], kinds[b])
            signatures.add(sig)
            batch.append((a, kinds[a], p, b, kinds[b], layer, s))
        db.executemany(
            "INSERT OR IGNORE INTO signature VALUES (?,?,?)", sorted(signatures)
        )
        db.executemany(
            "INSERT OR IGNORE INTO edge VALUES (?,?,?,?,?,?,?)", sorted(batch)
        )

    add_edges(
        db.execute("SELECT source,relation,target,nature FROM kg.edges"), "canonical"
    )
    add_edges(
        (
            (
                r["from"],
                r["relation"],
                r["to"],
                r.get("adjudication", {}).get("decision", r["nature"]),
            )
            for r in _lines(NAV / "edges.jsonl")
        ),
        "navigation",
    )
    db.execute(
        """INSERT INTO evidence_node SELECT e.id,n.id FROM evidence e JOIN node n ON n.id='evidence:'||e.id"""
    )
    db.execute(
        """INSERT INTO claim SELECT c.id,c.predicate,c.state,s.entity_id,o.entity_id,
                  json_extract(c.assertion_json,'$.polarity'),json_extract(c.assertion_json,'$.experience_type'),
                  json_extract(c.assertion_json,'$.times'),json_extract(c.assertion_json,'$.values'),
                  json_extract(c.assertion_json,'$.uncertainty'),c.original_state FROM ledger.claim c
                  JOIN ledger.claim_entity s ON c.id=s.claim_id AND s.relation='subject'
                  JOIN ledger.claim_entity o ON c.id=o.claim_id AND o.relation='object'"""
    )
    db.execute(
        """INSERT INTO support SELECT claim_id,evidence_id,start_offset,end_offset,quote FROM ledger.claim_evidence"""
    )
    db.execute(
        """INSERT INTO disposition SELECT original_evidence_id,claim_id,state FROM ledger.claim_evidence_disposition"""
    )
    wrong = db.execute(
        """SELECT count(*) FROM support s JOIN ledger.evidence_span e ON e.id=s.evidence_id
                          WHERE s.start_offset<0 OR s.end_offset<=s.start_offset OR
                          substr(e.text,s.start_offset+1,s.end_offset-s.start_offset)!=s.quote"""
    ).fetchone()[0]
    if wrong:
        raise ValueError(
            f"{wrong} claim quotes do not match their exact source selectors"
        )
    db.execute(
        """INSERT INTO route
        SELECT a.evidence_id,b.evidence_id,'same_anchored_claim',c.id,0.97
        FROM claim c JOIN support a ON c.id=a.claim_id JOIN support b ON c.id=b.claim_id
        WHERE c.state='migration_candidate' AND a.evidence_id!=b.evidence_id"""
    )
    for node_id, relation, details in db.execute(
        "SELECT entity_id,relation,record_json FROM ledger.entity_navigation ORDER BY 1,2,origin_id"
    ):
        a = json.loads(details)["adjudication"]
        if a.get("decision") != "confirmed":
            continue
        for eid in a.get("evidence_ids", []):
            if not db.execute("SELECT 1 FROM evidence WHERE id=?", (eid,)).fetchone():
                continue
            if relation == "memberOfCanonical" and not any(
                db.execute(
                    "SELECT 1 FROM support s JOIN claim c ON c.id=s.claim_id WHERE c.state='migration_candidate' AND c.id=? AND s.evidence_id=?",
                    (cid, eid),
                ).fetchone()
                for cid in a.get("statement_ids", ())
            ):
                continue
            db.execute(
                "INSERT OR IGNORE INTO evidence_node VALUES (?,?)", (eid, node_id)
            )
    db.execute(
        """INSERT OR IGNORE INTO route SELECT a.evidence_id,b.evidence_id,'reviewed_navigation',a.node_id,0.90
        FROM evidence_node a JOIN evidence_node b ON a.node_id=b.node_id JOIN node n ON n.id=a.node_id
        WHERE n.kind IN ('CanonicalEntity','EventOccurrence') AND a.evidence_id!=b.evidence_id"""
    )
    # A person/place token is source-scoped in the source KG. Only reuse its
    # typed node identity. This excludes "unknown", quantities and generic values.
    db.execute(
        """WITH witnesses AS (
            SELECT DISTINCT n.id node,n.kind kind,c.id claim,s.evidence_id eid
            FROM edge e JOIN claim c ON c.id=e.origin JOIN support s ON s.claim_id=c.id
            JOIN node n ON n.id=e.target WHERE e.predicate IN ('subject','object','occurredAt')
              AND c.state='migration_candidate' AND n.kind IN ('Place','Person','Organization','Event','Object','Role')
        ), specific AS (
            SELECT node FROM witnesses GROUP BY node HAVING count(DISTINCT claim)>1
            AND count(DISTINCT eid) BETWEEN 2 AND 12)
        INSERT OR IGNORE INTO route
        SELECT a.eid,b.eid,'shared_claim_'||lower(a.kind),a.node,0.78
        FROM specific j JOIN witnesses a ON a.node=j.node JOIN witnesses b ON b.node=j.node
        WHERE a.eid!=b.eid AND a.claim!=b.claim"""
    )
    # Occurrence identity and series identity are different navigation questions.
    db.execute(
        """INSERT OR IGNORE INTO route
        SELECT a.evidence_id,b.evidence_id,'distinct_occurrences_of_series',x.target,0.72
        FROM edge x JOIN edge y ON y.target=x.target AND y.origin!=x.origin
        JOIN evidence_node a ON a.node_id=x.origin JOIN evidence_node b ON b.node_id=y.origin
        WHERE x.predicate='narrowerThan' AND y.predicate='narrowerThan'
          AND x.domain='EventOccurrence' AND y.domain='EventOccurrence' AND x.range='EventSeries'
          AND a.evidence_id!=b.evidence_id"""
    )
    # Map legacy web claims to the same captured source coordinate system, verifying
    # their overlapping Unicode text. Navigating across chunks carries no truth judgement.
    for a, rev, start, end, text in db.execute(
        """SELECT id,revision_id,json_extract(locator_json,'$.text_position.start'),
               json_extract(locator_json,'$.text_position.end'),text FROM ledger.evidence_span WHERE kind='web'"""
    ):
        for b, left, right, chunk in db.execute(
            """SELECT id,json_extract(locator_json,'$.start'),json_extract(locator_json,'$.end'),text
               FROM ledger.evidence_span WHERE revision_id=? AND kind='web_capture'""",
            (rev,),
        ):
            lo, hi = max(start, left), min(end, right)
            if (
                hi > lo
                and text[lo - start : hi - start] == chunk[lo - left : hi - left]
            ):
                for x, y in ((a, b), (b, a)):
                    db.execute(
                        "INSERT INTO route VALUES (?,?,?,?,?)",
                        (x, y, "same_web_offsets", rev, 0.94),
                    )


def _texts(db):
    return db.execute(
        """SELECT e.id,e.revision_id,e.speaker_id,e.person_id,r.source_id,
        CASE e.text_origin WHEN 'accession_text' THEN a.text WHEN 'context_transcript' THEN c.text ELSE l.text END
        FROM evidence e JOIN revision r ON r.id=e.revision_id
        LEFT JOIN ledger.evidence_span l ON l.id=e.id LEFT JOIN accession_text a ON a.id=e.id
        LEFT JOIN ledger.context_transcript c ON c.segment_id=e.id WHERE e.has_text ORDER BY e.id"""
    )


def _verify_mentions(db):
    # Some archival PDF text layers contain NUL codepoints. SQLite substr()
    # stops there; Python slicing preserves the captured Unicode coordinate system.
    sources = {r[0]: r[-1] for r in _texts(db)}
    for eid, start, end, quote in db.execute(
        "SELECT evidence_id,start_offset,end_offset,literal FROM mention"
    ):
        if (
            not 0 <= start < end <= len(sources[eid])
            or sources[eid][start:end] != quote
        ):
            raise ValueError("Invalid original Unicode mention selector: " + eid)


def _mentions(db):
    # Keep homonymous candidate mentions bound to the source/reporter scope in
    # which they were extracted. Only curated place labels and event names span sources.
    global_terms = defaultdict(set)
    scoped = defaultdict(set)

    def add(label, ident, scope=None):
        label = label.strip()
        if 2 <= len(label) <= 80 and not label.startswith("@"):
            if scope:
                scoped[label].add((scope[0], scope[1], ident))
            else:
                global_terms[label].add(ident)

    for ident, kind, label, record in db.execute(
        "SELECT id,kind,label,record_json FROM ledger.entity"
    ):
        rec = json.loads(record)
        if kind in {"CanonicalEntity", "EventOccurrence", "EventSeries"}:
            add(label, ident)
        elif kind in {"Place", "Person", "Organization", "Event", "Object", "Role"}:
            for scope in rec.get("scope", []):
                if len(scope) == 2:
                    add(label, ident, scope)
    for (meta,) in db.execute(
        "SELECT metadata_json FROM ledger.source_revision WHERE kind='public_catalog'"
    ):
        m = json.loads(meta)
        if isinstance(m.get("place"), str) and m["place"].strip():
            label = m["place"].strip()
            ident = "catalog-place:" + hashlib.sha256(label.encode()).hexdigest()
            db.execute(
                "INSERT OR IGNORE INTO node VALUES (?,?,?,?)",
                (ident, "Place", label, "catalog_label"),
            )
            add(label, ident)
            for s in m.get("place_aliases", []):
                add(s, ident)
    # Check every matching first character so overlapping and nested names survive.
    by_first = defaultdict(list)
    for term in sorted(global_terms.keys() | scoped.keys(), key=lambda s: (-len(s), s)):
        by_first[term[0]].append(term)
    starts = re.compile("[" + re.escape("".join(sorted(by_first))) + "]")
    for eid, revision, speaker, person, source, text in _texts(db):
        hits = set()
        for m in starts.finditer(text):
            for term in by_first[m.group()]:
                if not text.startswith(term, m.start()):
                    continue
                for node in global_terms.get(term, ()):
                    hits.add(
                        (
                            eid,
                            node,
                            m.start(),
                            m.start() + len(term),
                            term,
                            "catalog_or_navigation_mention",
                        )
                    )
                for src, who, node in scoped.get(term, ()):
                    if src in (source, revision) and (
                        not who or who in (speaker, person)
                    ):
                        hits.add(
                            (
                                eid,
                                node,
                                m.start(),
                                m.start() + len(term),
                                term,
                                "source_scoped_mention",
                            )
                        )
        for m in DATE.finditer(text):
            literal = m.group()
            normalized = "".join(literal.split())
            ident = "time-literal:" + normalized
            db.execute(
                "INSERT OR IGNORE INTO node VALUES (?,?,?,?)",
                (ident, "TimeExpression", normalized, "literal_only"),
            )
            hits.add((eid, ident, m.start(), m.end(), literal, "time_mention"))
        db.executemany(
            "INSERT OR IGNORE INTO mention VALUES (?,?,?,?,?,?)", sorted(hits)
        )


def _conflicts(db):
    """Flag inspectable competing values or polarity, retaining both witness identities."""
    candidates = defaultdict(list)
    for row in db.execute(
        """SELECT c.id,c.predicate,c.subject_id,c.object_id,c.polarity,c.time_scope,
             c.value_scope,s.kind,o.kind,o.label FROM claim c JOIN node s ON s.id=c.subject_id
             JOIN node o ON o.id=c.object_id WHERE c.state='migration_candidate' AND s.kind!='Unknown'
             AND c.polarity IN ('positive','negative') ORDER BY c.id"""
    ):
        cid, pred, sub, obj, pol, time, values, sk, ok, ol = row
        canonical = db.execute(
            "SELECT target FROM edge WHERE origin=? AND predicate='memberOfCanonical' AND state='confirmed'",
            (sub,),
        ).fetchone()
        identity = canonical[0] if canonical else sub
        reporters = tuple(
            tuple(x)
            for x in db.execute(
                """SELECT DISTINCT revision_id,coalesce(speaker_id,'')
            FROM support JOIN evidence ON evidence.id=support.evidence_id WHERE claim_id=? ORDER BY 1,2""",
                (cid,),
            )
        )
        timekey = tuple(
            sorted(
                (t.get("kind", ""), t.get("raw", ""), t.get("applies_to", ""))
                for t in json.loads(time)
            )
        )
        candidates[(identity, pred, timekey)].append((cid, obj, pol, ok, ol, reporters))
    for (identity, pred, time), rows in candidates.items():
        for i, (cid, obj, pol, kind, label, rptrs) in enumerate(rows):
            for rid, robj, rpol, rkind, rlabel, other in rows[i + 1 :]:
                rule = None
                if pol != rpol and obj == robj:
                    rule = "same_subject_predicate_object_opposite_polarity"
                elif (
                    time
                    and pred
                    in {"has_age", "has_area", "operating_duration", "term_length"}
                    and kind == rkind == "Value"
                    and pol == rpol == "positive"
                ):
                    a = re.fullmatch(
                        r"\s*(\d+(?:\.\d+)?)\s*(년|세|살|평|㎡|개월)\s*", label
                    )
                    b = re.fullmatch(
                        r"\s*(\d+(?:\.\d+)?)\s*(년|세|살|평|㎡|개월)\s*", rlabel
                    )
                    if a and b and a[2] == b[2] and float(a[1]) != float(b[1]):
                        rule = "same_explicit_time_and_unit_distinct_value"
                if rule:
                    scope = _dump(
                        {
                            "subject": identity,
                            "predicate": pred,
                            "explicit_time": time,
                            "left_sources": rptrs,
                            "right_sources": other,
                            "status": "requires_review",
                        }
                    )
                    db.execute(
                        "INSERT INTO conflict_candidate VALUES (?,?,?,?)",
                        (cid, rid, rule, scope),
                    )


def graph_neighbors(db, evidence_id, limit=8):
    """Bounded discovery from typed routes and uncommon literal place/event mentions."""
    limit = min(max(int(limit), 0), 32)
    if not limit:
        return []
    rows = list(
        db.execute(
            """SELECT target evidence_id,relation,via,score FROM route WHERE origin=?
                           ORDER BY score DESC,target,via LIMIT ?""",
            (evidence_id, limit * 4),
        )
    )
    named = db.execute(
        """SELECT DISTINCT m.node_id FROM mention m JOIN node n ON n.id=m.node_id
                      WHERE evidence_id=? AND n.kind IN ('CanonicalEntity','EventOccurrence','EventSeries','Place')
                      AND n.state IN ('catalog_label','navigation_only') ORDER BY m.node_id LIMIT 4""",
        (evidence_id,),
    )
    for (ident,) in named:
        peers = list(
            db.execute(
                """SELECT DISTINCT m.evidence_id FROM mention m JOIN evidence e ON e.id=m.evidence_id
              WHERE m.node_id=? AND e.eligibility IN ('attributed_resident','captured_document','provisional_ocr','dated_catalog')
              ORDER BY m.evidence_id LIMIT 26""",
                (ident,),
            )
        )
        if len(peers) <= 25:
            rows.extend(
                (p[0], "same_literal_mention", ident, 0.55)
                for p in peers
                if p[0] != evidence_id
            )
    result = []
    used = set()
    for eid, rel, via, score in sorted(rows, key=lambda x: (-x[3], x[0], x[1], x[2])):
        if eid in used:
            continue
        used.add(eid)
        result.append({"evidence_id": eid, "relation": rel, "via": via, "score": score})
        if len(result) == limit:
            break
    return result


def evidence_graph(db, evidence_id, limit=8):
    """Inspect the claim's original witness, endpoint roles, source qualifiers and unresolved flags."""
    limit = min(max(int(limit), 0), 32)
    meta = db.execute("SELECT * FROM evidence WHERE id=?", (evidence_id,)).fetchone()
    claims = []
    for r in db.execute(
        """SELECT c.*,s.quote,s.start_offset,s.end_offset FROM support s
        JOIN claim c ON s.claim_id=c.id WHERE s.evidence_id=? ORDER BY c.id,s.start_offset LIMIT ?""",
        (evidence_id, limit),
    ):
        result = dict(r)
        result["entities"] = [
            dict(x)
            for x in db.execute(
                """SELECT e.predicate AS relation,n.id,n.kind,n.label,n.state
                FROM edge e JOIN node n ON e.target=n.id WHERE e.origin=? AND e.predicate IN
                ('subject','object','occurredAt','describesActivity','timeQualifier','valueQualifier') ORDER BY e.predicate,n.id""",
                (r["id"],),
            )
        ]
        result["conflicts"] = [
            dict(x)
            for x in db.execute(
                "SELECT * FROM conflict_candidate WHERE left_id=? OR right_id=?",
                (r["id"], r["id"]),
            )
        ]
        claims.append(result)
    mentions = [
        dict(m)
        for m in db.execute(
            "SELECT node_id,kind,literal,start_offset,end_offset FROM mention WHERE evidence_id=? ORDER BY start_offset,end_offset,node_id LIMIT ?",
            (evidence_id, limit),
        )
    ]
    return {
        "evidence": dict(meta) if meta else None,
        "claims": claims,
        "mentions": mentions,
        "neighbors": graph_neighbors(db, evidence_id, limit),
    }


def _coverage(db):
    def counts(sql):
        return [
            dict(zip([col[0] for col in cursor.description], r))
            for cursor in (db.execute(sql),)
            for r in cursor
        ]

    tables = [
        "revision",
        "evidence",
        "inventory",
        "raw_file",
        "revision_file",
        "evidence_file",
        "scene",
        "scene_member",
        "adjacency",
        "node",
        "signature",
        "edge",
        "claim",
        "support",
        "disposition",
        "evidence_node",
        "mention",
        "route",
        "conflict_candidate",
        "accession",
        "accession_text",
    ]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "counts": {
            t: db.execute("SELECT count(*) FROM " + t).fetchone()[0] for t in tables
        },
        "scope": "local research; source acquisition, text availability, claim anchoring and semantic confirmation have separate denominators",
        "inputs": counts("SELECT * FROM input_file ORDER BY name"),
        "revisions": counts(
            "SELECT origin,kind,count(*) total FROM revision GROUP BY 1,2"
        ),
        "evidence": counts(
            "SELECT kind,role,status,eligibility,count(*) total,sum(has_text) with_text FROM evidence GROUP BY 1,2,3,4"
        ),
        "inventory": counts(
            "SELECT kind,disposition,count(*) total,count(revision_id) linked_revisions FROM inventory GROUP BY 1,2"
        ),
        "files": counts(
            "SELECT availability,count(*) total,sum(bytes) bytes FROM raw_file GROUP BY 1"
        ),
        "scanned_original_folders": counts(
            "SELECT discovered_in,availability,count(*) physical_paths FROM raw_file WHERE discovered_in IS NOT NULL GROUP BY 1,2"
        ),
        "claim_state": counts("SELECT state,count(*) total FROM claim GROUP BY 1"),
        "anchoring": counts(
            """SELECT e.kind,count(DISTINCT e.id) total_evidence,count(DISTINCT s.evidence_id) anchored_evidence,
                 count(DISTINCT s.claim_id) candidate_claims FROM evidence e LEFT JOIN (SELECT s.* FROM support s JOIN claim c
                 ON c.id=s.claim_id WHERE c.state='migration_candidate') s ON e.id=s.evidence_id
                 WHERE e.has_text GROUP BY e.kind"""
        ),
        "source_only": counts(
            "SELECT kind,status,count(*) total FROM evidence WHERE NOT has_text GROUP BY 1,2"
        ),
        "claim_completeness": counts(
            """SELECT count(*) total,sum(n.kind='Unknown') unknown_subject,sum(c.time_scope!='[]') with_time,
                    sum(c.value_scope!='[]') with_value,sum(c.experience='unknown') unknown_experience FROM claim c JOIN node n ON c.subject_id=n.id
                    WHERE c.state='migration_candidate'"""
        ),
        "mentions": counts(
            "SELECT kind,count(*) occurrences,count(DISTINCT evidence_id) covered_rows FROM mention GROUP BY 1"
        ),
        "routes": counts(
            "SELECT relation,count(*) incidences,count(DISTINCT origin) origins FROM route GROUP BY 1"
        ),
        "contexts": counts(
            "SELECT status,count(*) total,sum(length(trim(text))>0) with_text FROM ledger.context_transcript GROUP BY 1"
        ),
        "conflict_rules": [
            "same identified subject, predicate, object, compatible time scope and opposite polarity",
            "same identified subject, single-value predicate, explicit time and unit, unequal numeric value",
        ],
        "conflict_interpretation": "Candidate flags require original-source review; zero flags do not establish agreement.",
        "source_constraint": "Held statements, unreviewed variants, interviewer turns, detected literals and temporal adjacency are separate from source-supported factual claims.",
        "integrity": {
            "quick_check": db.execute("PRAGMA main.quick_check").fetchone()[0],
            "fk_violations": len(
                db.execute("PRAGMA main.foreign_key_check").fetchall()
            ),
            "inexact_claim_quotes": 0,
            "inexact_literal_mentions": 0,
        },
    }
    return summary


def build(path=DEFAULT):
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".ontology-") as stage:
        tmp = Path(stage) / "ontology.sqlite3"
        with closing(sqlite3.connect(tmp)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript(DDL)
            _inputs(db)
            _copy_ledger(db)
            _historical_graph(db)
            _mentions(db)
            _verify_mentions(db)
            _conflicts(db)
            _assets(db)
            summary = _coverage(db)
            if (
                summary["integrity"]["quick_check"] != "ok"
                or summary["integrity"]["fk_violations"]
            ):
                raise ValueError("Ontology database failed relational audit")
            for k, v in summary.items():
                db.execute("INSERT INTO build_summary VALUES (?,?)", (k, _dump(v)))
            db.commit()
        os.chmod(tmp, 0o600)
        summary["database_sha256"] = _hash(tmp)
        report = Path(stage) / "coverage.json"
        report.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        )
        os.chmod(report, 0o600)
        os.replace(tmp, target)
        os.replace(report, target.with_name("coverage.json"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--inspect", metavar="EVIDENCE_ID")
    args = parser.parse_args()
    if args.inspect:
        with closing(open_ontology(args.output)) as db:
            result = evidence_graph(db, args.inspect)
    else:
        summary = build(args.output)
        result = {k: summary[k] for k in ("counts", "integrity", "database_sha256")}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
