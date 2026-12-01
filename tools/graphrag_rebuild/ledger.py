"""Compile the frozen Asan 1-ri collection into a private, local evidence ledger."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from tools.web_ingest.bundle import validate_bundle


CORPUS = "output/asan1ri-web-20261107/combined-data-v1/corpus-v3"
WEB_BATCH = "f4726ef1ea8b1a4bfd6de7eaa50c0d5e5796e049a2bcb583bdf560303386fb84"
BASELINE = "output/chatbot-diagnostic-20261129/baseline"
BOOK_ADDITION = "output/kim-jungsu-20261105"
REFERENCE = "output/interview-intake/asan1ri-session2-20261023/data/external_reference"
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE source_revision (
    id TEXT PRIMARY KEY, source_id TEXT NOT NULL, kind TEXT NOT NULL,
    uri TEXT NOT NULL, sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
    metadata_json TEXT NOT NULL CHECK(json_valid(metadata_json))
);
CREATE TABLE evidence_span (
    id TEXT PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES source_revision(id),
    kind TEXT NOT NULL, text TEXT NOT NULL, search_text TEXT NOT NULL,
    role TEXT NOT NULL, status TEXT NOT NULL,
    locator_json TEXT NOT NULL CHECK(json_valid(locator_json))
);
CREATE INDEX evidence_revision ON evidence_span(revision_id, kind);
CREATE INDEX evidence_kind ON evidence_span(kind, status);
CREATE TABLE evidence_variant (
    evidence_id TEXT PRIMARY KEY REFERENCES evidence_span(id),
    parent_id TEXT NOT NULL REFERENCES evidence_span(id),
    layer TEXT NOT NULL, CHECK(evidence_id != parent_id)
);
CREATE TABLE evidence_review (
    evidence_id TEXT NOT NULL REFERENCES evidence_span(id),
    kind TEXT NOT NULL, provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
    PRIMARY KEY(evidence_id, kind)
);
CREATE TABLE usage_decision (
    revision_id TEXT NOT NULL REFERENCES source_revision(id),
    scope TEXT NOT NULL, status TEXT NOT NULL, basis_json TEXT NOT NULL CHECK(json_valid(basis_json)),
    PRIMARY KEY(revision_id, scope)
);
CREATE TABLE source_inventory (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, uri TEXT NOT NULL,
    disposition TEXT NOT NULL, detail_json TEXT NOT NULL CHECK(json_valid(detail_json))
);
CREATE TABLE snapshot_pin (
    path TEXT PRIMARY KEY, sha256 TEXT NOT NULL CHECK(length(sha256) = 64)
);
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _read(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Ledger:
    def __init__(self, db):
        self.db = db
        self.pins = {}

    def pin(self, path, expected=None):
        path = Path(path)
        if path not in self.pins:
            self.pins[path] = _digest(path)
            self.db.execute("INSERT INTO snapshot_pin VALUES (?, ?)", (str(path), self.pins[path]))
        digest = self.pins[path]
        if expected is not None and expected != digest:
            raise ValueError(f"snapshot pin mismatch for {path}")
        return digest

    def revision(self, revision_id, source_id, kind, uri, digest, metadata):
        self.db.execute(
            "INSERT INTO source_revision VALUES (?, ?, ?, ?, ?, ?)",
            (revision_id, source_id, kind, str(uri), digest, _json(metadata)),
        )
        self.inventory(revision_id, kind, uri, "registered", {"sha256": digest})
        return revision_id

    def inventory(self, ident, kind, uri, disposition, detail):
        self.db.execute(
            "INSERT INTO source_inventory VALUES (?, ?, ?, ?, ?)",
            (ident, kind, str(uri), disposition, _json(detail)),
        )

    def span(self, ident, revision, kind, text, search_text, role, status, locator):
        self.db.execute(
            "INSERT INTO evidence_span VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (ident, revision, kind, text or "", search_text or "", role, status, _json(locator)),
        )

    def variant(self, parent, ident, revision, kind, layer, text, role, status, locator):
        self.span(ident, revision, kind, text, text, role, status, locator)
        self.db.execute("INSERT INTO evidence_variant VALUES (?, ?, ?)", (ident, parent, layer))

    def review(self, ident, kind, provenance):
        self.db.execute("INSERT INTO evidence_review VALUES (?, ?, ?)", (ident, kind, _json(provenance)))


def _pinned_manifest(ledger, path, expected, field="files_sha256"):
    ledger.pin(path, expected)
    manifest = _read(path)
    for name, digest in manifest[field].items():
        ledger.pin(path.parent / name, digest)
    return manifest


def _audio(root, ledger):
    config_file = root / "config/active-transcription-dataset.json"
    ledger.pin(config_file)
    config = _read(config_file)
    handoff = root / config["handoff_manifest_path"]
    _pinned_manifest(ledger, handoff, config["handoff_manifest_sha256"])
    snapshot = Path(config["source_snapshot_path"]) / "manifest.json"
    _pinned_manifest(ledger, snapshot, config["source_snapshot_manifest_sha256"])
    accepted_file = root / config["accepted_transcripts_path"]
    ledger.pin(accepted_file, config["accepted_transcripts_sha256"])
    accepted = {row["segment_id"]: row for row in _rows(accepted_file)}
    frozen = {row["segment_id"]: row for row in _rows(snapshot.parent / "reviewed-transcripts.jsonl")}
    if accepted != frozen:
        raise ValueError("accepted and frozen transcript versions differ")

    sources = {}
    for row in _rows(handoff.parent / "source-catalog.jsonl"):
        source_id = row["source_id"]
        for asset in row["files"].values():
            ledger.pin(asset["path"], asset["sha256"])
        original = row["files"]["original_path"]
        revision = ledger.revision(
            f"{source_id}@{original['sha256']}", source_id, "audio", original["path"], original["sha256"],
            {**row, "handoff_path": str(handoff), "frozen_snapshot_path": str(snapshot)},
        )
        sources[source_id] = revision, row
        ledger.db.execute(
            "INSERT INTO usage_decision VALUES (?, ?, ?, ?)",
            (revision, "internal_research", "owner_attested", _json({
                "date_kst": "2026-11-29",
                "basis": "구축 요청에서 모든 인터뷰 참여자의 동의를 자료 책임자가 확인",
                "individually_signed_forms_verified": False,
                "publication_granted_by_this_decision": False,
            })),
        )

    intervals = {}
    for row in _rows(handoff.parent / "segment-index.jsonl"):
        ident = row["segment_id"]
        source_id = row["source_id"]
        revision, catalog = sources[source_id]
        if not 0 <= row["start_sample"] < row["end_sample"] <= catalog["num_samples"]:
            raise ValueError(f"invalid audio selector: {ident}")
        if row["sample_rate"] != catalog["sample_rate"]:
            raise ValueError(f"invalid audio sample rate: {ident}")
        review = accepted.get(ident)
        locator = {key: value for key, value in row.items() if key not in {"reviewed_text", "search_normalized"}}
        locator.update(catalog["files"]["wav_path"] | {"offset_unit": "pcm_sample_frame"})
        if review:
            for field in ("source_id", "start_sample", "end_sample", "sample_rate", "speaker_id", "person_id"):
                if row[field] != review[field]:
                    raise ValueError(f"review does not match audio selector: {ident}, {field}")
            if (row["reviewed_text"], row["search_normalized"]) != (
                review["verbatim_reviewed"], review["search_normalized"]
            ):
                raise ValueError(f"review text does not match segment index: {ident}")
        ledger.span(ident, revision, "audio", row["reviewed_text"], row["search_normalized"],
                    row["speaker_role"], "reviewed" if review else row["stage"], locator)
        intervals[ident] = revision, row, locator
        if review:
            ledger.review(ident, "transcript_audio_review", review)

    if set(accepted) != {key for key, (_, row, _) in intervals.items() if row["stage"] == "reviewed_ready"}:
        raise ValueError("reviewed segment denominator mismatch")
    for name, kind in (
        ("incomplete-31.jsonl", "frozen_review_draft"),
        ("empty-reviewed-1.jsonl", "frozen_empty_review"),
        ("previous-asr-exclusions.jsonl", "frozen_asr_exclusion"),
    ):
        path = handoff.parent / name
        digest = ledger.pin(path)
        for entry in _rows(path):
            ledger.review(entry["segment_id"], kind, {"path": str(path), "sha256": digest, "record": entry})
    _audio_variants(ledger, accepted, intervals)
    return sources, intervals


def _audio_variants(ledger, accepted, intervals):
    runs = sorted({(Path(row["collection_root"]), row["run_id"]) for row in accepted.values()})
    for root, run_id in runs:
        complete_path = root / "data/transcripts/runs" / run_id / "run_complete.json"
        ledger.pin(complete_path)
        complete = _read(complete_path)
        ledger.pin(complete_path.with_name("selection_receipt.json"), complete["receipt_sha256"])
        pins = complete["artifact_sha256"]
        for output in complete["outputs"]:
            ident = output["segment_id"]
            revision, row, locator = intervals[ident]
            if row["source_id"] != output["source_id"]:
                raise ValueError(f"ASR output source mismatch: {ident}")
            for name, layer in (
                ("transcript_draft.json", "asr_draft"),
                ("correction_suggestion.json", "asr_correction"),
                ("search_draft.json", "asr_search"),
            ):
                path = Path(output["path"]) / name
                digest = ledger.pin(root / path, pins[str(path)])
                artifact = _read(root / path)
                ledger.variant(
                    ident, f"{ident}:{run_id}:{layer}", revision, "audio_asr", layer, artifact["text"],
                    row["speaker_role"], "unreviewed", {**locator, "artifact_path": str(root / path),
                    "artifact_sha256": digest, "run_id": run_id, "quality_status": artifact["quality_status"]},
                )
            for index in range(output["chunk_count"]):
                path = Path(output["path"]) / f"asr_raw/chunk-{index:04d}.json"
                digest = ledger.pin(root / path, pins[str(path)])
                artifact = _read(root / path)
                bounds = {field: artifact[field] for field in (
                    "start_sample", "end_sample", "ownership_start_sample", "ownership_end_sample"
                )}
                ledger.variant(
                    ident, f"{ident}:{run_id}:raw-{index:04d}", revision, "audio_asr", "asr_raw",
                    artifact["response"]["text"], row["speaker_role"], "unreviewed",
                    {**locator, **bounds, "artifact_path": str(root / path), "artifact_sha256": digest,
                     "run_id": run_id},
                )


def _external_transcript(root, ledger, sources):
    folder = root / REFERENCE
    receipt_path = folder / "SRC003.receipt.json"
    ledger.pin(receipt_path)
    receipt = _read(receipt_path)
    original = folder / "SRC003.txt"
    digest = ledger.pin(original, receipt["reference_sha256"])
    turns = folder / "SRC003.turns.jsonl"
    ledger.pin(turns, receipt["reference_turns_sha256"])
    alignment = folder / "SRC003.aligned.jsonl"
    ledger.pin(alignment)
    by_id = {row["external_turn_id"]: row for row in _rows(alignment)}
    revision = ledger.revision(
        f"external:SRC003@{digest}", "external:SRC003", "external_transcript", original, digest,
        {**receipt, "related_audio_revision": sources["SRC003"][0]},
    )
    for row in _rows(turns):
        ident = row["external_turn_id"]
        loc = {key: value for key, value in row.items() if key != "text_as_provided"}
        candidate_alignment = by_id.get(ident)
        if candidate_alignment:
            loc["alignment_candidates"] = candidate_alignment["diarized_segment_ids"]
        ledger.span(ident, revision, "external_transcript", row["text_as_provided"], row["text_as_provided"],
                    "unconfirmed_speaker", "unreviewed", loc)


def _books(root, ledger, nodes, citations):
    archive = Path.home() / "Desktop/rcp"
    original_index = archive / "_ocr/runs/20261031-source155-v3/manifest.json"
    ledger.pin(original_index)
    originals = {row["sha256"]: (archive / row["relative_path"], row)
                 for row in _read(original_index)["sources"]}
    addition = root / BOOK_ADDITION
    mapping = addition / "ocr-origin-mapping.json"
    ledger.pin(mapping)
    originals.update({row["sha256"]: (Path(row["original_path"]), row) for row in _read(mapping)["files"]})
    page_files = (
        original_index.with_name("pages.jsonl"),
        addition / "ocr-input/_ocr/runs/20261105-173054/pages.jsonl",
    )
    ocr = {}
    for path in page_files:
        digest = ledger.pin(path)
        for row in _rows(path):
            ocr[row["source"]["source_id"]] = row, path, digest

    revisions, pages = {}, {}
    for node in nodes:
        if node.get("kind") != "book":
            continue
        source_id = node["source_id"]
        sha256 = node["media"]["original"].removeprefix("media-")
        path, original = originals[sha256]
        ledger.pin(path, sha256)
        raw_page, ocr_path, ocr_digest = ocr[source_id]
        source = raw_page["source"]
        revision = ledger.revision(
            f"{source_id}@{sha256}", source_id, "book_page", path, sha256,
            {**source, "locator": node["locator"], "original": original, "ocr_path": str(ocr_path),
             "ocr_sha256": ocr_digest},
        )
        revisions[source_id], pages[source_id] = revision, node["id"]
        choice = citations.get(node["id"], {})
        ocr_review = node.get("ocr_review") or {}
        passage = choice.get("text") or ocr_review.get("text") or raw_page.get("text_primary", "")
        loc = {"source_id": source_id, **node["locator"], "image_path": str(path), "image_sha256": sha256,
               "coordinate_space": source["coordinate_space"], "ocr_path": str(ocr_path),
               "ocr_sha256": ocr_digest, "validation": choice.get("validation", node["validation"])}
        status = "reviewed" if ocr_review.get("page_human_approved") else "unreviewed"
        ledger.span(node["id"], revision, "book", passage, passage, "document", status, loc)
        ledger.review(node["id"], "ocr_provenance", {"record": node, "citation": choice})
        for layer in ("text_primary", "text_secondary", "text_primary_raw", "text_secondary_raw_main"):
            if raw_page.get(layer):
                ident = f"{node['id']}:{layer}"
                ledger.variant(node["id"], ident, revision, "book_ocr", layer, raw_page[layer],
                               "document", "unreviewed", loc)
    for node in nodes:
        kind = node.get("kind")
        if kind not in {"figure", "ocr_candidate"}:
            continue
        source_id = node["source_id"]
        raw = node["raw"]
        choice = citations.get(node["id"], {})
        text = choice.get("text") or raw.get("text") or raw.get("initial", {}).get("label", "")
        locator = {"source_id": source_id, **node.get("locator", {}), "page_evidence_id": pages[source_id],
                   "media": node.get("media", {}), "validation": choice.get("validation", node["validation"])}
        ledger.variant(pages[source_id], node["id"], revisions[source_id], kind, kind, text,
                       "document", "unreviewed", locator)
        ledger.review(node["id"], "ocr_provenance", {"record": node, "citation": choice})


def _web(root, ledger, canonical):
    folder = root / CORPUS / "web-batches" / WEB_BATCH
    batch = validate_bundle(folder)
    ledger.pin(folder / "manifest.json", WEB_BATCH)
    for name, digest in batch.manifest["files"].items():
        ledger.pin(folder / name, digest)
    sources = {}
    for source in batch.sources:
        revision_id = source["source_revision_id"]
        raw, text = source["raw_snapshot"], source["text_snapshot"]
        sources[revision_id] = source
        ledger.revision(
            revision_id, source["source_id"], "web", source["canonical_url"], raw["sha256"],
            {**source, "raw_snapshot_path": str(folder / raw["path"]),
             "text_snapshot_path": str(folder / text["path"])},
        )
    for row in batch.evidence:
        ident, revision = row["evidence_id"], row["source_revision_id"]
        text = row["quote"]
        snapshot = sources[revision]["text_snapshot"]
        derived = canonical[ident]
        loc = {**derived["locator"], "source_id": sources[revision]["source_id"], "evidence_id": ident,
               "text_snapshot_path": str(folder / snapshot["path"]), "text_snapshot_sha256": snapshot["sha256"]}
        ledger.span(ident, revision, "web", text, text, "document", "unreviewed", loc)
        ledger.review(ident, "web_provenance", {
            "capture_validation": row["validation"], "canonical_validation": derived["validation"],
            "quote_sha256": row["quote_sha256"], "context": row["context"],
        })
    for name in ("crawl-events", "unresolved"):
        for index, row in enumerate(batch.records[name + ".jsonl"]):
            ledger.inventory(f"{name}:{index + 1}", name, row.get("requested_url") or row.get("url") or "",
                             "unresolved" if name == "unresolved" else "captured_event", row)


def _docx_paragraphs(path):
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(path) as archive:
        doc = ET.fromstring(archive.read("word/document.xml"))
    return ["".join(node.text or "" for node in paragraph.iter(f"{ns}t"))
            for paragraph in doc.iter(f"{ns}p")]


def _supplement(root, ledger, intervals):
    baseline = root / BASELINE
    manifest = baseline / "manifest.json"
    ledger.pin(manifest)
    files = _read(manifest)["files"]
    for name in ("resident-archive.json", "public-sources.json"):
        ledger.pin(baseline / name, files[name])
    archive = _read(baseline / "resident-archive.json")
    public_ids = {
        "RCP-A-" + hashlib.sha256(f"rcp-resident-release-v1:A:{ident}".encode()).hexdigest()[:24]: ident
        for ident in intervals
    }
    for row in archive["records"]:
        parent = public_ids[row["id"]]
        revision, original, locator = intervals[parent]
        ledger.variant(parent, row["id"], revision, "audio_public_excerpt", "public_release_127fad7d",
                       row["text"], original["speaker_role"], "legacy_projection",
                       {**locator, "public_archive_pin": files["resident-archive.json"], "published": row})

    catalog_path = baseline / "public-sources.json"
    for row in _read(catalog_path)["records"]:
        source_id = row["id"]
        revision = ledger.revision(
            f"{source_id}@{files['public-sources.json']}", source_id, "public_catalog", row["url"],
            files["public-sources.json"], {"catalog_path": str(catalog_path), **row},
        )
        ledger.span(source_id, revision, "public_catalog", row["text"], row["text"], "document",
                    "legacy_projection", {"source_id": source_id, "catalog_path": str(catalog_path),
                                          "catalog_sha256": files["public-sources.json"]})

    home = Path.home()
    photos = defaultdict(list)
    for folder in (home / "Downloads/인터뷰 이미지&영상 원본 데이터", home / "Desktop/아산1리"):
        if not folder.is_dir():
            ledger.inventory(f"missing:{folder.name}", "photo_collection", folder, "missing", {})
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".jpg", ".cr2"}:
                photos[ledger.pin(path)].append(str(path))
    captions = defaultdict(list)
    for row in archive["photos"]:
        path = baseline / "resident-images" / row["filename"]
        digest = ledger.pin(path, row["sha256"])
        photos[digest].append(str(path))
        captions[digest].append(row)
    for digest, paths in sorted(photos.items()):
        ident = f"photo:{digest}"
        revision = ledger.revision(ident, ident, "photo", paths[0], digest,
                                   {"paths": paths, "legacy_caption_records": captions[digest]})
        text = "\n".join(row["description"] for row in captions[digest])
        ledger.span(ident, revision, "photo", text, text, "media", "unreviewed",
                    {"source_id": ident, "paths": paths, "sha256": digest, "descriptions": captions[digest]})

    documents = home / "Downloads/drive-download-20260920T022808Z-1-001"
    for path in sorted(documents.glob("*.docx")):
        kind = "consent_template" if "동의서" in path.name else "questionnaire"
        digest = ledger.pin(path)
        ident = f"{kind}:{digest}"
        revision = ledger.revision(ident, ident, kind, path, digest, {"blank_form": True, "title": path.name})
        for index, paragraph in enumerate(_docx_paragraphs(path), 1):
            if paragraph.strip():
                ledger.span(f"{ident}:{index}", revision, kind, paragraph, paragraph, "survey_instrument",
                            "template", {"source_id": ident, "paragraph": index, "document_path": str(path)})

    for ident, kind, uri, detail in (
        ("original_interview_video", "video", "MVI_9015.MP4", "편집 자료에 기재된 원 영상 미확인"),
        ("signed_forms", "consent_record", "", "개별 서명 자료 대조 전"),
        ("completed_questionnaires", "questionnaire", "", "작성본 위치 미확인"),
        ("mac_mini_review_ledger", "review_ledger", "", "2회차 정본 이력 원격 원장 미확인"),
    ):
        ledger.inventory(ident, kind, uri, "missing", {"note": detail})


def build_ledger(root: Path, target: Path) -> dict:
    """Validate inputs and publish a fresh private SQLite ledger without overwriting a file."""
    root, target = Path(root).resolve(), Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=".evidence-ledger-", suffix=".sqlite3")
    os.close(descriptor)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript(SCHEMA)
            with db:
                ledger = _Ledger(db)
                sources, intervals = _audio(root, ledger)
                _external_transcript(root, ledger, sources)
                corpus = root / CORPUS
                integration = corpus.parent / "integration-manifest.json"
                ledger.pin(integration)
                integration_outputs = _read(integration)["outputs"]
                manifest = corpus / "manifest.json"
                ledger.pin(manifest, integration_outputs["corpus-v3/manifest.json"])
                outputs = _read(manifest)["outputs"]
                for filename in ("nodes.jsonl", "citations.jsonl"):
                    ledger.pin(corpus / filename, outputs[filename])
                    ledger.pin(corpus / filename, integration_outputs[f"corpus-v3/{filename}"])
                nodes = _rows(corpus / "nodes.jsonl")
                citations = {row["id"]: row for row in _rows(corpus / "citations.jsonl")}
                _books(root, ledger, nodes, citations)
                _web(root, ledger, citations)
                _supplement(root, ledger, intervals)
            if db.execute("PRAGMA foreign_key_check").fetchall() or db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("invalid evidence ledger database")
            summary = {
                "source_revisions": dict(db.execute("SELECT kind, count(*) FROM source_revision GROUP BY kind")),
                "evidence_spans": dict(db.execute("SELECT kind, count(*) FROM evidence_span GROUP BY kind")),
                "inventory": dict(db.execute("SELECT disposition, count(*) FROM source_inventory GROUP BY disposition")),
                "snapshot_pins": len(ledger.pins),
            }
        os.link(temporary, target)
        return summary
    finally:
        temporary.unlink()
