"""Attach recording-local context to reviewed turns in the independent ledger."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from .context_asr import file_sha, pinned_handoff, read_jsonl

EXTERNAL = Path("output/interview-intake/asan1ri-session2-20261023/data/external_reference")
CONTEXT_SECONDS = 12
QUESTION_SECONDS = 8
COMPONENT_GAP_SECONDS = 0.65
MAX_COMPOSED_SECONDS = 20
POSITION = ("source_id", "start_sample", "end_sample", "sample_rate")
IDENTITY = (*POSITION, "speaker_id", "speaker_role")
ASR_STATUSES = {
    "asr_candidate", "asr_candidate_uncertain", "asr_candidate_partial",
    "asr_partial_failure", "asr_execution_failed", "asr_pending", "asr_no_aligned_words",
}
_QUESTION_MARK = re.compile(r"[?？][\s'\")»”’\]]*$")
_QUESTION_ENDING = re.compile(
    r"(?:나요|습니까|니까|을까요|ㄹ까요|까요|죠|인가요|었어요|았어요|셨어요|해요)[.\s]*$"
)
_INTERROGATIVE = re.compile(
    r"(?:^|\s)(?:누가|누굴|누구\S*|언제\S*|어디\S*|어떻게|어떤|어땠\S*|"
    r"어떠\S*|왜|무엇\S*|무슨|뭐\S*|몇|얼마\S*|어느)(?=\s|[.?!,]|$)"
)
_REQUEST = re.compile(r"(?:말씀(?:해|을 해)\s*주(?:시[겠죠]|세요)|얘기해\s*주(?:시[겠죠]|세요))[.\s]*$")

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS context_anchor (
        anchor_id TEXT PRIMARY KEY REFERENCES evidence_span(id),
        source_id TEXT NOT NULL,
        speaker_id TEXT NOT NULL,
        sample_rate INTEGER NOT NULL,
        start_sample INTEGER NOT NULL,
        end_sample INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS context_link (
        anchor_id TEXT NOT NULL REFERENCES context_anchor(anchor_id),
        neighbor_id TEXT NOT NULL REFERENCES evidence_span(id),
        relation TEXT NOT NULL,
        gap_samples INTEGER NOT NULL,
        gap_seconds REAL NOT NULL,
        neighbor_role TEXT NOT NULL,
        neighbor_speaker_id TEXT NOT NULL,
        status TEXT NOT NULL,
        PRIMARY KEY(anchor_id, neighbor_id, relation)
    )""",
    """CREATE INDEX IF NOT EXISTS context_link_neighbor ON context_link(neighbor_id, relation)""",
    """CREATE TABLE IF NOT EXISTS context_transcript (
        segment_id TEXT PRIMARY KEY REFERENCES evidence_span(id),
        text TEXT NOT NULL,
        status TEXT NOT NULL,
        source TEXT NOT NULL,
        unit TEXT NOT NULL,
        provenance_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS question_candidate (
        segment_id TEXT PRIMARY KEY REFERENCES context_transcript(segment_id),
        text TEXT NOT NULL,
        marker TEXT NOT NULL,
        status TEXT NOT NULL,
        asr_status TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS context_external_turn (
        external_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        text TEXT NOT NULL,
        status TEXT NOT NULL,
        locator_json TEXT NOT NULL,
        provenance_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS context_external_link (
        external_id TEXT NOT NULL REFERENCES context_external_turn(external_id),
        segment_id TEXT NOT NULL REFERENCES evidence_span(id),
        overlap_samples INTEGER NOT NULL,
        status TEXT NOT NULL,
        PRIMARY KEY(external_id, segment_id)
    )""",
    """CREATE TABLE IF NOT EXISTS context_interviewer_turn (
        turn_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        speaker_id TEXT NOT NULL,
        start_sample INTEGER NOT NULL,
        end_sample INTEGER NOT NULL,
        sample_rate INTEGER NOT NULL,
        text TEXT NOT NULL,
        status TEXT NOT NULL,
        marker TEXT,
        component_ids_json TEXT NOT NULL,
        provenance_json TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS context_interviewer_component (
        turn_id TEXT NOT NULL REFERENCES context_interviewer_turn(turn_id),
        segment_id TEXT NOT NULL REFERENCES evidence_span(id),
        position INTEGER NOT NULL,
        status TEXT NOT NULL,
        has_text INTEGER NOT NULL,
        PRIMARY KEY(turn_id, position),
        UNIQUE(turn_id, segment_id)
    )""",
    """CREATE TABLE IF NOT EXISTS context_composed_question_link (
        anchor_id TEXT NOT NULL REFERENCES context_anchor(anchor_id),
        turn_id TEXT NOT NULL REFERENCES context_interviewer_turn(turn_id),
        gap_samples INTEGER NOT NULL,
        gap_seconds REAL NOT NULL,
        status TEXT NOT NULL,
        PRIMARY KEY(anchor_id, turn_id)
    )""",
)


def _compact(row) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _source_index(root: Path) -> tuple[list[dict], dict]:
    handoff, manifest = pinned_handoff(root)
    path = handoff / "segment-index.jsonl"
    if file_sha(path) != manifest[path.name]:
        raise ValueError("context timeline hash mismatch")
    rows = read_jsonl(path)
    by_id = {row["segment_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("context timeline has duplicate spans")
    return rows, by_id


def _asr_rows(path: Path | None, timeline: dict) -> dict:
    candidates = {}
    if path is None:
        return candidates
    for row in read_jsonl(path):
        ident = row["segment_id"]
        span = timeline.get(ident)
        if span is None or ident in candidates:
            raise ValueError("unknown or duplicate context ASR span")
        if any(row.get(key) != span[key] for key in IDENTITY):
            raise ValueError("context ASR source coordinates or speaker provenance mismatch")
        if (span["speaker_role"] not in {"interviewer", "other"}
                or row.get("transcript_audio_reviewed") is not False):
            raise ValueError("context ASR cannot modify or assert reviewed transcript")
        if (row.get("status") not in ASR_STATUSES or not isinstance(row.get("text"), str)
                or not isinstance(row.get("source"), str) or not isinstance(row.get("units"), list)):
            raise ValueError("invalid context ASR candidate")
        candidates[ident] = row
    return candidates


def _marker(text: str) -> str | None:
    if _QUESTION_MARK.search(text):
        return "question_mark"
    if _INTERROGATIVE.search(text) and _QUESTION_ENDING.search(text):
        return "question_word_and_ending"
    if _REQUEST.search(text):
        return "elicitation_request"
    return None


def compose_interviewer_turns(timeline: list[dict], asr: dict) -> list[dict]:
    """Join only directly adjacent ASR fragments of one recording-local interviewer."""
    rows = sorted(timeline, key=lambda row: (row["source_id"], row["start_sample"],
                                            row["end_sample"], row["segment_id"]))
    groups = []
    group = []
    for row in rows:
        if row["speaker_role"] != "interviewer":
            group = []
            continue
        rate = row["sample_rate"]
        if (group and group[-1]["source_id"] == row["source_id"]
                and group[-1]["speaker_id"] == row["speaker_id"]
                and group[-1]["sample_rate"] == rate
                and 0 <= row["start_sample"] - group[-1]["end_sample"] <= COMPONENT_GAP_SECONDS * rate
                and row["end_sample"] - group[0]["start_sample"] <= MAX_COMPOSED_SECONDS * rate):
            group.append(row)
        else:
            group = [row]
            groups.append(group)
    result = []
    for group in groups:
        if len(group) < 2:
            continue
        components = []
        for row in group:
            candidate = asr.get(row["segment_id"], {})
            components.append({
                "segment_id": row["segment_id"], "start_sample": row["start_sample"],
                "end_sample": row["end_sample"], "text": candidate.get("text", "").strip(),
                "status": candidate.get("status", "asr_unavailable"),
            })
        if sum(bool(component["text"]) for component in components) < 2:
            continue
        text = " ".join((part["text"] or "[…]") for part in components)
        missing = any(not part["text"] for part in components)
        uncertain = any(part["status"] == "asr_candidate_uncertain" for part in components)
        partial = missing or any(part["status"] in {"asr_candidate_partial", "asr_partial_failure"}
                                 for part in components)
        status = ("composed_with_partial_components" if partial
                  else "composed_with_uncertain_components" if uncertain else "composed_asr_candidate")
        first, final = group[0], group[-1]
        ident = "context-turn:" + sha256(
            _compact([first["source_id"], first["segment_id"], final["segment_id"]]).encode()
        ).hexdigest()[:24]
        result.append({
            "turn_id": ident, "source_id": first["source_id"], "speaker_id": first["speaker_id"],
            "start_sample": first["start_sample"], "end_sample": final["end_sample"],
            "sample_rate": first["sample_rate"], "text": text, "marker": _marker(text),
            "status": status, "components": components, "has_missing_components": missing,
            "has_uncertain_components": uncertain, "has_partial_components": partial,
        })
    return result


def _gap(anchor: dict, neighbor: dict) -> int:
    return max(0, anchor["start_sample"] - neighbor["end_sample"],
               neighbor["start_sample"] - anchor["end_sample"])


def _link(anchor: dict, neighbor: dict, relation: str, status: str) -> tuple:
    gap = _gap(anchor, neighbor)
    return (
        anchor["segment_id"], neighbor["segment_id"], relation, gap, gap / anchor["sample_rate"],
        neighbor["speaker_role"], neighbor["speaker_id"], status,
    )


def _links(timeline: list[dict], questions: dict, composed: list[dict]) -> tuple[list[tuple], set, list[tuple]]:
    by_source = defaultdict(list)
    for row in timeline:
        by_source[row["source_id"]].append(row)

    links = []
    anchors = set()
    composed_links = []
    by_component = {
        component["segment_id"]: turn
        for turn in composed if turn["marker"]
        for component in turn["components"]
    }
    for rows in by_source.values():
        rows.sort(key=lambda row: (row["start_sample"], row["end_sample"], row["segment_id"]))
        interviewer = [i for i, row in enumerate(rows) if row["speaker_role"] == "interviewer"]
        for i, row in enumerate(rows):
            if row["stage"] != "reviewed_ready":
                continue
            anchors.add(row["segment_id"])
            rate = row["sample_rate"]
            previous = rows[max(0, i - 2):i]
            following = rows[i + 1:i + 3]
            for relation, neighbors in (("previous_turn", previous), ("next_turn", following)):
                for neighbor in neighbors:
                    status = "recorded_adjacency" if _gap(row, neighbor) <= CONTEXT_SECONDS * rate else "distant_adjacency"
                    links.append(_link(row, neighbor, relation, status))

            boundary = bisect_left(interviewer, i)
            for relation, candidates in (("preceding_interviewer", interviewer[max(0, boundary - 1):boundary]),
                                         ("following_interviewer", interviewer[boundary:boundary + 1])):
                for index in candidates:
                    neighbor = rows[index]
                    gap = _gap(row, neighbor)
                    if gap > CONTEXT_SECONDS * rate:
                        continue
                    links.append(_link(row, neighbor, relation, "recorded_role_and_proximity"))
                    if (relation == "preceding_interviewer"
                            and neighbor["end_sample"] <= row["start_sample"] and gap <= QUESTION_SECONDS * rate
                            and not any(other["speaker_role"] == "resident" and other["speaker_id"] != row["speaker_id"]
                                        and other["stage"] == "reviewed_ready" for other in rows[index + 1:i])):
                        if neighbor["segment_id"] in questions:
                            links.append(_link(row, neighbor, "question_answer_candidate", "unverified_question_proximity"))
                        turn = by_component.get(neighbor["segment_id"])
                        if turn and turn["end_sample"] <= row["start_sample"]:
                            composed_links.append((row["segment_id"], turn["turn_id"], gap, gap / rate,
                                                   "unverified_composed_question_proximity"))
    return links, anchors, composed_links


def _comparator(root: Path, timeline: dict) -> tuple[list[tuple], list[tuple]]:
    base = root / EXTERNAL
    receipt_path = base / "SRC003.receipt.json"
    if not receipt_path.is_file():
        return [], []
    receipt = json.loads(receipt_path.read_bytes())
    for name, pin in (("SRC003.txt", "reference_sha256"), ("SRC003.turns.jsonl", "reference_turns_sha256")):
        if file_sha(base / name) != receipt[pin]:
            raise ValueError("external comparator hash mismatch")
    if receipt.get("external_text_is_verified_transcript") is not False:
        raise ValueError("external comparator review state changed")
    raw = {row["external_turn_id"]: row for row in read_jsonl(base / "SRC003.turns.jsonl")}
    aligned = read_jsonl(base / "SRC003.aligned.jsonl")
    if len(raw) != receipt["external_turn_count"] or len(aligned) != len(raw):
        raise ValueError("external comparator turn coverage mismatch")
    aligned_sha = file_sha(base / "SRC003.aligned.jsonl")
    excerpt_rows = []
    links = []
    seen = set()
    for entry in aligned:
        ident = entry["external_turn_id"]
        turn = raw[ident]
        if (ident in seen or any(entry.get(key) != value for key, value in turn.items())
                or entry["speaker_confirmed"] is not False or entry["transcript_audio_reviewed"] is not False
                or entry["source_audio_sha256"] != receipt["original_sha256"]):
            raise ValueError("external comparator invalid alignment")
        seen.add(ident)
        start, end = turn["start_hint_sample"], turn["end_hint_sample"]
        excerpt_rows.append((
            ident, turn["source_id"], turn["text_as_provided"], "external_transcript_unverified",
            _compact({key: turn[key] for key in ("start_hint_sample", "end_hint_sample", "sample_rate",
                                                 "timestamp_original", "decoded_character_span", "end_basis")}),
            _compact({"alignment_sha256": aligned_sha, "source": str(EXTERNAL / "SRC003.txt"),
                      "reference_sha256": receipt["reference_sha256"], "speaker_confirmed": False,
                      "external_speaker_id": turn["external_speaker_id"], "role": turn["role"]}),
        ))
        for segment_id in entry["diarized_segment_ids"]:
            segment = timeline[segment_id]
            overlap = min(end, segment["end_sample"]) - max(start, segment["start_sample"])
            if segment["source_id"] != turn["source_id"] or overlap <= 0:
                raise ValueError("external comparator link outside its time range")
            links.append((ident, segment_id, overlap, "unverified_time_overlap"))
    return excerpt_rows, links


def _validate_ledger(db: sqlite3.Connection, timeline: dict) -> None:
    actual = {ident: (role, json.loads(locator)) for ident, role, locator in
              db.execute("SELECT id, role, locator_json FROM evidence_span WHERE kind='audio'")}
    if set(actual) != set(timeline):
        raise ValueError("ledger audio timeline is incomplete or contains unbound spans")
    for ident, (role, locator) in actual.items():
        span = timeline[ident]
        if role != span["speaker_role"] or any(locator.get(key) != span[key] for key in POSITION):
            raise ValueError("ledger audio coordinates do not match the pinned timeline")


def build_context(root: Path, target: Path, asr_path: Path | None = None) -> dict:
    """Refresh derived context tables without mutating evidence spans or originals."""
    timeline, by_id = _source_index(root)
    asr = _asr_rows(asr_path, by_id)
    questions = {}
    for row in asr.values():
        if row["speaker_role"] == "interviewer":
            marker = _marker(row["text"])
            if marker:
                questions[row["segment_id"]] = (
                    row["segment_id"], row["text"], marker, "question_surface_unverified", row["status"],
                )
    composed = compose_interviewer_turns(timeline, asr)
    links, anchors, composed_links = _links(timeline, questions, composed)
    external, external_links = _comparator(root, by_id)

    with sqlite3.connect(target.resolve().as_uri() + "?mode=rw", uri=True) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        _validate_ledger(db, by_id)
        for statement in SCHEMA:
            db.execute(statement)
        for table in ("context_composed_question_link", "context_interviewer_component", "context_interviewer_turn",
                      "context_external_link", "context_external_turn", "question_candidate",
                      "context_transcript", "context_link", "context_anchor"):
            db.execute(f"DELETE FROM {table}")
        db.executemany("INSERT INTO context_anchor VALUES (?, ?, ?, ?, ?, ?)", [
            (ident, by_id[ident]["source_id"], by_id[ident]["speaker_id"], by_id[ident]["sample_rate"],
             by_id[ident]["start_sample"], by_id[ident]["end_sample"]) for ident in sorted(anchors)
        ])
        db.executemany("INSERT INTO context_link VALUES (?, ?, ?, ?, ?, ?, ?, ?)", links)
        db.executemany("INSERT INTO context_transcript VALUES (?, ?, ?, ?, ?, ?)", [
            (row["segment_id"], row["text"], row["status"], row["source"], _compact(row["units"]), _compact(row))
            for row in asr.values()
        ])
        db.executemany("INSERT INTO question_candidate VALUES (?, ?, ?, ?, ?)", questions.values())
        db.executemany("INSERT INTO context_external_turn VALUES (?, ?, ?, ?, ?, ?)", external)
        db.executemany("INSERT INTO context_external_link VALUES (?, ?, ?, ?)", external_links)
        db.executemany("INSERT INTO context_interviewer_turn VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            (*(turn[key] for key in ("turn_id", "source_id", "speaker_id", "start_sample", "end_sample", "sample_rate",
                                     "text", "status", "marker")),
             _compact([component["segment_id"] for component in turn["components"]]),
             _compact({
                 "has_missing_components": turn["has_missing_components"],
                 "has_uncertain_components": turn["has_uncertain_components"],
                 "has_partial_components": turn["has_partial_components"],
                 "role_attribution": "pinned_diarization_candidate",
                 "transcript_audio_reviewed": False,
             })) for turn in composed
        ])
        db.executemany("INSERT INTO context_interviewer_component VALUES (?, ?, ?, ?, ?)", [
            (turn["turn_id"], part["segment_id"], position, part["status"], int(bool(part["text"])))
            for turn in composed for position, part in enumerate(turn["components"])
        ])
        db.executemany("INSERT INTO context_composed_question_link VALUES (?, ?, ?, ?, ?)", composed_links)

    linked = {link[0] for link in links if link[2] == "question_answer_candidate"}
    return {
        "reviewed_anchors": len(anchors), "timeline_spans": len(timeline), "links": dict(Counter(row[2] for row in links)),
        "asr_spans": len(asr), "asr_with_text": sum(bool(row["text"]) for row in asr.values()),
        "asr_status": dict(Counter(row["status"] for row in asr.values())),
        "question_candidates": len(questions), "question_linked_anchors": len(linked),
        "composed_interviewer_turns": len(composed),
        "composed_status": dict(Counter(turn["status"] for turn in composed)),
        "composed_question_candidates": sum(turn["marker"] is not None for turn in composed),
        "composed_question_links": len(composed_links),
        "external_reference_turns": len(external), "external_reference_links": len(external_links),
    }
