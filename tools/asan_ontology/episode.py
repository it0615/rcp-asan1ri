"""Add bounded, source-ordered oral episode groups to ranked retrieval witnesses."""
from collections import defaultdict, deque
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import sqlite3

from .archive_path import archive_path

MAX_BASE = 8
MAX_ADDED = 8
MAX_PER_SOURCE = 4
CONTINUITY = {"adjacent_after_pause", "adjacent_across_length_limit"}
QUESTION_TYPES = {"asr_candidate", "composed_asr_candidate"}


@lru_cache(maxsize=4)
def _verified(path, signature, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Episode collection differs from its frozen source")
    return True


def _open_scenes(retriever):
    path, digest = retriever.db.execute(
        "SELECT path,sha256 FROM input_file WHERE name='scenes'"
    ).fetchone()
    path = archive_path(path)
    stat = path.stat()
    _verified(
        path,
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
        digest,
    )
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _resident(row):
    return (
        row.get("source_kind") == "audio"
        and row.get("role") == "resident"
        and row.get("status") == "reviewed"
        and row.get("citation_status") == "reviewed_resident"
    )


def _members(db, scene_id):
    return db.execute(
        "SELECT * FROM member WHERE scene_id=? ORDER BY position", (scene_id,)
    ).fetchall()


def _matches_member(row, scene, m):
    """A speaker- and revision-correct ID still needs its exact text and audio selectors."""
    loc = row.get("locator") or {}
    start, end = row.get("start"), row.get("end")
    return (
        _resident(row)
        and row["evidence_id"] == m["evidence_id"]
        and m["status"] == "reviewed"
        and row.get("revision_id") == m["revision_id"] == scene["revision_id"]
        and row.get("source_id") == scene["source_id"]
        and row.get("speaker") == scene["speaker_id"]
        and loc.get("person_id") == scene["person_id"]
        and loc.get("speaker_id") == scene["speaker_id"]
        and loc.get("start_sample") == m["start_sample"]
        and loc.get("end_sample") == m["end_sample"]
        and loc.get("sample_rate") == m["sample_rate"] == scene["sample_rate"]
        and loc.get("sha256") == m["pcm_sha256"]
        and isinstance(start, int)
        and isinstance(end, int)
        and m["char_start"] <= start < end <= m["char_end"]
        and row.get("text") == m["text"][start:end]
    )


def _part(scene_id, position, role, **detail):
    return {"scene_id": scene_id, "position": position, "part": role, **detail}


def _member_part(scene_id, m):
    role = "resident_answer" if m["role"] == "answer" else "resident_explanation"
    return _part(scene_id, m["position"], role, member_role=m["role"])


def _read_member(retriever, scene, m):
    try:
        row = retriever.resolve(m["evidence_id"], m["char_start"], m["char_end"])
    except (KeyError, ValueError):
        return None
    return row if _matches_member(row, scene, m) else None


def _question(db, retriever, scene, first):
    """The designated question link is an ASR proximity candidate, never testimony."""
    origin = scene["question_origin_id"]
    if not origin or scene["question_status"] not in QUESTION_TYPES:
        return None
    link = db.execute(
        """SELECT * FROM question_link WHERE anchor_id=? AND origin_id=?
        AND disposition='adjacent_question_candidate' AND usable_as_fact=0""",
        (first["evidence_id"], origin),
    ).fetchone()
    recorded = db.execute(
        """SELECT c.evidence_id,i.revision_id,i.speaker_id,i.sample_rate,i.end_sample
        FROM scene_question_component c JOIN interviewer_fragment i USING(evidence_id)
        WHERE c.scene_id=? ORDER BY c.position""",
        (scene["id"],),
    ).fetchall()
    if (
        not link
        or not recorded
        or link["kind"] != scene["question_status"]
        or link["proposed_text"] != scene["question_text"]
        or not scene["question_text"].strip()
        or json.loads(link["component_ids"]) != [r["evidence_id"] for r in recorded]
    ):
        return None
    try:
        row = retriever.resolve(origin, 0, len(scene["question_text"]))
    except (ValueError, KeyError):
        return None
    loc = row.get("locator") or {}
    if (
        row.get("text") != scene["question_text"]
        or row.get("evidence_id") != origin
        or row.get("source_kind") != "audio"
        or row.get("role") != "interviewer"
        or row.get("citation_status") != "context_only"
        or row.get("status") != link["transcript_status"]
        or row.get("revision_id") != scene["revision_id"]
        or row.get("source_id") != scene["source_id"]
        or not row.get("speaker")
        or row["speaker"] == scene["speaker_id"]
        or loc.get("sample_rate") != scene["sample_rate"]
        or not isinstance(loc.get("end_sample"), int)
        or not isinstance(loc.get("start_sample"), int)
        or not 0 <= loc["start_sample"] < loc["end_sample"] <= scene["start_sample"]
        or any(
            r["revision_id"] != scene["revision_id"]
            or r["sample_rate"] != scene["sample_rate"]
            or r["speaker_id"] != row["speaker"]
            or r["end_sample"] > scene["start_sample"]
            for r in recorded
        )
    ):
        return None
    return row, _part(
        scene["id"],
        -1,
        "interviewer_question_context",
        component_ids=json.loads(link["component_ids"]),
        transcript_status=link["transcript_status"],
        link_status=link["source_status"],
        use="context_only",
    )


def _next(db, retriever, scene, last):
    link = db.execute(
        """SELECT * FROM continuity WHERE earlier_id=? AND earlier_row=?""",
        (scene["id"], last["evidence_id"]),
    ).fetchone()
    if not link or link["relation"] not in CONTINUITY:
        return None
    other = db.execute("SELECT * FROM scene WHERE id=?", (link["later_id"],)).fetchone()
    first = db.execute(
        "SELECT * FROM member WHERE scene_id=? AND position=0", (link["later_id"],)
    ).fetchone()
    if (
        not other
        or not first
        or other["question_origin_id"]
        or first["evidence_id"] != link["later_row"]
        or any(
            other[f] != scene[f]
            for f in (
                "revision_id",
                "source_id",
                "person_id",
                "speaker_id",
                "sample_rate",
            )
        )
        or not 0 <= first["start_sample"] - last["end_sample"] == link["gap_samples"]
    ):
        return None
    row = _read_member(retriever, other, first)
    if row:
        return row, _part(
            other["id"],
            first["position"],
            "resident_continuation",
            member_role=first["role"],
            relation=link["relation"],
            via_scene=scene["id"],
            use="timeline_only",
        )
    return None


def _groups(db, retriever, rows):
    groups = {}
    for ref, row in enumerate(rows, 1):
        if not _resident(row):
            continue
        member = db.execute(
            "SELECT * FROM member WHERE evidence_id=?", (row["evidence_id"],)
        ).fetchone()
        if not member:
            continue
        sid = member["scene_id"]
        scene = db.execute("SELECT * FROM scene WHERE id=?", (sid,)).fetchone()
        if not scene or not _matches_member(row, scene, member):
            continue
        if sid not in groups:
            groups[sid] = {"scene": scene, "anchors": []}
        groups[sid]["anchors"].append((ref, member))
    for group in groups.values():
        scene = group["scene"]
        sid = scene["id"]
        members = _members(db, sid)
        if not members:
            continue
        anchors = {m["evidence_id"]: ref for ref, m in group["anchors"]}
        positions = [m["position"] for _, m in group["anchors"]]
        parts = []
        question = _question(db, retriever, scene, members[0])
        if question:
            parts.append(question)
        for m in members:
            anchored = anchors.get(m["evidence_id"])
            if anchored:
                original = rows[anchored - 1]
                parts.append((original, _member_part(sid, m)))
            elif (
                m["position"] == 0
                or min(abs(m["position"] - p) for p in positions) <= 2
            ):
                candidate = _read_member(retriever, scene, m)
                if candidate:
                    parts.append((candidate, _member_part(sid, m)))
        if max(positions) >= members[-1]["position"] - 1:
            continuation = _next(db, retriever, scene, members[-1])
            if continuation:
                parts.append(continuation)

        # Give the linked question, nearby same-scene utterances, then verified
        # next scene priority. The writer still receives parts in source order.
        def priority(entry):
            _, part = entry
            if part["part"] == "interviewer_question_context":
                return (0, 0, 0)
            if part["part"] == "resident_continuation":
                return (3, 0, 0)
            if part["part"] == "resident_answer":
                return (1, 0, 0)
            pos = part["position"]
            return (2, min(abs(pos - p) for p in positions), pos)

        group.update(parts=parts, queued=deque(sorted(parts, key=priority)))
    return groups


def _include(groups, rows):
    refs = {row["evidence_id"]: i for i, row in enumerate(rows, 1)}
    original_count = len(rows)
    by_source = defaultdict(deque)
    for group in groups.values():
        by_source[group["scene"]["source_id"]].append(group["queued"])
    allocated = 0
    # Each source gets one new witness per round. Scenes within a source
    # take turns too, including when one high-ranked scene has many members.
    for _ in range(MAX_PER_SOURCE):
        for queues in by_source.values():
            for _ in range(len(queues)):
                queue = queues.popleft()
                while queue and queue[0][0]["evidence_id"] in refs:
                    queue.popleft()
                if not queue:
                    continue
                candidate, _part_metadata = queue.popleft()
                rows.append(dict(candidate))
                refs[candidate["evidence_id"]] = len(rows)
                if queue:
                    queues.append(queue)
                allocated += 1
                break
            if allocated >= MAX_ADDED:
                break
        if allocated >= MAX_ADDED:
            break
    details = []
    for group in groups.values():
        scene = group["scene"]
        parts = []
        for candidate, part in group["parts"]:
            eid = candidate["evidence_id"]
            if eid not in refs:
                continue
            ref = refs[eid]
            row = rows[ref - 1]
            if any(
                row.get(key) != candidate.get(key)
                for key in (
                    "revision_id",
                    "role",
                    "speaker",
                    "source_id",
                    "source_kind",
                    "citation_status",
                    "status",
                    "locator",
                )
            ):
                continue
            if not (
                candidate["start"] <= row["start"] < row["end"] <= candidate["end"]
                and row["text"]
                == candidate["text"][
                    row["start"] - candidate["start"] : row["end"] - candidate["start"]
                ]
            ):
                continue
            # A different source interval with the same ID is never silently
            # upgraded into a full question. Original hits retain their text.
            is_question = part["part"] == "interviewer_question_context"
            if is_question and (row["start"], row["end"]) != (
                candidate["start"],
                candidate["end"],
            ):
                continue
            if not row.get("episode") or part["part"] != "resident_continuation":
                row["episode"] = dict(part)
            parts.append(
                {
                    "ref": ref,
                    "evidence_id": eid,
                    "role": part["part"],
                    "offset_in_evidence": [row["start"], row["end"]],
                    **part,
                }
            )
        details.append(
            {
                "scene_id": scene["id"],
                "source_id": scene["source_id"],
                "revision_id": scene["revision_id"],
                "speaker_id": scene["speaker_id"],
                "anchor_refs": [ref for ref, _ in group["anchors"]],
                "question_status": scene["question_status"],
                "question_attached": any(
                    p["role"] == "interviewer_question_context" for p in parts
                ),
                "parts": parts,
            }
        )
    return rows, {
        "episodes": details,
        "base_rows": original_count,
        "added_rows": len(rows) - original_count,
        "added_evidence_ids": [r["evidence_id"] for r in rows[original_count:]],
    }


def expand_episodes(retriever, rows):
    """Keep every distinct ranked hit first and add at most eight scoped audio witnesses.

    The writer reads metadata['episodes'][i]['parts'] in order. Its 1-based
    refs index the returned rows. None of these links implies semantic assent.
    """
    if len(rows) > MAX_BASE:
        raise ValueError("Episode expansion accepts at most eight ranked hits")
    base = []
    seen = set()
    for row in rows:
        key = (row["evidence_id"], row["start"], row["end"])
        if key not in seen:
            base.append(dict(row))
            seen.add(key)
    if not any(_resident(r) for r in base):
        return _include({}, base)
    with closing(_open_scenes(retriever)) as scene_db:
        return _include(_groups(scene_db, retriever, base), base)
