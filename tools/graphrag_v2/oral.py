"""Expose the order of retrieved excerpts without attributing neighbors' words to a speaker."""

from collections import defaultdict
import re


_REVIEWED = {"reviewed", "reviewed_ready", "human_reviewed"}
# A qualifying or reversing clause can change how a quoted fragment reads.
_QUALIFICATION = re.compile(r"아니(?:라|고|었|에)|아닌|않(?:고|았|는|아)|말고|그런데|하지만|대신|오히려|다만|그렇지만")
_ORAL_REQUEST = re.compile(r"구술|인터뷰|발언|발화|주민|그분|말씀|그 말|증언|회고|그 사람|말했|말한")
_QUALIFIED_REQUEST = re.compile(r"말고|대신|아니|않|다만|대조|제안|반대|입장|취지|의견|바뀌|고쳐|정정|뜻")


def coordinates(row):
    loc = row.locator
    if row.kind != "audio" or not row.source_id or not row.revision_id:
        return {}
    speaker = loc.get("speaker_id")
    start, end, rate = (loc.get(key) for key in ("start_sample", "end_sample", "sample_rate"))
    if not speaker or not all(type(n) is int for n in (start, end, rate)) or start < 0 or start >= end or rate <= 0:
        return {}
    return {"speaker_id": speaker, "start_sample": start, "end_sample": end, "sample_rate": rate}


def group_passages(hits, graph):
    """Group nearby retrieved excerpts of one speaker. Gaps may contain unshown turns."""
    ordinal = {row.id: index for index, row in enumerate(hits)}
    by_speaker = defaultdict(list)
    groups = []
    for row in hits:
        pos = coordinates(row)
        if pos:
            key = (row.revision_id, row.source_id, row.role, pos["speaker_id"], pos["sample_rate"])
            by_speaker[key].append(row)
        else:
            groups.append([row])
    for key, rows in by_speaker.items():
        run = []
        rate = key[-1]
        for row in sorted(rows, key=lambda r: (r.locator["start_sample"], r.locator["end_sample"], r.id)):
            at = row.locator["start_sample"]
            if run and (at - run[-1].locator["end_sample"] > 12 * rate
                        or at - run[0].locator["start_sample"] > 30 * rate):
                groups.append(run)
                run = []
            run.append(row)
        groups.append(run)

    groups.sort(key=lambda entries: min(ordinal[r.id] for r in entries))
    sequences = []
    for entries in groups:
        if len(entries) < 2:
            continue
        members = [r.id for r in entries]
        # One direction is sufficient here. Time order is explicit in ordered_ids.
        links = {tuple(sorted((r.id, other))) for r in entries for other, rel in graph.get(r.id, ())
                 if rel == "co_evidence" and other in members and other != r.id}
        sequences.append({"ordered_ids": members, "co_evidence_pairs": sorted(links)})
    return [row for entries in groups for row in entries], sequences


def qualified_excerpt(question, citations, sequences, evidence, windows):
    """For a requested contrast, quote a short, claim-linked passage including the qualification.

    The claim edge selects context only. All displayed words still come from the
    reviewed, coordinate-bearing excerpts and must pass the final verifier.
    """
    if not _ORAL_REQUEST.search(question) or not _QUALIFIED_REQUEST.search(question):
        return None
    selected = {c["id"] for c in citations}
    if not selected or any(evidence[i].kind != "audio" or evidence[i].role != "resident" for i in selected):
        return None
    for sequence in sequences:
        if not selected.issubset(sequence["ordered_ids"]):
            continue
        related = set(selected)
        for a, b in sequence["co_evidence_pairs"]:
            if a in selected or b in selected:
                related.update((a, b))
        ordered = [evidence[i] for i in sequence["ordered_ids"] if i in related]
        if not 2 <= len(ordered) <= 4 or related == selected:
            continue
        if any(r.status not in _REVIEWED or not 2 <= len(r.text.strip()) <= 180 or
               r.text.strip() not in windows[r.id][1] for r in ordered):
            continue
        if not any(_QUALIFICATION.search(r.text) for r in ordered):
            continue
        return [r.citation(r.text.strip(), len(r.text) - len(r.text.lstrip()), len(r.text.rstrip())) for r in ordered]
    return None
