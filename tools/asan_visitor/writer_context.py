"""Compact the private writer's input after retrieval, without dropping evidence."""

CONTEXT_NOTE = (
    "source_metadata 각 행은 [source,title,kind,source_family,role,speaker,use] 순서다. "
    "sources 각 묶음은 [1부터 센 메타데이터 행 번호, 공통 라벨, 발췌 목록]이다. "
    "각 발췌 [ref, 라벨 뒷부분, 원문]에서 공통 라벨과 뒷부분을 붙여 읽고 ref로 인용한다. "
    "oral_episodes.parts는 순서대로 같은 ref의 발화를 가리킨다."
)

_META_FIELDS = ("source", "title", "kind", "source_family", "role", "speaker", "use")


def _label_prefix(spans):
    """Share only whole labels or their semantic prefix, never part of a timestamp."""
    labels = [span.get("label", "") for span in spans]
    if not labels:
        return ""
    first = labels[0]
    if all(label == first for label in labels):
        return first
    head, delimiter, _ = first.partition(" · ")
    prefix = head + delimiter
    return prefix if delimiter and all(label.startswith(prefix) for label in labels) else ""


def _episode(episode):
    parts = []
    for part in episode["parts"]:
        # Ledger IDs and offsets still live on the server-side evidence selected by ref.
        detail = {
            key: value for key, value in part.items()
            if key not in ("evidence_id", "offset_in_evidence", "component_ids")
        }
        if detail.get("scene_id") == episode.get("scene_id"):
            detail.pop("scene_id", None)
        if detail.get("part") == detail.get("role"):
            detail.pop("part", None)
        parts.append(detail)
    return {key: parts if key == "parts" else value for key, value in episode.items()
            if key != "revision_id"}


def compact_context(payload):
    """Return a JSON-ready model view, retaining exact span text, order and ref numbers."""
    result = {key: value for key, value in payload.items() if key not in ("sources", "oral_episodes")}
    metadata_rows = []
    groups = []
    for group in payload["sources"]:
        metadata = {**group["metadata"], "source_family": group.get("source_family")}
        row = [metadata.get(field) for field in _META_FIELDS]
        extras = {key: value for key, value in metadata.items() if key not in _META_FIELDS}
        if extras:
            row.append(extras)
        if row not in metadata_rows:
            metadata_rows.append(row)
        metadata_index = metadata_rows.index(row) + 1
        prefix = _label_prefix(group["spans"])
        spans = []
        for span in group["spans"]:
            witness = [span["ref"], span.get("label", "")[len(prefix):], span["text"]]
            qualifiers = {k: v for k, v in span.items() if k not in ("ref", "label", "text")}
            if qualifiers:
                witness.append(qualifiers)
            spans.append(witness)
        compact_group = [metadata_index, prefix, spans]
        more = {key: value for key, value in group.items() if key not in ("metadata", "source_family", "spans")}
        if more:
            compact_group.append(more)
        groups.append(compact_group)
    result["source_metadata"] = metadata_rows
    result["sources"] = groups
    result["oral_episodes"] = [_episode(episode) for episode in payload.get("oral_episodes", [])]
    return result
