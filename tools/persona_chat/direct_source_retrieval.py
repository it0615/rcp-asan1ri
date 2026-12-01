"""Private retrieval of exact passages from the pinned research corpus."""

import copy
import io
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .corpus import build_audio_context
from .memory_index import check_vectors, digest
from .memory_store import book_attribution
from .search import frequencies, rank

MAX_PASSAGE_CHARS = 580
MAX_RESULT_CHARS = 1800
MAX_RESULT_ROWS = 3
MAX_DIAGNOSTIC_ROWS = 6
FOLLOWUP_AUDIO_SECONDS = 90
_INDEX_KIND = "private-direct-source-index"
_FILES = ("documents.jsonl", "vectors.npy")
_BOUNDARY = re.compile(r"\n+|(?<=[.!?。！？])(?:\s|$)")
_IMAGE_TITLE = re.compile(r"\.(?:jpe?g|png|webp|tiff?)$", re.IGNORECASE)
_REPORTED_PAST = re.compile(r"([가-힣]+[았었했]다)고\b")


def _audio_interval(piece):
    locator = piece.get("locator", {})
    rate = locator.get("sample_rate")
    start = locator.get("start_sample")
    end = locator.get("end_sample")
    if not all(type(value) is int for value in (rate, start, end)) or not (rate > 0 and 0 <= start < end):
        return None
    return start / rate, end / rate


def _matches_piece_scope(piece, anchor):
    kind = piece.get("kind")
    source = piece.get("source_id")
    if not source or source != anchor.get("source_id") or kind != anchor.get("kind"):
        return False
    if kind == "book":
        return bool(piece.get("id")) and piece["id"] == anchor.get("id")
    if kind == "web":
        return True
    if kind != "audio" or not piece.get("narrator_id") or piece["narrator_id"] != anchor.get("narrator_id"):
        return False
    interval = _audio_interval(piece)
    prior_interval = _audio_interval(anchor)
    return (
        interval is not None and prior_interval is not None
        and max(interval[0] - prior_interval[1], prior_interval[0] - interval[1], 0) <= FOLLOWUP_AUDIO_SECONDS
    )


def matches_source_scope(row, prior_records):
    """Check each excerpt in a candidate against the exact prior sources."""
    if prior_records is None:
        return True
    pieces = row.get("evidence", [])
    anchors = [piece for record in prior_records for piece in record.get("evidence", [])]
    return bool(pieces) and all(any(_matches_piece_scope(piece, anchor) for anchor in anchors) for piece in pieces)


def _passage_spans(text):
    """Split long transcriptions near line or sentence boundaries with overlap."""
    boundaries = [match.end() for match in _BOUNDARY.finditer(text)]
    start = 0
    while start < len(text):
        ceiling = min(start + MAX_PASSAGE_CHARS, len(text))
        if ceiling < len(text):
            end = max((point for point in boundaries if ceiling - 160 <= point <= ceiling), default=ceiling)
        else:
            end = ceiling
        raw = text[start:end]
        quote = raw.strip()
        if quote:
            quote_start = start + len(raw) - len(raw.lstrip())
            yield quote_start, quote_start + len(quote)
        if end == len(text):
            break
        start = max((point for point in boundaries if end - 170 <= point <= end - 90), default=end - 115)


def _quote_piece(source, start, end):
    text = source["text"]
    quote = text[start:end]
    positions = [
        {"start": match.start(), "end": match.start() + len(quote)}
        for match in re.finditer("(?=" + re.escape(quote) + ")", text)
    ]
    return {
        **{key: value for key, value in source.items() if key != "text"},
        "quote": quote,
        "quote_spans": positions,
        "ambiguous_location": len(positions) > 1,
    }


def _title(source):
    kind = source["kind"]
    title = source.get("title", "").strip()
    if kind == "audio":
        return "구술 기록"
    if kind == "web":
        return title or "웹 기록"
    if title and not _IMAGE_TITLE.search(title):
        return title
    return book_attribution(source).get("book_title") or "자서전"


def _row(ident, source, pieces):
    return {
        "id": ident, "title": _title(source),
        "source_kind": source["kind"], "narrator_id": source.get("narrator_id"),
        "reported_summary": "", "topics": [], "uncertainty": [],
        "evidence": pieces, "figure_refs": [],
        "human_validated": False, "resident_confirmed": False,
        "public_allowed": False, "chatbot_eligible": False,
    }


def _groups(store):
    sources = {source["id"]: source for source in store.iter_source_evidence()}
    neighbors = build_audio_context(list(sources.values()))
    groups = {}
    for ident, source in sorted(sources.items()):
        text = source["text"]
        for start, end in _passage_spans(text):
            pieces = [_quote_piece(source, start, end)]
            length = end - start
            if source["kind"] == "audio":
                for neighbor in neighbors[ident]:
                    adjacent = sources[neighbor["id"]]
                    quote = adjacent["text"].strip()
                    if length + len(quote) <= MAX_PASSAGE_CHARS:
                        offset = len(adjacent["text"]) - len(adjacent["text"].lstrip())
                        pieces.append(_quote_piece(adjacent, offset, offset + len(quote)))
                        length += len(quote)
                pieces.sort(key=lambda piece: piece["locator"]["start_sample"])
            token = f"source:{ident}:{start}"
            groups[token] = _row(token, source, pieces)
    return groups


def _documents(groups):
    documents = []
    for ident, row in groups.items():
        pieces = row["evidence"]
        text = "\n".join(piece["quote"] for piece in pieces)
        metadata = row["title"] if row["source_kind"] == "web" else ""
        if row["source_kind"] == "book":
            metadata = " ".join(book_attribution(pieces[0]).values())
        semantic_text = "\n".join((metadata, text)) if metadata else text
        documents.append({"id": ident, "text": text, "semantic_text": semantic_text})
    return documents


def _pinned_metadata(store, backend):
    return {
        "version": 1, "kind": _INDEX_KIND, "backend": backend.metadata,
        "source_corpus_manifest_sha256": store.source_corpus_manifest_sha256,
        "dataset_sha256": store.dataset_sha256,
    }


def build_direct_source_index(store, backend, destination):
    """Encode source passages and publish the index only after all files are written."""
    target = Path(destination)
    if target.exists():
        raise FileExistsError(target)
    backend.verify_model()
    documents = _documents(_groups(store))
    if not documents:
        raise ValueError("no eligible source excerpts")
    dimension = backend.metadata["dimension"]
    vectors = check_vectors(
        backend.encode_documents([document["semantic_text"] for document in documents]),
        len(documents),
        dimension,
    )
    backend.verify_model()

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".direct-source-", dir=target.parent))
    try:
        data_file = temporary / "documents.jsonl"
        data_file.write_text(
            "".join(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n" for document in documents),
            encoding="utf-8",
        )
        np.save(temporary / "vectors.npy", vectors, allow_pickle=False)
        receipt = {
            **_pinned_metadata(store, backend),
            "dimension": dimension, "row_count": len(documents),
            "files": {name: digest((temporary / name).read_bytes()) for name in _FILES},
        }
        (temporary / "receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8",
        )
        if target.exists():
            raise FileExistsError(target)
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return receipt


class DirectSourceIndex:
    """Serve verified literal evidence with no generated summary or semantic edges."""

    def __init__(self, store, search, path, expected_receipt):
        try:
            backend = search.backend
            root = Path(path)
            receipt_bytes = (root / "receipt.json").read_bytes()
            if digest(receipt_bytes) != expected_receipt:
                raise ValueError("receipt digest mismatch")
            receipt = json.loads(receipt_bytes)
            backend.verify_model()
            files = {name: (root / name).read_bytes() for name in _FILES}
            if (
                any(receipt.get(key) != value for key, value in _pinned_metadata(store, backend).items())
                or receipt["dimension"] != backend.metadata["dimension"]
                or receipt["files"] != {name: digest(raw) for name, raw in files.items()}
            ):
                raise ValueError("pin mismatch")
            groups = _groups(store)
            documents = [json.loads(line) for line in files["documents.jsonl"].splitlines()]
            if documents != _documents(groups) or len(documents) != receipt["row_count"]:
                raise ValueError("source passages mismatch")
            raw_vectors = np.load(io.BytesIO(files["vectors.npy"]), allow_pickle=False)
            self._vectors = check_vectors(raw_vectors, len(documents), receipt["dimension"])
            self._vectors.setflags(write=False)
        except (AttributeError, KeyError, OSError, TypeError, UnicodeError, ValueError) as exc:
            raise ValueError("invalid direct source index") from exc
        self._backend = backend
        self._groups = groups
        self._documents = documents
        self._frequencies = frequencies(documents)
        self.receipt_sha256 = expected_receipt

    def get(self, source_id_token):
        """Return an independent copy of a pinned passage record."""
        return copy.deepcopy(self._groups[source_id_token])

    def retrieve(self, rewritten, original, prior_records=None, limit=MAX_RESULT_ROWS):
        """Fuse exact passage lexical and dense ranks using both query forms."""
        if (
            not isinstance(rewritten, str) or not rewritten.strip()
            or not isinstance(original, str) or not original.strip()
            or type(limit) is not int or not 0 <= limit <= MAX_DIAGNOSTIC_ROWS
            or (prior_records is not None and not isinstance(prior_records, (list, tuple)))
        ):
            raise ValueError("invalid direct source search arguments")
        if not limit or (prior_records is not None and not prior_records):
            return []
        candidates = [
            i for i, document in enumerate(self._documents)
            if matches_source_scope(self._groups[document["id"]], prior_records)
        ]
        if not candidates:
            return []

        documents = [self._documents[i] for i in candidates]
        queries = list(dict.fromkeys((rewritten, original)))
        queries_vectors = check_vectors(
            self._backend.encode_queries(queries), len(queries), self._vectors.shape[1],
        )
        similarities = np.max(self._vectors[candidates] @ queries_vectors.T, axis=1)
        dense = [documents[i]["id"] for i in np.argsort(-similarities, kind="stable")[:40]]
        scores = defaultdict(float)
        lexical_scores = defaultdict(float)
        lexical_df = self._frequencies if prior_records is None else frequencies(documents)
        for query in queries:
            lexical = rank(documents, _REPORTED_PAST.sub(r"\1", query), limit=40, df=lexical_df)
            for position, document in enumerate(lexical):
                ident = document["id"]
                lexical_scores[ident] = max(lexical_scores[ident], 1 / (20 + position + 1))
        for position, ident in enumerate(dense):
            scores[ident] += 1 / (20 + position + 1)
        for ident, score in lexical_scores.items():
            scores[ident] += score

        result = []
        seen = set()
        chars = 0
        char_budget = MAX_RESULT_CHARS if limit <= MAX_RESULT_ROWS else MAX_RESULT_CHARS * 2
        for ident in sorted(scores, key=lambda token: (-scores[token], token)):
            pieces = self._groups[ident]["evidence"]
            keys = {(piece["id"], piece["quote"]) for piece in pieces}
            new_chars = sum(len(piece["quote"]) for piece in pieces)
            if not keys - seen or chars + new_chars > char_budget:
                continue
            if len(keys) > 1 and len(keys & seen) / len(keys) >= 0.7:
                continue
            result.append(self.get(ident))
            seen.update(keys)
            chars += new_chars
            if len(result) == limit:
                break
        return result
