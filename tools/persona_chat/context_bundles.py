"""Pinned, retrieval-only bundles of nearby original quotes in a reviewed story."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import io
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .memory_index import check_vectors, digest
from .search import terms


_POLICY = {
    'near_gap_seconds': 4, 'max_gap_seconds': 12, 'max_window_seconds': 65, 'max_member_seconds': 42,
    'max_members': 4, 'max_characters': 1050, 'short_member_characters': 160,
    'requires_reviewed_story_membership': True,
    'split_on_canonical_topic_boundaries': True, 'requires_additional_exact_excerpts': True,
    'more_distant_clips_share_literal_term': True,
}
_FILES = ('documents.jsonl', 'vectors.npy')
_SHA256 = re.compile(r'[0-9a-f]{64}\Z')
_OCCURRENCE = re.compile(r'제\s*(\d+)\s*회')
_YEAR = re.compile(r'(?<!\d)([12]\d{3})\s*년')
_DATES = re.compile(r'(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일')
_TOPIC_CHANGE = re.compile(
    r'^\s*(?:그건\s*그렇고|다른\s*(?:얘기|이야기|날|때|경우)|별개로|화제를\s*바꿔|'
    r'(?:근데|그런데)\s+얼마\s*전에)'
)
_FILLER_WORDS = frozenset('그런데 그러면 그래도 그래서 그렇게 그리고 근데 이제 그다음 그때부터 그러니까 이렇게 저렇게'.split())


@dataclass(frozen=True)
class ContextBundle:
    id: str
    member_ids: tuple[str, ...]
    text: str
    source_id: str
    narrator_id: str
    parent_ids: tuple[str, ...]
    start_sample: int
    end_sample: int
    sample_rate: int

    def document(self):
        return {
            'id': self.id, 'member_ids': list(self.member_ids), 'text': self.text,
            'source_id': self.source_id, 'narrator_id': self.narrator_id, 'parent_ids': list(self.parent_ids),
            'start_sample': self.start_sample, 'end_sample': self.end_sample, 'sample_rate': self.sample_rate,
        }


@dataclass(frozen=True)
class _Member:
    id: str
    origin: tuple[str, str, int]
    start: int
    end: int
    excerpts: tuple[tuple[int, int, str, str], ...]
    episode_markers: tuple[set, ...]
    breaks_topic: bool
    words: frozenset[str]


def _member(row):
    if (row.get('source_kind') != 'audio' or row.get('story_scope', 'atomic') != 'atomic'
            or row.get('ai_reviewed') is not True or not row.get('narrator_id')):
        return None
    origin = None
    excerpts = []
    for evidence in row.get('evidence', []):
        loc = evidence.get('locator', {})
        start, end, rate = (loc.get(field) for field in ('start_sample', 'end_sample', 'sample_rate'))
        quote = evidence.get('quote')
        item_origin = (evidence.get('source_id'), evidence.get('narrator_id'), rate)
        if (evidence.get('kind') != 'audio' or not item_origin[0]
                or item_origin[1] != row['narrator_id'] or (origin is not None and origin != item_origin)
                or any(type(value) is not int for value in (start, end, rate))
                or not (0 <= start < end and rate > 0)
                or not isinstance(quote, str) or not quote.strip()
                or evidence.get('validation', {}).get('quote_eligible', True) is not True):
            return None
        origin = item_origin
        excerpts.append((start, end, evidence['id'], quote))
    if not excerpts:
        return None
    ordered = tuple(sorted(set(excerpts)))
    start, end = ordered[0][0], max(item[1] for item in ordered)
    if end - start > origin[2] * _POLICY['max_member_seconds']:
        return None
    text = '\n'.join(item[3] for item in ordered)
    return _Member(
        row['id'], origin, start, end, ordered,
        tuple(set(pattern.findall(text)) for pattern in (_YEAR, _OCCURRENCE, _DATES)),
        any(_TOPIC_CHANGE.search(item[3]) for item in ordered),
        frozenset(word for word in terms(text)
                  if len(word) >= 3 and not word.isdecimal() and word not in _FILLER_WORDS),
    )


def _fits(group, member, boundaries, common_words):
    if member.breaks_topic or len(group) >= _POLICY['max_members']:
        return False
    start, end, rate = group[0].start, max(item.end for item in group), member.origin[2]
    if (member.start - end > rate * _POLICY['max_gap_seconds']
            or max(end, member.end) - start > rate * _POLICY['max_window_seconds']
            or any(end <= boundary <= member.start for boundary in boundaries)):
        return False
    if member.start - end > rate * _POLICY['near_gap_seconds']:
        adjoining = next(item for item in reversed(group) if item.end == end)
        if not (adjoining.words & member.words) - common_words:
            return False
    return all(not (prior and current and prior.isdisjoint(current))
               for item in group for prior, current in zip(item.episode_markers, member.episode_markers))


def _make_bundle(members, parent_id):
    if len(members) < 2 or not any(
        sum(len(quote) for _, _, _, quote in member.excerpts) <= _POLICY['short_member_characters']
        for member in members
    ):
        return None
    unique = {excerpt for member in members for excerpt in member.excerpts}
    if any(unique.issubset(member.excerpts) for member in members):
        return None
    excerpts = sorted(unique)
    text = '\n'.join(quote for _, _, _, quote in excerpts)
    if len(excerpts) < 2 or len(text) > _POLICY['max_characters']:
        return None
    member_ids = tuple(member.id for member in members)
    key = 'context-bundle:' + digest(json.dumps(member_ids, separators=(',', ':')).encode())
    source, narrator, rate = members[0].origin
    return ContextBundle(key, member_ids, text, source, narrator, (parent_id,),
                         members[0].start, max(member.end for member in members), rate)


def build_context_bundles(store):
    """Derive local windows from checked story membership and exact clip bindings.

    A window is a search document. Membership neither changes the original
    memory/evidence records nor asserts equality between their facts or events.
    """
    rows = store.memories
    members = {row['id']: member for row in rows if (member := _member(row)) is not None}
    word_counts = Counter(word for member in members.values() for word in member.words)
    common_words = {word for word, count in word_counts.items() if count > max(3, len(members) // 20)}
    boundaries = defaultdict(list)
    for evidence in store.iter_source_evidence():
        if evidence['kind'] != 'audio' or not _TOPIC_CHANGE.search(evidence['text']):
            continue
        locator = evidence['locator']
        origin = (evidence['source_id'], evidence['narrator_id'], locator['sample_rate'])
        boundaries[origin].append(locator['start_sample'])
    bundles = {}
    for parent in sorted(rows, key=lambda row: row['id']):
        if (parent.get('story_scope') != 'topic' or parent.get('source_kind') != 'audio'
                or parent.get('ai_reviewed') is not True or not parent.get('narrator_id')):
            continue
        owned = {(item.get('id'), item.get('quote')) for item in parent.get('evidence', [])}
        by_origin = defaultdict(list)
        for member_id in parent.get('member_card_ids', []):
            member = members.get(member_id)
            if (member and member.origin[1] == parent['narrator_id']
                    and all((ident, quote) in owned for _, _, ident, quote in member.excerpts)):
                by_origin[member.origin].append(member)
        for origin, candidates in by_origin.items():
            groups = []
            for member in sorted(candidates, key=lambda item: (item.start, item.end, item.id)):
                if not groups or not _fits(groups[-1], member, boundaries.get(origin, ()), common_words):
                    groups.append([])
                groups[-1].append(member)
            for group in groups:
                result = _make_bundle(group, parent['id'])
                if result is None:
                    continue
                previous = bundles.get(result.id)
                bundles[result.id] = (
                    result if previous is None else replace(previous, parent_ids=(*previous.parent_ids, parent['id']))
                )
    return tuple(bundles[ident] for ident in sorted(bundles))


def _binding(store, embedding_pin):
    if not isinstance(embedding_pin, str) or not _SHA256.fullmatch(embedding_pin):
        raise ValueError('invalid memory embedding index pin')
    return {
        'version': 1, 'kind': 'private-audio-context-bundles', 'policy': _POLICY.copy(),
        'dataset_sha256': store.dataset_sha256,
        'source_corpus_manifest_sha256': store.source_corpus_manifest_sha256,
        'embedding_index_sha256': embedding_pin,
    }


def build_context_bundle_index(store, directory, *, encode, embedding_index_sha256):
    """Encode the bundle documents with the bound memory embedding model."""
    target = Path(directory)
    if target.exists():
        raise FileExistsError(target)
    metadata = _binding(store, embedding_index_sha256)
    docs = [bundle.document() for bundle in build_context_bundles(store)]
    if not docs:
        raise ValueError('no eligible contextual bundles')
    vectors = check_vectors(encode([doc['text'] for doc in docs]), len(docs))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.context-bundles-', dir=target.parent))
    try:
        (temporary / _FILES[0]).write_text(
            ''.join(json.dumps(doc, ensure_ascii=False, sort_keys=True) + '\n' for doc in docs),
            encoding='utf-8',
        )
        np.save(temporary / _FILES[1], vectors, allow_pickle=False)
        manifest = {
            **metadata, 'row_count': len(docs), 'dimension': int(vectors.shape[1]),
            'files': {name: digest((temporary / name).read_bytes()) for name in _FILES},
        }
        (temporary / 'manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8',
        )
        if target.exists():
            raise FileExistsError(target)
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return manifest


class ContextBundleIndex:
    """Load bundles only when their texts and members match the pinned store."""
    def __init__(self, store, directory, expected_manifest_sha256, *, expected_embedding_index_sha256):
        try:
            path = Path(directory)
            raw = (path / 'manifest.json').read_bytes()
            if digest(raw) != expected_manifest_sha256:
                raise ValueError('manifest pin mismatch')
            manifest = json.loads(raw)
            expected = _binding(store, expected_embedding_index_sha256)
            files = {name: (path / name).read_bytes() for name in _FILES}
            if (any(manifest.get(key) != value for key, value in expected.items())
                    or manifest.get('files') != {name: digest(data) for name, data in files.items()}):
                raise ValueError('bundle index binding mismatch')
            bundles = build_context_bundles(store)
            documents = [json.loads(line) for line in files[_FILES[0]].splitlines()]
            if not bundles or len(documents) != manifest['row_count'] or documents != [bundle.document() for bundle in bundles]:
                raise ValueError('noncanonical bundle documents')
            vectors = check_vectors(np.load(io.BytesIO(files[_FILES[1]]), allow_pickle=False),
                                    len(documents), manifest['dimension'])
        except (OSError, ValueError, TypeError, KeyError, EOFError) as exc:
            raise ValueError('invalid context bundle index') from exc
        self.manifest_sha256 = expected_manifest_sha256
        self.bundles = bundles
        self.vectors = np.frombuffer(vectors.tobytes(), dtype=vectors.dtype).reshape(vectors.shape)

    @property
    def docs(self):
        return [bundle.document() for bundle in self.bundles]
