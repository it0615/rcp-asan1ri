"""Recording-local oral scenes with original selectors and strictly separate ASR context."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

BASE = Path(__file__).resolve().parents[2] / 'output/graphrag-rebuild-20261129'
DEFAULT_LEDGER = BASE / 'candidate-v1/research.sqlite3'
DEFAULT_SCENES = BASE / 'selective-v5/scenes.sqlite3'
LEDGER_SHA256 = 'c4fcbcd31a087826a0f7bd709f3b4213c13b4b7838b640af3d395c70916f69f8'
# Sample-level adjacency uses all diarized segments, including unusable resident fragments.
MAX_GAP_SECONDS = 1.5
MAX_SCENE_SECONDS = 18
MAX_MEMBERS = 4
MAX_QUESTION_GAP = 8
MAX_PAUSE_SECONDS = 8
APP_ID = 0x41534335
QUESTION_END = re.compile(r'[?？][\s”’"\')\]]*$')
CHANGE = re.compile(r'^(?:그건\s*그렇고|그건\s*그거고|다른\s*(?:얘기|이야기)|얘기가\s*다른데|화제를\s*바꿔)')


HANDOFF = re.compile(
    r'(?:다음\s*(?:질문|주제)|궁금한\s*(?:점|거|것).{0,18}(?:물어보|질문)|'
    r'까지\s*하고\s*(?:또\s*)?다음[. …]*$)'
)
PERSONAL_TOPIC = re.compile(r'^(?:제|내)\s*(?:취미|고향|직업)(?:\s|[는은이가를,])')


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash(path):
    digest = sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    db.row_factory = sqlite3.Row
    return db


@dataclass(frozen=True)
class Turn:
    id: str
    source_id: str
    speaker_id: str
    person_id: str
    revision_id: str
    sample_rate: int
    start_sample: int
    end_sample: int
    role: str
    status: str
    text: str
    locator: dict

    @property
    def reviewed(self):
        return self.role == 'resident' and self.status == 'reviewed'


@dataclass(frozen=True)
class Scene:
    id: str
    source_id: str
    speaker_id: str
    person_id: str
    revision_id: str
    start_sample: int
    end_sample: int
    sample_rate: int
    text: str
    row_ids: tuple[str, ...]
    question_ids: tuple[str, ...]
    question_text: str
    question_status: str
    boundary: str
    question_detail: str
    preceding_interviewer_id: str | None

    @property
    def evidence_ids(self):
        """All original segment IDs. Only row_ids are reviewed resident evidence."""
        return self.question_ids + self.row_ids


def _overlaps(timeline):
    """Mark both ends of every overlap, including a prior long interjection."""
    affected = set()
    active = []
    for turn in timeline:
        active = [t for t in active if t.source_id == turn.source_id and t.end_sample > turn.start_sample]
        if active:
            affected.add(turn.id)
            affected.update(t.id for t in active)
        active.append(turn)
    return affected


def _boundary(previous, turn, group, overlapping):
    if previous is None or previous.source_id != turn.source_id:
        return 'recording_start'
    if previous.role == 'interviewer':
        return 'interviewer_turn'
    if previous.role != 'resident':
        return 'other_speaker'
    if previous.speaker_id != turn.speaker_id or previous.person_id != turn.person_id:
        return 'speaker_change'
    if not previous.reviewed:
        return 'unreviewed_interval'
    if not (turn.speaker_id and turn.person_id) or previous.revision_id != turn.revision_id or previous.sample_rate != turn.sample_rate:
        return 'identity_or_revision_boundary'
    if previous.id in overlapping or turn.id in overlapping:
        return 'overlapping_speech'
    if (QUESTION_END.search(previous.text) or QUESTION_END.search(turn.text)
            or HANDOFF.search(previous.text) or HANDOFF.search(turn.text)
            or CHANGE.match(turn.text.strip()) or PERSONAL_TOPIC.match(turn.text.strip())):
        return 'resident_question_or_topic_change'
    if turn.start_sample - previous.end_sample > MAX_GAP_SECONDS * turn.sample_rate:
        return 'time_gap'
    if len(group) >= MAX_MEMBERS or turn.end_sample - group[0].start_sample > MAX_SCENE_SECONDS * turn.sample_rate:
        return 'length_limit'
    return None


def partition(timeline):
    """Return (opening boundary, ordered reviewed rows) for each candidate scene."""
    ordered = sorted(timeline, key=lambda t: (t.source_id, t.start_sample, t.end_sample, t.id))
    overlapping = _overlaps(ordered)
    groups = []
    previous = None
    for turn in ordered:
        if turn.reviewed:
            current = groups[-1][1] if groups else []
            boundary = _boundary(previous, turn, current, overlapping)
            if boundary:
                groups.append((boundary, [turn]))
            else:
                current.append(turn)
        previous = turn
    return groups


SCHEMA = """
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE scene(
    id TEXT PRIMARY KEY, source_id TEXT NOT NULL, speaker_id TEXT NOT NULL,
    person_id TEXT NOT NULL, revision_id TEXT NOT NULL, start_sample INTEGER NOT NULL,
    end_sample INTEGER NOT NULL, sample_rate INTEGER NOT NULL, text TEXT NOT NULL,
    boundary TEXT NOT NULL, question_status TEXT NOT NULL, question_detail TEXT NOT NULL,
    question_text TEXT NOT NULL, question_origin_id TEXT,
    preceding_interviewer_id TEXT REFERENCES interviewer_fragment(evidence_id),
    CHECK(start_sample < end_sample)
);
CREATE TABLE member(
    evidence_id TEXT PRIMARY KEY, scene_id TEXT NOT NULL REFERENCES scene(id),
    position INTEGER NOT NULL, role TEXT NOT NULL CHECK(role IN ('answer','explanation')),
    revision_id TEXT NOT NULL, review_version INTEGER NOT NULL, status TEXT NOT NULL,
    start_sample INTEGER NOT NULL, end_sample INTEGER NOT NULL, sample_rate INTEGER NOT NULL,
    pcm_sha256 TEXT NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
    scene_char_start INTEGER NOT NULL, scene_char_end INTEGER NOT NULL,
    text TEXT NOT NULL, text_sha256 TEXT NOT NULL, tags_json TEXT NOT NULL,
    UNIQUE(scene_id,position), CHECK(char_start = 0 AND char_end=length(text)),
    CHECK(scene_char_end-scene_char_start=char_end)
);
CREATE TABLE interviewer_fragment(
    evidence_id TEXT PRIMARY KEY, revision_id TEXT NOT NULL, speaker_id TEXT NOT NULL,
    start_sample INTEGER NOT NULL, end_sample INTEGER NOT NULL, sample_rate INTEGER NOT NULL,
    pcm_sha256 TEXT NOT NULL, text TEXT NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
    status TEXT NOT NULL, transcript_source TEXT NOT NULL, source_units TEXT NOT NULL,
    CHECK(char_start=0 AND char_end=length(text))
);
CREATE TABLE scene_question_component(
    scene_id TEXT NOT NULL REFERENCES scene(id), position INTEGER NOT NULL,
    evidence_id TEXT NOT NULL REFERENCES interviewer_fragment(evidence_id),
    PRIMARY KEY(scene_id,position), UNIQUE(scene_id,evidence_id)
);
CREATE TABLE question_link(
    anchor_id TEXT NOT NULL REFERENCES member(evidence_id), origin_id TEXT NOT NULL,
    kind TEXT NOT NULL, source_status TEXT NOT NULL, gap_samples INTEGER NOT NULL,
    component_ids TEXT NOT NULL, proposed_text TEXT NOT NULL, transcript_status TEXT NOT NULL,
    disposition TEXT NOT NULL, usable_as_fact INTEGER NOT NULL CHECK(usable_as_fact=0),
    PRIMARY KEY(anchor_id,origin_id)
);
CREATE TABLE continuity(
    earlier_id TEXT PRIMARY KEY REFERENCES scene(id), later_id TEXT UNIQUE NOT NULL REFERENCES scene(id),
    earlier_row TEXT NOT NULL REFERENCES member(evidence_id), later_row TEXT NOT NULL REFERENCES member(evidence_id),
    gap_samples INTEGER NOT NULL CHECK(gap_samples>=0), relation TEXT NOT NULL CHECK(relation IN ('adjacent_across_length_limit','adjacent_after_pause'))
);
CREATE TABLE evidence_alias(
    evidence_id TEXT PRIMARY KEY, original_id TEXT NOT NULL REFERENCES member(evidence_id), layer TEXT NOT NULL
);
CREATE INDEX alias_original ON evidence_alias(original_id);
"""


def _timeline(db):
    rows = []
    for e in db.execute("SELECT id,revision_id,role,status,text,locator_json FROM evidence_span WHERE kind='audio'"):
        loc = json.loads(e['locator_json'])
        rows.append(Turn(e['id'], loc['source_id'], loc['speaker_id'], loc['person_id'],
                         e['revision_id'], loc['sample_rate'], loc['start_sample'], loc['end_sample'],
                         e['role'], e['status'], e['text'], loc))
    return sorted(rows, key=lambda t: (t.source_id, t.start_sample, t.end_sample, t.id))


@dataclass(frozen=True)
class Question:
    anchor: str
    origin: str
    kind: str
    link_status: str
    gap: int
    component_ids: tuple[str, ...]
    text: str
    transcript_status: str


def _questions(db):
    links = defaultdict(list)
    for anchor, turn, status, gap, ids, text, asr in db.execute("""
        SELECT l.anchor_id,l.turn_id,l.status,l.gap_samples,t.component_ids_json,t.text,t.status
        FROM context_composed_question_link l JOIN context_interviewer_turn t USING(turn_id)
        ORDER BY l.anchor_id,l.turn_id"""):
        links[anchor].append(Question(anchor, turn, 'composed_asr_candidate', status, gap,
                                      tuple(json.loads(ids)), text, asr))
    for anchor, segment, status, gap, text, asr in db.execute("""
        SELECT l.anchor_id,l.neighbor_id,l.status,l.gap_samples,q.text,q.asr_status
        FROM context_link l JOIN question_candidate q ON q.segment_id=l.neighbor_id
        WHERE l.relation='question_answer_candidate' ORDER BY l.anchor_id,l.neighbor_id"""):
        links[anchor].append(Question(anchor, segment, 'asr_candidate', status, gap, (segment,), text, asr))
    return links


def _direct(q, first, timeline, index, overlapping):
    parts = timeline[max(0, index - len(q.component_ids)):index]
    return (tuple(p.id for p in parts) == q.component_ids
            and all(p.role == 'interviewer' and p.source_id == first.source_id
                    and p.sample_rate == first.sample_rate and p.speaker_id == parts[0].speaker_id
                    and p.id not in overlapping for p in parts)
            and first.id not in overlapping
            and 0 <= first.start_sample - parts[-1].end_sample == q.gap <= first.sample_rate * MAX_QUESTION_GAP)


def _scene_context(first, index, timeline, alternatives, transcripts, overlapping):
    preceding = timeline[index-1] if index else None
    selected = next((q for q in alternatives if _direct(q, first, timeline, index, overlapping)), None)
    previous_id = None
    detail = 'no_adjacent_interviewer'
    if preceding and preceding.source_id == first.source_id and preceding.role == 'interviewer':
        previous_id = preceding.id
        transcript = transcripts.get(previous_id)
        if first.id in overlapping or previous_id in overlapping:
            detail = 'overlapping_interviewer_or_answer'
        elif first.start_sample - preceding.end_sample > MAX_QUESTION_GAP * first.sample_rate:
            detail = 'preceding_interviewer_distant'
        elif not transcript or not transcript['text'].strip():
            detail = 'no_transcript_for_preceding_interviewer'
        else:
            detail = 'preceding_interviewer_question_unestablished'
    if selected:
        detail = selected.transcript_status
    elif alternatives and previous_id is None:
        detail = 'question_candidate_across_intervening_turn'
    return selected, previous_id, detail


def _member_tags(db):
    tags = {}
    for parent, public_id, loc in db.execute("""
        SELECT v.parent_id,e.id,e.locator_json FROM evidence_variant v
        JOIN evidence_span e ON e.id=v.evidence_id WHERE v.layer='public_release_127fad7d'"""):
        published = json.loads(loc)['published']
        tags[parent] = {'source_layer': 'public_release_127fad7d', 'source_id': public_id,
                        'topics': published.get('topics', []), 'places': published.get('places', []),
                        'memory_ids': published.get('memory_ids', [])}
    return tags


def _write_scene(db, group, boundary, selected, previous_id, detail, tags):
    first = group[0]
    ident = 'scene:' + first.id
    joined = '\n'.join(turn.text for turn in group)
    db.execute('INSERT INTO scene VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
               (ident, first.source_id, first.speaker_id, first.person_id, first.revision_id,
                first.start_sample, group[-1].end_sample, first.sample_rate, joined, boundary,
                selected.kind if selected else 'no_question', detail, selected.text if selected else '',
                selected.origin if selected else None, previous_id))
    offset = 0
    for pos, turn in enumerate(group):
        size = len(turn.text)
        db.execute('INSERT INTO member VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                   (turn.id, ident, pos, 'answer' if pos == 0 else 'explanation', turn.revision_id,
                    turn.locator['review_version'], turn.status, turn.start_sample, turn.end_sample,
                    turn.sample_rate, turn.locator['sha256'], 0, size, offset, offset + size,
                    turn.text, sha256(turn.text.encode()).hexdigest(), _json(tags.get(turn.id, {}))))
        offset += size + 1
    if selected:
        db.executemany('INSERT INTO scene_question_component VALUES (?,?,?)',
                       [(ident, i, eid) for i, eid in enumerate(selected.component_ids)])
    return ident


def _populate(src, db):
    timeline = _timeline(src)
    index = {t.id: i for i, t in enumerate(timeline)}
    overlapping = _overlaps(timeline)
    transcripts = {r['segment_id']: r for r in src.execute('SELECT segment_id,text,status,source,unit FROM context_transcript')}
    for t in timeline:
        if t.role == 'interviewer':
            tr = transcripts.get(t.id)
            text = tr['text'] if tr else ''
            db.execute('INSERT INTO interviewer_fragment VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (t.id,t.revision_id,t.speaker_id,t.start_sample,t.end_sample,t.sample_rate,
                        t.locator['sha256'],text,0,len(text),tr['status'] if tr else 'unavailable',
                        tr['source'] if tr else '',tr['unit'] if tr else '[]'))
    questions = _questions(src)
    tags = _member_tags(src)
    selected_origins = set()
    first_seen = set()
    accepted = set()
    previous_id = previous_last = None
    for boundary, group in partition(timeline):
        first = group[0]
        selected, previous_interviewer, detail = _scene_context(
            first, index[first.id], timeline, questions[first.id], transcripts, overlapping)
        scene_id = _write_scene(db, group, boundary, selected, previous_interviewer, detail, tags)
        relation = None
        if boundary == 'length_limit':
            relation = 'adjacent_across_length_limit'
        elif boundary == 'time_gap' and first.start_sample - previous_last.end_sample <= MAX_PAUSE_SECONDS * first.sample_rate:
            relation = 'adjacent_after_pause'
        if relation:
            db.execute('INSERT INTO continuity VALUES (?,?,?,?,?,?)',
                       (previous_id, scene_id, previous_last.id, first.id,
                        first.start_sample - previous_last.end_sample, relation))
        previous_id, previous_last = scene_id, group[-1]
        if selected:
            selected_origins.add(selected.origin)
        for t in group:
            accepted.add(t.id)
            for q in questions[t.id]:
                if q == selected:
                    disposition = 'adjacent_question_candidate'
                elif q.origin in first_seen or q.origin in selected_origins:
                    disposition = 'same_question_repeated'
                elif t == first and selected:
                    disposition = 'component_alternative'
                else:
                    disposition = 'intervening_or_overlapping_turn'
                first_seen.add(q.origin)
                db.execute('INSERT INTO question_link VALUES (?,?,?,?,?,?,?,?,?,0)',
                           (q.anchor,q.origin,q.kind,q.link_status,q.gap,_json(q.component_ids),
                            q.text,q.transcript_status,disposition))
    anchors = {row[0] for row in src.execute('SELECT anchor_id FROM context_anchor')}
    if accepted != anchors:
        raise ValueError('reviewed resident timeline and anchor ledger differ')
    aliases = ((a, original, layer) for a, original, layer in src.execute(
        'SELECT evidence_id,parent_id,layer FROM evidence_variant ORDER BY evidence_id') if original in accepted)
    db.executemany('INSERT INTO evidence_alias VALUES (?,?,?)', aliases)


def _summary(db, digest):
    def counts(sql):
        return dict(db.execute(sql))

    return {
        'ledger_sha256': digest, 'scenes': db.execute('SELECT count(*) FROM scene').fetchone()[0],
        'reviewed_resident_members': db.execute('SELECT count(*) FROM member').fetchone()[0],
        'scenes_per_recording': counts('SELECT source_id,count(*) FROM scene GROUP BY source_id'),
        'members_per_recording': counts('SELECT source_id,count(*) FROM scene JOIN member ON scene.id=member.scene_id GROUP BY source_id'),
        'scene_size_distribution': counts('SELECT n,count(*) FROM (SELECT count(*) n FROM member GROUP BY scene_id) GROUP BY n'),
        'opening_boundaries': counts('SELECT boundary,count(*) FROM scene GROUP BY boundary'),
        'question_status': counts('SELECT question_status,count(*) FROM scene GROUP BY question_status'),
        'question_detail': counts('SELECT question_detail,count(*) FROM scene GROUP BY question_detail'),
        'question_links': counts('SELECT disposition,count(*) FROM question_link GROUP BY disposition'),
        'verified_timeline_continuity_edges': db.execute('SELECT count(*) FROM continuity').fetchone()[0],
        'timeline_edge_types': counts('SELECT relation,count(*) FROM continuity GROUP BY relation'),
        'aliases': db.execute('SELECT count(*) FROM evidence_alias').fetchone()[0],
        'rules': {'max_gap_seconds': MAX_GAP_SECONDS, 'max_scene_seconds': MAX_SCENE_SECONDS,
                  'max_members': MAX_MEMBERS, 'max_question_gap_seconds': MAX_QUESTION_GAP,
                  'max_pause_seconds': MAX_PAUSE_SECONDS},
    }


def build_scenes(ledger=DEFAULT_LEDGER, target=DEFAULT_SCENES, *, expected_ledger_sha256=LEDGER_SHA256):
    """Build a private sidecar atomically. Refuse to replace any other kind of file."""
    ledger, target = Path(ledger).resolve(), Path(target).absolute()
    if target.is_symlink() or target.resolve() == ledger:
        raise ValueError('scene output cannot replace a source or a symlink')
    digest = _hash(ledger)
    if digest != expected_ledger_sha256:
        raise ValueError('source ledger hash mismatch')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with closing(_read(target)) as existing:
            if existing.execute('PRAGMA application_id').fetchone()[0] != APP_ID:
                raise FileExistsError(target)
    fd, name = tempfile.mkstemp(dir=target.parent, prefix='.scenes-', suffix='.sqlite3')
    os.close(fd)
    temporary = Path(name)
    try:
        with closing(_read(ledger)) as src, closing(sqlite3.connect(temporary)) as db:
            db.execute('PRAGMA foreign_keys=ON')
            db.execute(f'PRAGMA application_id={APP_ID}')
            db.execute('PRAGMA user_version=1')
            db.executescript(SCHEMA)
            with db:
                _populate(src, db)
                report = _summary(db, digest)
                db.executemany('INSERT INTO metadata VALUES (?,?)', [
                    ('ledger_sha256', digest), ('summary', _json(report)),
                    ('construction', 'automated chronological grouping of audio-reviewed resident text'),
                    ('question_provenance', 'uncorroborated ASR proximity and original interviewer components'),
                    ('tag_provenance', 'legacy projection, search navigation only'),
                    ('edge_semantics', 'chronological adjacency only; shared topic, referent, and factual support unverified')])
            if db.execute('PRAGMA foreign_key_check').fetchall() or db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('invalid scene index')
        if _hash(ledger) != digest:
            raise ValueError('source ledger hash changed during scene build')
        os.replace(temporary, target)
        return report
    finally:
        temporary.unlink(missing_ok=True)


class SceneStore:
    """Eager, read-only scene lookup indexed by resident evidence ID."""

    def __init__(self, path=DEFAULT_SCENES, ledger=DEFAULT_LEDGER):
        self.path = Path(path).resolve()
        with closing(_read(path)) as db:
            if db.execute('PRAGMA application_id').fetchone()[0] != APP_ID:
                raise ValueError('unknown scene index')
            metadata = dict(db.execute('SELECT key,value FROM metadata'))
            if _hash(ledger) != metadata['ledger_sha256']:
                raise ValueError('scene/source ledger hash mismatch')
            self.summary = json.loads(metadata['summary'])
            members = defaultdict(list)
            questions = defaultdict(list)
            self.by_row = {}
            for sid, eid in db.execute('SELECT scene_id,evidence_id FROM member ORDER BY scene_id,position'):
                members[sid].append(eid)
                self.by_row[eid] = sid
            for sid, eid in db.execute('SELECT scene_id,evidence_id FROM scene_question_component ORDER BY scene_id,position'):
                questions[sid].append(eid)
            self.scenes = {}
            for row in db.execute('SELECT * FROM scene ORDER BY source_id,start_sample,id'):
                values = dict(row)
                ident = values['id']
                values.pop('question_origin_id')
                self.scenes[ident] = Scene(**values, row_ids=tuple(members[ident]), question_ids=tuple(questions[ident]))
            self._neighbors = defaultdict(dict)
            for a, b, relation in db.execute('SELECT earlier_id,later_id,relation FROM continuity ORDER BY earlier_id'):
                self._neighbors[a][b] = relation
                self._neighbors[b][a] = relation
            self.by_alias = {alias: self.by_row[eid] for alias, eid in db.execute('SELECT evidence_id,original_id FROM evidence_alias')}

    def neighbors(self, scene_id):
        return tuple(self._neighbors.get(scene_id, ()))

    def neighbor_relations(self, scene_id):
        """Temporal adjacency only. It does not establish shared topic or factual support."""
        return dict(self._neighbors.get(scene_id, {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, default=DEFAULT_LEDGER)
    parser.add_argument('--target', type=Path, default=DEFAULT_SCENES)
    args = parser.parse_args()
    print(json.dumps(build_scenes(args.ledger, args.target), ensure_ascii=False, indent=2))
