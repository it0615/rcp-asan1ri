import json

import pytest

from tools.asan_ontology import chat as base
from tools.asan_visitor.chat import CURRENT, PRESENTATION, VisitorWriter
from tools.asan_visitor.source_request import SourceRequest

# Refs: 1 regular interview, 2 selected oral scene, 3 tied-able document, 4 unnamed document,
# 5 regular public record.
FAMILIES = {1: 'project_interview', 2: 'project_interview', 3: 'public_record', 4: 'public_record', 5: 'public_record'}
SCENE_TEXT = '이 길이 시장 기능을 했었고'
SCENE_ID = 'SEG-SCENE'
OTHER_ID = 'SEG-OTHER'


class Backend:
    def generate_json(self, messages, schema, max_tokens):
        if schema is PRESENTATION:
            out = {'request': 'text', 'map': 'none', 'photo': 0}
        else:
            out = {'action': 'answer', 'claims': [], 'missing': '', 'clarification': ''}
        return json.dumps(out, ensure_ascii=False), 'stop'


def group(ref, oral=False):
    metadata = ({'role': 'resident', 'use': 'reviewed_resident', 'kind': 'audio'} if oral else
                {'role': 'document', 'use': 'source_document', 'kind': 'public_catalog'})
    return {'metadata': {**metadata, 'source': f'source{ref}', 'speaker': 'speaker' if oral else None, 'title': '기록'},
            'spans': [{'text': f'본문{ref}', 'ref': ref, 'label': '구간'}]}


def run_writer(monkeypatch, switches, previous=(), scope=None, question='거기 주소가 뭐야?', scene=2,
               scene_text=SCENE_TEXT, names=None, sources=None, episodes=None, sent=None):
    if switches:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', switches)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    data = {'question': question, 'recent_dialogue': [], 'oral_episodes': episodes or [],
            'sources': sources or [group(1, True), group(2, True), group(3), group(4), group(5)]}
    scene_refs = [[] for _ in range(5)]
    scene_refs[scene-1] = [2]
    scene_ids = [set() for _ in range(5)]
    scene_ids[scene-1] = {SCENE_ID}
    scene_texts = ['' for _ in range(5)]
    scene_texts[scene-1] = scene_text
    state = {'photos': [], 'media': [], 'regular_refs': 5, 'scene_refs': scene_refs, 'scene_ids': scene_ids,
             'scene_texts': scene_texts, 'document_refs': [3, 4],
             'document_names': names if names is not None else {3: ['여민루'], 4: []},
             'previous_turns': list(previous), 'photo_refs': {}, 'families': dict(FAMILIES),
             'scope': scope or SourceRequest((), (), '주소', scene)}
    token = CURRENT.set(state)
    try:
        backend = Backend()
        if sent is not None:
            inner = backend.generate_json
            def record(messages, schema, max_tokens):
                sent.append(messages)
                return inner(messages, schema, max_tokens)
            backend.generate_json = record
        VisitorWriter(backend).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    return state['writer_refs']


SCENE_CITED = [{'citations': [{'id': SCENE_ID}]}]
OTHER_CITED = [{'citations': [{'id': OTHER_ID}]}]


def test_off_keeps_scene_and_documents(monkeypatch):
    assert run_writer(monkeypatch, '') == [2, 3, 4]


def test_followup_only_first_question_keeps_regular_refs(monkeypatch):
    assert run_writer(monkeypatch, 'scene_followup_only') == [1, 2, 3, 4, 5]
    assert run_writer(monkeypatch, 'scene_followup_only', previous=OTHER_CITED) == [1, 2, 3, 4, 5]


def test_followup_only_constrained_keeps_same_family_regular_refs(monkeypatch):
    scope = SourceRequest(('project_interview',), (), '주소', 2)
    assert run_writer(monkeypatch, '', scope=scope) == [2]
    assert run_writer(monkeypatch, 'scene_followup_only', scope=scope) == [1, 2]


def test_followup_only_on_real_followup_behaves_as_before(monkeypatch):
    scope = SourceRequest(('project_interview',), (), '주소', 2)
    assert run_writer(monkeypatch, 'scene_followup_only', previous=SCENE_CITED) == [2, 3, 4]
    assert run_writer(monkeypatch, 'scene_followup_only', previous=SCENE_CITED, scope=scope) == [2]


def test_tied_documents_scene_without_facility_name(monkeypatch):
    assert run_writer(monkeypatch, 'scene_tied_documents', previous=SCENE_CITED) == [2]


def test_tied_documents_question_names_facility(monkeypatch):
    refs = run_writer(monkeypatch, 'scene_tied_documents', previous=SCENE_CITED, question='여민루 주소가 뭐야?')
    assert refs == [2, 3]


def test_followup_after_empty_turn_ties_facility_with_different_spacing(monkeypatch):
    refs = run_writer(monkeypatch, 'scene_tied_documents', previous=[*SCENE_CITED, {'citations': []}],
                      question='아산 1리 마을회관 주소가 뭐야?', names={3: ['아산1리마을회관'], 4: []})
    assert refs == [2, 3]


def test_tied_documents_scene_text_names_facility(monkeypatch):
    refs = run_writer(monkeypatch, 'scene_tied_documents', previous=SCENE_CITED, scene_text='여민루 기둥을 타고')
    assert refs == [2, 3]


def test_tied_documents_leave_constrained_branch_alone(monkeypatch):
    scope = SourceRequest(('project_interview',), (), '주소', 2)
    assert run_writer(monkeypatch, 'scene_tied_documents', previous=SCENE_CITED, scope=scope) == [2]


def test_followup_only_wins_when_both_on_and_not_followup(monkeypatch):
    assert run_writer(monkeypatch, 'scene_followup_only,scene_tied_documents') == [1, 2, 3, 4, 5]
    assert run_writer(monkeypatch, 'scene_followup_only,scene_tied_documents', previous=SCENE_CITED) == [2]


def _run_snapshot(monkeypatch, snapshot, env, previous, question):
    if env:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', env)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    data = {'question': question, 'recent_dialogue': [], 'oral_episodes': [],
            'sources': [group(1, True), group(2, True), group(3), group(4), group(5)]}
    scene_refs = [[] for _ in range(5)]
    scene_refs[1] = [2]
    scene_ids = [set() for _ in range(5)]
    scene_ids[1] = {SCENE_ID}
    scene_texts = ['' for _ in range(5)]
    scene_texts[1] = SCENE_TEXT
    state = {'photos': [], 'media': [], 'regular_refs': 5, 'scene_refs': scene_refs, 'scene_ids': scene_ids,
             'scene_texts': scene_texts, 'document_refs': [3, 4], 'document_names': {3: ['여민루'], 4: []},
             'previous_turns': list(previous), 'photo_refs': {}, 'families': dict(FAMILIES),
             'scope': SourceRequest((), (), '주소', 2), 'switches': snapshot}
    token = CURRENT.set(state)
    try:
        VisitorWriter(Backend()).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    return state['writer_refs']


THREE = ['narrator_release', 'scene_followup_only', 'scene_tied_documents']


def test_three_switches_together_through_snapshot(monkeypatch):
    # First question with a scene: regular refs stay citable, nothing is pinned or tied.
    first = _run_snapshot(monkeypatch, THREE, '', (), '거기 주소가 뭐야?')
    assert first == [1, 2, 3, 4, 5]
    assert 4 in first and 1 in first
    # Follow-up: scene pin applies and the untied document drops out.
    assert _run_snapshot(monkeypatch, THREE, '', SCENE_CITED, '거기 주소가 뭐야?') == [2]
    assert _run_snapshot(monkeypatch, THREE, '', SCENE_CITED, '여민루 주소가 뭐야?') == [2, 3]


def test_snapshot_wins_over_live_environment(monkeypatch):
    # env says all on, snapshot says off: behaves as off.
    assert _run_snapshot(monkeypatch, [], ','.join(THREE), SCENE_CITED, '거기 주소가 뭐야?') == [2, 3, 4]
    # env says off, snapshot says on: behaves as on.
    assert _run_snapshot(monkeypatch, THREE, '', SCENE_CITED, '거기 주소가 뭐야?') == [2]


@pytest.mark.parametrize('switches', ['', 'scene_followup_only', 'scene_tied_documents',
                                      'scene_followup_only,scene_tied_documents'])
def test_delegated_story_branch_unchanged(monkeypatch, switches):
    scope = SourceRequest((), (), '경험', 2, 'recollection', True)
    assert run_writer(monkeypatch, switches, scope=scope) == [2]


@pytest.mark.parametrize('switches', ['', 'scene_followup_only', 'scene_tied_documents',
                                      'scene_followup_only,scene_tied_documents'])
def test_book_scene_branch_unchanged(monkeypatch, switches):
    assert run_writer(monkeypatch, switches, scene=5) == [1, 2, 3, 4, 5]


def row(ident, start, text='', kind='audio'):
    return {'id': ident, 'start': start, 'end': start + 5, 'text': text, 'kind': kind,
            'evidence_id': 'ev-' + ident, 'revision_id': 'rev'}


def test_writer_packet_records_document_names_and_scene_fields():
    from types import SimpleNamespace
    from tools.asan_visitor.chat import VisitorReferences
    doc_a = row('DOC-A', 0, kind='public_catalog')
    other = row('OTHER', 0, kind='audio')
    doc_b = row('DOC-B', 0, kind='public_catalog')
    facility = {**row('postal:1', 0, kind='public_catalog')}
    regular = row('REG', 0)
    scene0 = [row('S0A', 0, '첫째 발화'), row('S0B', 10, '둘째 발화')]
    scene1 = [row('S1A', 0, '셋째 발화')]
    refs = object.__new__(VisitorReferences)
    refs.engine = SimpleNamespace(writer_packet=lambda rows: ([regular], {}))
    refs.catalog = {'DOC-A': {'place': '여민루', 'place_aliases': ['관아 문']}, 'DOC-B': {}}
    refs.scenes = [scene0, scene1]
    refs.facilities = {'postal:1': {'receipt': {'header': ['시군구용건물명', '다량배달처명'],
                                                'row': ['아산1리마을회관', '']}}}
    refs.catalog['postal:1'] = {'url': 'https://example.test'}
    refs.source_family = lambda r: 'x'
    turn = {'supplements': [doc_a, other, doc_b, facility], 'photos': [], 'previous_turns': []}
    token = CURRENT.set(turn)
    try:
        final, _ = refs.writer_packet([])
    finally:
        CURRENT.reset(token)
    ref_a = final.index(doc_a) + 1
    ref_b = final.index(doc_b) + 1
    ref_f = final.index(facility) + 1
    assert turn['document_refs'] == [ref_a, ref_b, ref_f] and ref_b - ref_a == 2
    assert turn['document_names'] == {ref_a: ['여민루', '관아 문'], ref_b: [], ref_f: ['아산1리마을회관']}
    assert turn['scene_ids'] == [{'S0A', 'S0B'}, {'S1A'}]
    assert all(r['text'] in turn['scene_texts'][0] for r in scene0)
    assert turn['scene_texts'][1] == '셋째 발화'
