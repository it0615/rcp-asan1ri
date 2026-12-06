import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.asan_ontology import chat as base
from tools.asan_visitor import first_visit, switches
from tools.asan_visitor.chat import CURRENT, VisitorGuide, VisitorReferences, VisitorWriter
from tools.asan_visitor.source_request import SourceRequest
from tools.asan_visitor.test_scene_scope import Backend, FAMILIES, SCENE_ID, SCENE_TEXT, group

ALL = 'quick_replies,story_variety,elaborate_previous,plain_wording'


class Inner:
    """The part of FollowupChat the visitor layer touches: ask, _resolve, retriever, generator."""

    def __init__(self, answer='a', mode='answer', items=None, hook=None):
        self.retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}, scenes=[
            [{'id': 'EV-1'}], [{'id': SCENE_ID}, {'id': 'SEG-S2'}]]))
        self.generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))
        self.calls = []
        self.planned = []
        self.answer, self.mode, self.items, self.hook = answer, mode, items or [], hook

    def _resolve(self, question, turns):
        self.planned.append(question)
        return question, [], False, ''

    def ask(self, question, session=None, *, persona=None, graph=True):
        turn = CURRENT.get()
        session = {} if session is None else session
        turns = session.get('turns', []) if session.get('persona') == persona else []
        self.resolved = self._resolve(question.strip(), turns)
        self.calls.append(question)
        turn['scope'] = SimpleNamespace(describe=lambda: {})
        if self.hook:
            self.hook(turn)
        session.update(persona=persona, turns=[*turns[-7:], {'question': question.strip(), 'answer': self.answer,
                                                           'citations': [{'id': 'EV-1'}]}])
        return {'persona': persona, 'mode': self.mode, 'answer': self.answer, 'items': copy.deepcopy(self.items),
                'retrieval_trace': {'packet_ids': ['p'] * 10}}


def env(monkeypatch, value):
    if value:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', value)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)


# --- quick_replies ---------------------------------------------------------------------------

def test_quick_reply_makes_no_inner_call_and_has_conversation_shape(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    session = {}
    result = VisitorGuide(inner).ask('안녕', session, persona='다온')
    assert inner.calls == [] and inner.planned == []
    assert result['persona'] == '다온' and result['mode'] == 'conversation'
    assert result['items'] == [] and result['media'] == []
    trace = result['retrieval_trace']
    assert trace['quick_reply'] == 'greeting' and trace['switches'] == ['quick_replies']
    assert trace['followup_run']['generator_calls'] == []
    assert session['turns'] == [{'question': '안녕', 'answer': result['answer'], 'citations': []}]
    assert session['persona'] == '다온' and set(session) == {'persona', 'turns', 'quick'}
    json.dumps(result)


def test_quick_reply_same_keys_as_normal_turn(monkeypatch):
    env(monkeypatch, 'quick_replies')
    normal = VisitorGuide(Inner()).ask('여민루가 뭐야?', {}, persona='아루')
    quick = VisitorGuide(Inner()).ask('뭐 물어보면 돼?', {}, persona='아루')
    assert set(normal) == set(quick)
    assert set(normal['retrieval_trace']) <= set(quick['retrieval_trace']) | {'source_request'}


def test_quick_reply_appends_to_history_with_cap_and_keeps_followups_working(monkeypatch):
    env(monkeypatch, 'quick_replies')
    guide = VisitorGuide(Inner())
    session = {'persona': '아루', 'turns': [{'question': f'q{i}', 'answer': 'a', 'citations': []} for i in range(8)]}
    guide.ask('ㅎㅇ', session, persona='아루')
    assert len(session['turns']) == 8
    assert session['turns'][0]['question'] == 'q1' and session['turns'][-1]['question'] == 'ㅎㅇ'
    inner = guide.guide
    guide.ask('여민루가 뭐야?', session, persona='아루')
    assert inner.calls == ['여민루가 뭐야?']
    assert [t['question'] for t in session['turns']][-2:] == ['ㅎㅇ', '여민루가 뭐야?']


def test_quick_reply_persona_switch_starts_new_history(monkeypatch):
    env(monkeypatch, 'quick_replies')
    session = {'persona': '아루', 'turns': [{'question': 'x', 'answer': 'y', 'citations': []}]}
    result = VisitorGuide(Inner()).ask('안녕', session, persona='다온')
    assert result['persona'] == '다온' and [t['question'] for t in session['turns']] == ['안녕']
    assert session['persona'] == '다온'


def test_quick_reply_without_session_and_with_default_persona(monkeypatch):
    env(monkeypatch, 'quick_replies')
    result = VisitorGuide(Inner()).ask('너 누구야?')
    assert result['persona'] == '아루' and 'AI' in result['answer']


@pytest.mark.parametrize('question', ['안녕, 여민루가 뭐야?', '날씨가 좋으면 어디 가면 좋아?', '누구야 그 말 한 사람이?', '여민루가 뭐야?'])
def test_non_quick_goes_to_the_normal_pipeline(monkeypatch, question):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    result = VisitorGuide(inner).ask(question, {}, persona='아루')
    assert inner.calls == [question] and result['mode'] == 'answer'
    assert 'quick_reply' not in result['retrieval_trace']


def test_quick_reply_off_goes_to_the_normal_pipeline(monkeypatch):
    env(monkeypatch, '')
    inner = Inner()
    result = VisitorGuide(inner).ask('안녕', {}, persona='아루')
    assert inner.calls == ['안녕'] and 'quick_reply' not in result['retrieval_trace']


def test_quick_reply_bad_arguments_fall_through(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    VisitorGuide(inner).ask('안녕', {}, persona='아루', graph='yes')
    assert inner.calls == ['안녕']
    with pytest.raises(ValueError):
        VisitorGuide(inner).ask('안녕', {}, persona='없는사람')


def test_quick_reply_through_the_serving_layer(monkeypatch):
    pytest.importorskip('fastapi')
    from tools.asan_ontology.serve import Conversations, Turn
    from tools.asan_visitor.visitor_api import visitor_response
    env(monkeypatch, 'quick_replies')
    dialogue = Conversations(VisitorGuide(Inner()))
    first = dialogue.ask(Turn(question='안녕', persona='아루'))
    assert first['session_id'] and first['mode'] == 'conversation'
    assert visitor_response(first)['answer'] == first['answer']
    for item in first['items']:
        for _ in item['quotes']:
            pytest.fail('quick replies have no quotes')
    second = dialogue.ask(Turn(question='여민루가 뭐야?', persona='아루', session_id=first['session_id']))
    assert second['session_id'] == first['session_id']
    assert [t['question'] for t in dialogue.sessions[first['session_id']]['turns']] == ['안녕', '여민루가 뭐야?']


# --- elaborate_previous ----------------------------------------------------------------------

PREV = [{'question': '옛날엔 어땠어?', 'answer': '시장이었어요.', 'citations': [{'id': 'EV-1'}]}]


def test_elaboration_resolves_against_previous_turn_without_planner(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = Inner()
    session = {'persona': '아루', 'turns': copy.deepcopy(PREV)}
    result = VisitorGuide(inner).ask('더 자세히 알려줘', session, persona='아루')
    query, selected, context, diagnostic = inner.resolved
    assert (query, context, diagnostic) == ('옛날엔 어땠어?', True, '')
    assert selected and selected[0]['question'] == '옛날엔 어땠어?'
    assert inner.planned == []
    assert result['retrieval_trace']['elaborate_previous'] == {'turn': 1, 'query': '옛날엔 어땠어?', 'planner_skipped': True}
    assert result['retrieval_trace']['elaborate_excluded'] == {'prior_ids': ['EV-1'], 'scene': 1}
    assert '_resolve' not in inner.__dict__


@pytest.mark.parametrize('question', ['더 자세히 알려줘 향교에 대해', '다른 얘기 말고 아까 그 길 얘기 계속해줘', '여민루가 뭐야?'])
def test_elaboration_leaves_other_questions_to_the_planner(monkeypatch, question):
    env(monkeypatch, 'elaborate_previous')
    inner = Inner()
    result = VisitorGuide(inner).ask(question, {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert inner.planned == [question] and 'elaborate_previous' not in result['retrieval_trace']


def test_elaboration_without_previous_turn_or_when_off(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = Inner()
    VisitorGuide(inner).ask('더 자세히 알려줘', {}, persona='아루')
    assert inner.planned == ['더 자세히 알려줘']
    env(monkeypatch, '')
    inner = Inner()
    VisitorGuide(inner).ask('더 자세히 알려줘', {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert inner.planned == ['더 자세히 알려줘']


def test_elaboration_override_is_removed_when_ask_fails(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = Inner(hook=lambda turn: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(RuntimeError):
        VisitorGuide(inner).ask('계속', {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert '_resolve' not in inner.__dict__


def fake_references(scenes_rows, kwargs_seen):
    refs = object.__new__(VisitorReferences)

    def search_resolved(original, topic, **kwargs):
        kwargs_seen.append(kwargs)
        return [{'id': 'EV-1'}, {'id': 'EV-2'}, {'id': 'EV-3'}], {}

    refs.engine = SimpleNamespace(search_resolved=search_resolved,
                                  encoder=SimpleNamespace(encode_query=lambda text: np.zeros(2)))
    refs.vectors, refs.rows, refs.scenes = np.zeros((0, 2)), [], scenes_rows
    refs.catalog, refs.facilities = {}, {}
    return refs


def run_search(monkeypatch, turn, kwargs=None, scope=None):
    from tools.asan_visitor import chat
    monkeypatch.setattr(chat.source_request, 'resolve', lambda *a: scope or SourceRequest((), (), '주제', 0))
    monkeypatch.setattr(chat.previous_quote, 'select', lambda *a: None)
    seen = []
    refs = fake_references([[{'id': 'EV-1'}], [{'id': 'EV-9'}]], seen)
    token = CURRENT.set(turn)
    try:
        rows, trace = refs.search_resolved('q', 'q', **(kwargs or {'history': ['h'], 'context': True, 'limit': 8, 'graph': True}))
    finally:
        CURRENT.reset(token)
    return rows, seen, turn


def base_turn(on, **extra):
    return {'switches': on, 'planner': None, 'history': [], 'previous_turns': [], **extra}


def test_elaboration_pins_the_scene_the_previous_answer_cited(monkeypatch):
    previous = [{'question': 'x', 'answer': 'y', 'citations': [{'id': 'EV-9'}]}]
    turn = base_turn(['elaborate_previous'], previous_turns=previous, elaborate={'turn': 1, 'query': 'x'},
                     elaborate_applied=True)
    _, _, turn = run_search(monkeypatch, turn)
    assert turn['scope'].scene == 2
    declined = base_turn(['elaborate_previous'], previous_turns=previous, elaborate={'turn': 1, 'query': 'x'})
    assert run_search(monkeypatch, declined)[2]['scope'].scene == 0
    turn = base_turn([], previous_turns=previous, elaborate={'turn': 1, 'query': 'x'}, elaborate_applied=True)
    assert run_search(monkeypatch, turn)[2]['scope'].scene == 0


# --- story_variety ---------------------------------------------------------------------------

def test_story_variety_drops_told_rows_and_widens_retrieval(monkeypatch):
    turn = base_turn(['story_variety'], story_prior_ids={'EV-1'}, story_excluded={'prior_ids': ['EV-1']})
    rows, seen, turn = run_search(monkeypatch, turn)
    assert [r['id'] for r in rows] == ['EV-2', 'EV-3']
    assert seen[0]['history'] == () and seen[0]['context'] is False and seen[0]['limit'] == 32
    assert turn['story_excluded']['dropped_rows'] == ['EV-1']


def test_story_variety_off_leaves_retrieval_alone(monkeypatch):
    turn = base_turn([], story_prior_ids={'EV-1'})
    rows, seen, _ = run_search(monkeypatch, turn)
    assert len(rows) == 3 and seen[0] == {'history': ['h'], 'context': True, 'limit': 8, 'graph': True}


def story_run(on, prior, sources=None, episodes=None, sent=None, scene=0):
    data = {'question': '다른 얘기도 해줘', 'recent_dialogue': [], 'oral_episodes': episodes or [],
            'sources': sources or [group(1, True), group(2, True), group(3), group(4), group(5)]}
    scene_refs = [[], [2], [], [], []]
    scene_ids = [set(), {SCENE_ID}, set(), set(), set()]
    origins = {1: ('EV1', 'r', 0), 2: (SCENE_ID, 'r', 0), 3: ('EV3', 'r', 0), 4: ('EV4', 'r', 0), 5: ('EV5', 'r', 0)}
    turn = {'photos': [], 'media': [], 'regular_refs': 5, 'scene_refs': scene_refs, 'scene_ids': scene_ids,
            'scene_texts': ['', SCENE_TEXT, '', '', ''], 'document_refs': [3, 4], 'document_names': {3: [], 4: []},
            'previous_turns': [], 'photo_refs': {}, 'families': dict(FAMILIES), 'span_origins': origins,
            'scope': SourceRequest((), (), '이야기', scene), 'switches': on, 'story_prior_ids': prior,
            'story_excluded': {'prior_ids': sorted(prior)}}
    backend = Backend()
    inner = backend.generate_json

    def record(messages, schema, max_tokens):
        if sent is not None:
            sent.append(messages)
        return inner(messages, schema, max_tokens)
    backend.generate_json = record
    token = CURRENT.set(turn)
    try:
        VisitorWriter(backend).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    return turn


def test_writer_excludes_told_evidence():
    turn = story_run(['story_variety'], {'EV1'})
    assert turn['writer_refs'] == [2, 3, 4, 5]
    assert turn['story_excluded']['writer_ids'] == ['EV1']


def test_writer_excludes_the_whole_oral_scene():
    turn = story_run(['story_variety'], {SCENE_ID}, scene=2)
    # The chosen scene was told: the regular packet (minus what was told) is used instead of giving up.
    assert turn['writer_refs'] == [1, 3, 4, 5] and 'exhausted' not in turn['story_excluded']
    assert story_run(['story_variety'], {SCENE_ID})['writer_refs'] == [1, 3, 4, 5]
    assert turn['story_excluded']['writer_ids'] == [SCENE_ID]


def test_writer_off_ignores_the_prior_ids():
    turn = story_run([], {'EV1', SCENE_ID}, scene=2)
    assert turn['writer_refs'] == [2, 3, 4]
    assert story_run([], {'EV1'})['writer_refs'] == [1, 2, 3, 4, 5]
    assert 'writer_ids' not in turn['story_excluded']


def test_writer_says_nothing_new_without_a_model_call_when_all_told():
    sent = []
    turn = story_run(['story_variety'], {'EV1', SCENE_ID, 'EV3', 'EV4', 'EV5'}, sent=sent)
    assert turn['story_excluded']['exhausted'] is True and turn['writer_refs'] == []
    assert sent == []


def test_writer_drops_episodes_that_carry_told_text():
    sent = []
    episodes = [{'parts': [{'ref': 1}], 'anchor_refs': [1]}, {'parts': [{'ref': 3}], 'anchor_refs': [3]}]
    story_run(['story_variety'], {'EV1'}, episodes=episodes, sent=sent)
    payload = json.loads(sent[0][1]['content'])
    assert [e['parts'][0]['ref'] for e in payload['oral_episodes']] == [3]


def test_ask_replaces_a_repeat_with_the_plain_no_new_story_answer(monkeypatch):
    env(monkeypatch, 'story_variety')

    def hook(turn):
        turn['story_excluded']['exhausted'] = True

    inner = Inner(answer='이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.', mode='uncertain', hook=hook)
    session = {'persona': '다온', 'turns': copy.deepcopy(PREV)}
    result = VisitorGuide(inner).ask('다른 얘기도 해줘', session, persona='다온')
    assert result['mode'] == 'uncertain' and '새 이야기' in result['answer'] and result['items'] == []
    assert session['turns'][-1]['answer'] == result['answer']
    assert result['retrieval_trace']['story_excluded']['prior_ids'] == ['EV-1']
    assert result['retrieval_trace']['story_excluded']['exhausted'] is True


def test_ask_story_request_needs_prior_citations_and_the_switch(monkeypatch):
    seen = {}
    env(monkeypatch, 'story_variety')
    VisitorGuide(Inner(hook=lambda t: seen.update(first=dict(t)))).ask('다른 얘기도 해줘', {}, persona='아루')
    assert 'story_prior_ids' not in seen['first']
    VisitorGuide(Inner(hook=lambda t: seen.update(second=dict(t)))).ask(
        '다른 얘기도 해줘', {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert seen['second']['story_prior_ids'] == {'EV-1'}
    VisitorGuide(Inner(hook=lambda t: seen.update(third=dict(t)))).ask(
        '다른 얘기 말고 아까 그 길 얘기 계속해줘', {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert 'story_prior_ids' not in seen['third']
    env(monkeypatch, '')
    VisitorGuide(Inner(hook=lambda t: seen.update(fourth=dict(t)))).ask(
        '다른 얘기도 해줘', {'persona': '아루', 'turns': copy.deepcopy(PREV)}, persona='아루')
    assert 'story_prior_ids' not in seen['fourth']


# --- plain_wording ---------------------------------------------------------------------------

LIMITED = ('방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요. '
           '‘오늘 날씨’에 관해서는 이 발췌에서 확인하기 어려워요.')


def test_plain_wording_changes_the_answer_and_the_stored_turn_only(monkeypatch):
    env(monkeypatch, 'plain_wording')
    items = [{'answer': '원문이에요.', 'quotes': [{'id': 'E', 'quote': '일부 설명은 원문 인용과 대조해 확인하기 어려워요.'}],
              'evidence_ids': ['E']}]
    session = {}
    result = VisitorGuide(Inner(answer=LIMITED, mode='uncertain', items=items)).ask('오늘 날씨 어때?', session, persona='아루')
    assert result['answer'].startswith('오늘 날씨에 대해서는 제가 가진 기록에서 찾지 못했어요.')
    assert result['items'] == items
    assert session['turns'][-1]['answer'] == result['answer']
    assert result['retrieval_trace']['plain_wording'] == {'before': LIMITED}


def test_plain_wording_off_is_byte_identical(monkeypatch):
    env(monkeypatch, '')
    session = {}
    result = VisitorGuide(Inner(answer=LIMITED, mode='uncertain')).ask('오늘 날씨 어때?', session, persona='아루')
    assert result['answer'] == LIMITED and session['turns'][-1]['answer'] == LIMITED
    assert 'plain_wording' not in result['retrieval_trace']


def test_plain_wording_leaves_clean_answers_without_a_trace_key(monkeypatch):
    env(monkeypatch, 'plain_wording')
    result = VisitorGuide(Inner(answer='여민루는 문루예요.')).ask('여민루가 뭐야?', {}, persona='아루')
    assert result['answer'] == '여민루는 문루예요.' and 'plain_wording' not in result['retrieval_trace']


def test_all_new_switches_known_and_default_off(monkeypatch):
    env(monkeypatch, ALL)
    assert set(switches.active()) == set(ALL.split(','))
    env(monkeypatch, '')
    assert not any(switches.enabled(name) for name in ALL.split(','))


def test_everything_off_matches_the_inner_result_exactly(monkeypatch):
    env(monkeypatch, '')
    inner = Inner(answer=LIMITED, mode='uncertain')
    session = {'persona': '아루', 'turns': copy.deepcopy(PREV)}
    result = VisitorGuide(inner).ask('더 자세히 알려줘', session, persona='아루')
    assert result['answer'] == LIMITED
    assert set(result['retrieval_trace']) == {'packet_ids', 'switches', 'source_request', 'writer_eligible',
                                              'rejected_out_of_packet_claims', 'presentation'}
    assert inner.planned == ['더 자세히 알려줘']


# --- review fixes -----------------------------------------------------------------------------

class Ranked(list):
    """Stands in for RankedSources: a list with extra attributes the follow-up retriever depends on."""

    def __init__(self, rows, supplement, trace, windows):
        super().__init__(rows)
        self.supplement, self.trace, self.windows = supplement, trace, windows


def test_story_filter_keeps_the_ranked_sources_container(monkeypatch):
    from tools.asan_visitor import chat
    monkeypatch.setattr(chat.source_request, 'resolve', lambda *a: SourceRequest((), (), '주제', 0))
    monkeypatch.setattr(chat.previous_quote, 'select', lambda *a: None)
    ranked = Ranked([{'id': 'EV-1'}, {'id': 'EV-2'}, {'id': 'EV-3'}], ['s'], {'t': 1}, ['w'])
    refs = fake_references([[{'id': 'EV-1'}]], [])
    refs.engine.search_resolved = lambda original, topic, **kw: (ranked, {})
    turn = base_turn(['story_variety'], story_prior_ids={'EV-1'}, story_excluded={'prior_ids': ['EV-1']})
    token = CURRENT.set(turn)
    try:
        rows, _ = refs.search_resolved('q', 'q', history=['h'], context=True, limit=8, graph=True)
    finally:
        CURRENT.reset(token)
    assert rows is ranked and type(rows) is Ranked
    assert (rows.supplement, rows.trace, rows.windows) == (['s'], {'t': 1}, ['w'])
    assert [r['id'] for r in rows] == ['EV-2', 'EV-3']


class WriterInner(Inner):
    """An inner chat whose answer step runs the real VisitorWriter over a canned packet."""

    def __init__(self, scene=0, scene_extra=False, episodes=None, **state):
        super().__init__(answer='이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.', mode='uncertain', hook=self._write)
        self.scene, self.scene_extra, self.state, self.sent = scene, scene_extra, state, []
        self.episodes = episodes or []

    def _write(self, turn):
        question = self.calls[-1]
        sources = [group(1, True), group(2, True), group(3), group(4), group(5)]
        scene_refs, scene_ids = [2], {SCENE_ID}
        origins = {1: ('EV1', 'r', 0), 2: (SCENE_ID, 'r', 0), 3: ('EV3', 'r', 0), 4: ('EV4', 'r', 0), 5: ('EV5', 'r', 0)}
        if self.scene_extra:
            sources.append(group(6, True))
            origins[6] = ('SEG-S2', 'r', 0)
            scene_refs, scene_ids = [2, 6], {SCENE_ID, 'SEG-S2'}
        refs = [[] for _ in range(5)]
        ids = [set() for _ in range(5)]
        refs[1], ids[1] = scene_refs, scene_ids
        turn.update(photos=[], regular_refs=5, scene_refs=refs, scene_ids=ids, scene_texts=['', SCENE_TEXT, '', '', ''],
                    document_refs=[3, 4], document_names={3: [], 4: []}, photo_refs={}, families={**FAMILIES, 6: 'project_interview'},
                    span_origins=origins, scope=SourceRequest((), (), '이야기', self.scene))
        data = {'question': question, 'recent_dialogue': [], 'oral_episodes': self.episodes, 'sources': sources}
        backend = Backend()
        inner = backend.generate_json

        def record(messages, schema, max_tokens):
            self.sent.append(messages)
            return inner(messages, schema, max_tokens)
        backend.generate_json = record
        VisitorWriter(backend).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
        self.writer_refs = turn['writer_refs']


def told(*ids):
    return [{'question': '재밌는 얘기 해줘', 'answer': 'a', 'citations': [{'id': i} for i in ids]}]


def test_story_fallback_when_the_chosen_scene_was_told_goes_through_ask(monkeypatch):
    env(monkeypatch, 'story_variety')
    inner = WriterInner(scene=2)
    result = VisitorGuide(inner).ask('다른 얘기도 해줘', {'persona': '다온', 'turns': told(SCENE_ID)}, persona='다온')
    assert inner.writer_refs == [1, 3, 4, 5]
    assert len(inner.sent) == 1
    assert 'exhausted' not in result['retrieval_trace']['story_excluded']
    assert '새 이야기' not in result['answer']


def test_story_exhausted_only_when_regular_packet_is_also_told(monkeypatch):
    env(monkeypatch, 'story_variety')
    inner = WriterInner(scene=2)
    result = VisitorGuide(inner).ask('다른 얘기도 해줘',
                                     {'persona': '다온', 'turns': told(SCENE_ID, 'EV1', 'EV3', 'EV4', 'EV5')}, persona='다온')
    assert inner.writer_refs == [] and inner.sent == []
    assert result['retrieval_trace']['story_excluded']['exhausted'] is True
    assert result['mode'] == 'uncertain' and '새 이야기' in result['answer']


def elaboration_session(*ids):
    return {'persona': '아루', 'turns': [{'question': '옛날엔 어땠어?', 'answer': 'a', 'citations': [{'id': i} for i in ids]}]}


def test_elaboration_prefers_uncited_passages_of_the_scene(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=2, scene_extra=True)
    result = VisitorGuide(inner).ask('더 자세히 알려줘', elaboration_session(SCENE_ID), persona='아루')
    assert inner.writer_refs == [3, 4, 6] and len(inner.sent) == 1
    excluded = result['retrieval_trace']['elaborate_excluded']
    assert excluded['prior_ids'] == [SCENE_ID] and excluded['writer_ids'] == [SCENE_ID]


def test_elaboration_with_nothing_new_in_the_scene_says_so_without_a_model_call(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=2, scene_extra=True)
    session = elaboration_session(SCENE_ID, 'SEG-S2')
    result = VisitorGuide(inner).ask('더 자세히 알려줘', session, persona='아루')
    assert inner.writer_refs == [] and inner.sent == []
    assert result['mode'] == 'uncertain' and result['items'] == []
    assert '여기까지만 남아 있어요' in result['answer'] and '‘다른 얘기 해줘’' in result['answer']
    assert session['turns'][-1]['answer'] == result['answer']
    assert result['retrieval_trace']['elaborate_excluded']['exhausted'] is True


def test_elaboration_after_a_document_answer_is_left_to_the_planner(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=0)
    result = VisitorGuide(inner).ask('좀 더 알려줘', elaboration_session('EV3'), persona='아루')
    assert inner.planned == ['좀 더 알려줘']
    assert inner.writer_refs == [1, 2, 3, 4, 5]
    assert 'elaborate_previous' not in result['retrieval_trace'] and 'elaborate_excluded' not in result['retrieval_trace']


def test_elaboration_chain_excludes_every_turn_about_the_scene(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=2, scene_extra=True)
    session = {'persona': '아루', 'turns': [
        {'question': '옛날엔 어땠어?', 'answer': 'a', 'citations': [{'id': SCENE_ID}]},
        {'question': '더 자세히 알려줘', 'answer': 'b', 'citations': [{'id': 'SEG-S2'}]}]}
    result = VisitorGuide(inner).ask('그 다음은?', session, persona='아루')
    assert result['retrieval_trace']['elaborate_excluded']['prior_ids'] == ['SEG-S2', SCENE_ID]
    assert inner.writer_refs == [] and inner.sent == []
    broken = {'persona': '아루', 'turns': [
        {'question': '옛날엔 어땠어?', 'answer': 'a', 'citations': [{'id': SCENE_ID}]},
        {'question': '그냥 질문', 'answer': 'b', 'citations': []},
        {'question': '다시 옛날 얘기', 'answer': 'c', 'citations': [{'id': 'SEG-S2'}]}]}
    inner = WriterInner(scene=2, scene_extra=True)
    VisitorGuide(inner).ask('그 다음은?', broken, persona='아루')
    assert inner.writer_refs == [2, 3, 4]


def test_exhausted_elaboration_keeps_the_told_scene_reachable(monkeypatch):
    env(monkeypatch, 'elaborate_previous,story_variety')
    inner = WriterInner(scene=2, scene_extra=True)
    session = {'persona': '다온', 'turns': [{'question': '옛날엔 어땠어?', 'answer': 'a', 'citations': [{'id': SCENE_ID}, {'id': 'SEG-S2'}]}]}
    result = VisitorGuide(inner).ask('더 자세히 알려줘', session, persona='다온')
    assert '여기까지만 남아 있어요' in result['answer'] and '대신' not in result['answer']
    assert session['turns'][-1]['citations'] == [{'id': SCENE_ID}, {'id': 'SEG-S2'}]
    seen = {}
    VisitorGuide(Inner(hook=lambda t: seen.update(dict(t)))).ask('다른 얘기 해줘', session, persona='다온')
    assert seen['story_prior_ids'] == {SCENE_ID, 'SEG-S2'}


def test_elaboration_flag_and_exclusion_absent_when_the_override_was_declined(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = Inner()
    inner.__dict__['_resolve'] = inner._resolve
    result = VisitorGuide(inner).ask('더 자세히 알려줘', elaboration_session('EV-1'), persona='아루')
    assert 'elaborate_previous' not in result['retrieval_trace'] and 'elaborate_excluded' not in result['retrieval_trace']
    assert inner.planned == ['더 자세히 알려줘']


def test_elaboration_off_never_excludes(monkeypatch):
    env(monkeypatch, '')
    inner = WriterInner(scene=2, scene_extra=True)
    VisitorGuide(inner).ask('더 자세히 알려줘', elaboration_session(SCENE_ID), persona='아루')
    assert inner.writer_refs == [2, 3, 4, 6]


@pytest.mark.parametrize('text', ['이름이 뭐야?', '몇 시야?', '며칠이야?', '날짜 알려줘', '어떻게 이용하면 돼?', '뭐 하면 돼?', '가짜야?', '사람이야?'])
def test_quick_reply_does_not_hijack_followups_mid_topic(monkeypatch, text):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    result = VisitorGuide(inner).ask(text, {'persona': '아루', 'turns': told('EV-1')}, persona='아루')
    assert inner.calls == [text] and 'quick_reply' not in result['retrieval_trace']
    quiet = Inner()
    assert VisitorGuide(quiet).ask(text, {}, persona='아루')['retrieval_trace'].get('quick_reply')
    uncited = {'persona': '아루', 'turns': [{'question': '안녕', 'answer': 'a', 'citations': []}]}
    assert VisitorGuide(Inner()).ask(text, uncited, persona='아루')['retrieval_trace'].get('quick_reply')


@pytest.mark.parametrize('text', ['너 누구야', '너 AI야?', '오늘 날씨 어때?', '지금 몇 시야?', '안녕'])
def test_anchored_quick_reply_fires_mid_topic(monkeypatch, text):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    result = VisitorGuide(inner).ask(text, {'persona': '아루', 'turns': told('EV-1')}, persona='아루')
    assert inner.calls == [] and result['retrieval_trace']['quick_reply']


def test_bare_another_needs_a_story_before_it(monkeypatch):
    env(monkeypatch, 'story_variety')
    seen = {}
    place = [{'question': '카페 있어?', 'answer': 'a', 'citations': [{'id': 'EV-1'}]}]
    VisitorGuide(Inner(hook=lambda t: seen.update(a=dict(t)))).ask('다른 건 없어?', {'persona': '아루', 'turns': place}, persona='아루')
    assert 'story_prior_ids' not in seen['a']
    VisitorGuide(Inner(hook=lambda t: seen.update(b=dict(t)))).ask('다른 건 없어?', {'persona': '아루', 'turns': told('EV-1')}, persona='아루')
    assert seen['b']['story_prior_ids'] == {'EV-1'}


def test_quick_turn_matches_a_real_conversation_turn_through_the_real_chain(monkeypatch):
    from tools.asan_ontology_followup.chat import FollowupChat

    class Gen:
        backend = 'fake'

        def generate_json(self, messages, schema, max_tokens):
            out = ({'query': 'q', 'context': False, 'turns': []} if schema is base._PLAN else
                   {'action': 'introduce', 'claims': [], 'missing': '', 'clarification': ''})
            return json.dumps(out), 'stop'

    def search_resolved(original, resolved, **options):
        CURRENT.get()['scope'] = SourceRequest((), (), '', 0)
        return [], {'channels': []}

    engine = SimpleNamespace(search_resolved=search_resolved, writer_packet=lambda rows: ([], {'episodes': []}),
                             facilities={}, db=None, resolve=None)
    chat = FollowupChat(engine, Gen(), None, {'search_code_sha256': 'x'})
    env(monkeypatch, 'quick_replies')
    guide = VisitorGuide(chat)
    normal_session, quick_session = {}, {}
    normal = guide.ask('여민루가 뭐야?', normal_session, persona='아루')
    quick = guide.ask('안녕', quick_session, persona='아루')
    assert normal['mode'] == quick['mode'] == 'conversation'
    assert set(normal) == set(quick)
    # a quick reply keeps a marker (and, when it offers something, the offer) beside the turns
    assert set(quick_session) - set(normal_session) == {'quick'} and set(normal_session) <= set(quick_session)
    assert set(normal_session['turns'][0]) == {'question', 'answer', 'citations', 'source_request'}
    assert set(quick_session['turns'][0]) == {'question', 'answer', 'citations'}
    missing = set(normal['retrieval_trace']) - set(quick['retrieval_trace'])
    # Deliberately absent from a quick turn: everything that describes retrieval or the follow-up wire capture.
    assert missing == QUICK_LACKS, sorted(missing)
    assert set(quick['retrieval_trace']) - set(normal['retrieval_trace']) == {'quick_reply'}


QUICK_LACKS = {'candidate_retrieval_request_sha256', 'candidate_seed_search_seconds', 'candidate_sha256', 'channels',
               'graph_requested', 'history_questions', 'oral_episodes', 'packet_intervals', 'query', 'recent_dialogue_sha256',
               'recent_dialogue_turns', 'request_question', 'source_request'}


# --- fix round 2: quick classes and plain wording through ask ---------------------------------

def test_closing_mood_whatis_quick_replies_through_ask(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    for text, kind in [('고마워', 'closing'), ('심심해', 'mood'), ('QR 찍고 들어왔는데 이게 뭐야?', 'whatis')]:
        result = VisitorGuide(inner).ask(text, {}, persona='다온')
        assert result['retrieval_trace']['quick_reply'] == kind and result['mode'] == 'conversation'
    assert inner.calls == []


def test_thanks_mid_topic_but_bare_yes_is_left_alone(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    session = {'persona': '아루', 'turns': told('EV-1')}
    assert VisitorGuide(inner).ask('고마워', session, persona='아루')['retrieval_trace']['quick_reply'] == 'closing'
    assert inner.calls == []
    VisitorGuide(inner).ask('네', {'persona': '아루', 'turns': told('EV-1')}, persona='아루')
    assert inner.calls == ['네']


def test_bare_yes_after_a_clarifying_question_goes_to_the_pipeline(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    session = {'persona': '아루', 'turns': [{'question': '그곳', 'answer': '어느 장소를 말씀하시는 걸까요?', 'citations': []}]}
    VisitorGuide(inner).ask('네', session, persona='아루')
    assert inner.calls == ['네']
    fresh = Inner()
    assert VisitorGuide(fresh).ask('네', {}, persona='아루')['retrieval_trace']['quick_reply'] == 'closing'


def test_plain_wording_suggestion_uses_the_session_history(monkeypatch):
    env(monkeypatch, 'plain_wording')
    limit = '이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.'
    session = {'persona': '아루', 'turns': [{'question': '가볼 만한 곳 추천해줘', 'answer': 'a', 'citations': []}]}
    result = VisitorGuide(Inner(answer=limit, mode='uncertain')).ask('특산물은?', session, persona='아루')
    assert '가볼 만한 곳 추천해줘' not in result['answer'] and '답해 드릴 수 있어요' in result['answer']


# --- fix round 3 -----------------------------------------------------------------------------

def test_offer_is_stored_beside_the_turns_not_in_them(monkeypatch):
    env(monkeypatch, 'quick_replies')
    session = {}
    result = VisitorGuide(Inner()).ask('심심해', session, persona='다온')
    assert session['offer'] == {'question': '재밌는 얘기 해줘', 'answer': result['answer'], 'n': 1}
    assert set(session['turns'][0]) == {'question', 'answer', 'citations'}
    VisitorGuide(Inner()).ask('고마워', session, persona='다온')
    assert 'offer' not in session


@pytest.mark.parametrize('yes', ['응', '네', '좋아', '그래', '해줘'])
def test_bare_yes_accepts_the_offer_and_goes_through_the_pipeline(monkeypatch, yes):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask('심심해', session, persona='다온')
    result = guide.ask(yes, session, persona='다온')
    assert inner.calls == ['재밌는 얘기 해줘']
    assert result['retrieval_trace']['accepted_offer'] == {'literal': yes, 'question': '재밌는 얘기 해줘'}
    assert 'quick_reply' not in result['retrieval_trace']
    assert session['turns'][-1]['question'] == '재밌는 얘기 해줘'


def test_acceptance_for_aru_uses_the_place_question(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask('심심해', session, persona='아루')
    guide.ask('응', session, persona='아루')
    assert inner.calls == ['가볼 만한 곳 추천해줘']


def test_offer_expires_after_another_turn_and_other_answers_are_not_rewritten(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask('심심해', session, persona='다온')
    guide.ask('여민루가 뭐야?', session, persona='다온')
    result = guide.ask('응', session, persona='다온')
    assert inner.calls == ['여민루가 뭐야?', '응'] and 'accepted_offer' not in result['retrieval_trace']
    session = {}
    guide.ask('심심해', session, persona='다온')
    guide.ask('여민루가 뭐야?', session, persona='다온')
    guide.ask('알겠어', session, persona='다온')
    assert inner.calls[-1] == '알겠어'


def test_acknowledgement_after_any_question_mark_is_not_closing(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner(answer='여민루예요. 더 알려드릴까요? 필요하면 말해 주세요.')
    guide = VisitorGuide(inner)
    session = {'persona': '아루', 'turns': [{'question': 'x', 'answer': '더 알려드릴까요? 필요하면 말해 주세요.', 'citations': []}]}
    guide.ask('알겠어', session, persona='아루')
    assert inner.calls == ['알겠어']


def test_whatis_only_opens_a_session(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    photo = {'persona': '아루', 'turns': [{'question': '사진 있어?', 'answer': '현장 사진입니다.', 'citations': []}]}
    guide.ask('이게 뭐야?', photo, persona='아루')
    assert inner.calls == ['이게 뭐야?']
    photo = {'persona': '아루', 'turns': [{'question': '사진 있어?', 'answer': '현장 사진입니다.', 'citations': []}]}
    assert guide.ask('이 사이트 뭐야', photo, persona='아루')['retrieval_trace']['quick_reply'] == 'whatis'
    assert guide.ask('이게 뭐야?', {}, persona='아루')['retrieval_trace']['quick_reply'] == 'whatis'


# --- fix round 4 -----------------------------------------------------------------------------

@pytest.mark.parametrize('first', ['안녕', '뭐 물어보면 돼?', 'QR 찍고 들어왔는데 이게 뭐야?'])
@pytest.mark.parametrize('ack', ['알겠어', '응', '네', 'ok'])
def test_after_an_examples_reply_a_bare_acknowledgement_closes(monkeypatch, first, ack):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask(first, session, persona='다온')
    assert 'offer' not in session
    result = guide.ask(ack, session, persona='다온')
    assert inner.calls == [] and result['retrieval_trace']['quick_reply'] == 'closing'
    assert 'accepted_offer' not in result['retrieval_trace']


@pytest.mark.parametrize('text', ['네?', '어?', '그래?'])
def test_acknowledgement_with_a_question_mark_goes_to_the_pipeline(monkeypatch, text):
    env(monkeypatch, 'quick_replies')
    for first in ('안녕', '심심해'):
        inner = Inner()
        guide = VisitorGuide(inner)
        session = {}
        guide.ask(first, session, persona='다온')
        guide.ask(text, session, persona='다온')
        assert inner.calls == [text]
    inner = Inner()
    VisitorGuide(inner).ask(text, {}, persona='다온')
    assert inner.calls == [text]


@pytest.mark.parametrize('persona', ['아루', '다온'])
def test_accepted_realtime_offer_runs_the_example_shown_in_the_reply(monkeypatch, persona):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    shown = guide.ask('오늘 날씨 어때?', session, persona=persona)['answer']
    guide.ask('응', session, persona=persona)
    assert '‘' + inner.calls[0] + '’' in shown


# --- fix round 5 ---------------------------------------------------------------------------------

@pytest.mark.parametrize('word', ['알겠어', '알았어', '그래 알겠어', '괜찮아', '아니', '아니야', '됐어'])
@pytest.mark.parametrize('mood', ['심심해', '배고파'])
def test_a_non_yes_after_an_offer_closes_it_without_running_the_question(monkeypatch, word, mood):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask(mood, session, persona='다온')
    result = guide.ask(word, session, persona='다온')
    assert inner.calls == [] and result['mode'] == 'conversation'
    assert 'accepted_offer' not in result['retrieval_trace']
    assert 'offer' not in session


def test_the_hungry_offer_text_names_the_question_it_stores(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    result = guide.ask('배고파', session, persona='다온')
    assert '맛집' in result['answer'] and '옛이야기' not in result['answer']
    guide.ask('응', session, persona='다온')
    assert inner.calls == ['맛집 있어?']


def test_an_offer_does_not_survive_a_turn_that_raised(monkeypatch):
    env(monkeypatch, 'quick_replies')
    inner = Inner()
    guide = VisitorGuide(inner)
    session = {}
    guide.ask('심심해', session, persona='다온')

    def boom(*a, **k):
        raise RuntimeError('x')
    inner.ask = boom
    with pytest.raises(RuntimeError):
        guide.ask('여민루가 뭐야?', session, persona='다온')
    assert 'offer' not in session and 'quick' not in session


def test_offer_off_leaves_the_session_alone(monkeypatch):
    env(monkeypatch, '')
    session = {'offer': {'question': 'q', 'answer': 'a', 'n': 1}}
    VisitorGuide(Inner()).ask('응', session, persona='다온')
    assert 'offer' in session


def _episode(scene, *pairs):
    return {'scene_id': scene, 'parts': [{'ref': r, 'evidence_id': e} for r, e in pairs], 'anchor_refs': [pairs[0][0]]}


AUDIO = {'EV1': ('audio', 'reviewed_resident'), 'SEG-S2': ('audio', 'reviewed_resident'), 'EV3': ('catalog', 'x'),
         'EV4': ('catalog', 'x'), 'EV5': ('audio', 'reviewed_resident'), SCENE_ID: ('audio', 'reviewed_resident')}


def oral_session(*ids, content='recollection'):
    return {'persona': '다온', 'turns': [{'question': '기억에 남는 거 있어?', 'answer': 'a', 'citations': [{'id': i} for i in ids],
                                        'source_request': {'content': content, 'scene': 1, 'include': ['project_interview']}}]}


def test_elaboration_after_a_free_choice_oral_story_stays_inside_the_told_scene(monkeypatch):
    """Trace shape: told from the regular packet; other interview rows and public records are present."""
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=0, episodes=[_episode('S-A', (1, 'EV1'), (5, 'EV5')), _episode('S-B', (2, SCENE_ID))])
    inner.retriever.engine.metadata = AUDIO
    result = VisitorGuide(inner).ask('더 자세히', oral_session('EV1'), persona='다온')
    trace = result['retrieval_trace']
    assert trace['elaborate_previous'] and trace['elaborate_excluded']['prior_ids'] == ['EV1']
    assert inner.writer_refs == [5]


def test_free_choice_story_with_nothing_left_in_its_scene_says_so_without_a_model_call(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=0, episodes=[_episode('S-A', (1, 'EV1')), _episode('S-B', (2, SCENE_ID))])
    inner.retriever.engine.metadata = AUDIO
    session = oral_session('EV1')
    result = VisitorGuide(inner).ask('더 자세히', session, persona='다온')
    assert inner.writer_refs == [] and inner.sent == []
    assert '여기까지만 남아 있어요' in result['answer'] and result['items'] == []
    assert session['turns'][-1]['citations'][0]['id'] == 'EV1'


@pytest.mark.parametrize('ids', [['EV1', 'EV3'], ['EV3']])
def test_a_turn_citing_a_document_is_never_an_oral_turn(monkeypatch, ids):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=0)
    inner.retriever.engine.metadata = AUDIO
    result = VisitorGuide(inner).ask('더 자세히', oral_session(*ids, content='traditional_narrative'), persona='다온')
    assert 'elaborate_previous' not in result['retrieval_trace'] and inner.planned == ['더 자세히']


def test_elaboration_after_a_document_turn_without_oral_marks_is_still_left_alone(monkeypatch):
    env(monkeypatch, 'elaborate_previous')
    inner = WriterInner(scene=0)
    session = {'persona': '다온', 'turns': [{'question': 'q', 'answer': 'a', 'citations': [{'id': 'EV3'}],
                                           'source_request': {'content': 'facts'}}]}
    result = VisitorGuide(inner).ask('더 자세히', session, persona='다온')
    assert 'elaborate_previous' not in result['retrieval_trace']


class Cut:
    def __init__(self, finishes):
        self.finishes, self.budgets = list(finishes), []

    def generate_json(self, messages, schema, max_tokens):
        self.budgets.append(max_tokens)
        return json.dumps({'action': 'answer', 'claims': [], 'missing': '', 'clarification': ''}), self.finishes.pop(0)


def env_on():
    import os
    return 'retry_unfinished' in os.environ.get('ASAN_VISITOR_SWITCHES', '')


def run_cut(finishes):
    backend = Cut(finishes)
    turn = base_turn(['retry_unfinished'] if env_on() else [], photos=[], regular_refs=5, scene_refs=[[] for _ in range(5)],
                     scene_ids=[set() for _ in range(5)], scene_texts=['']*5, document_refs=[3, 4], document_names={3: [], 4: []},
                     photo_refs={}, families={**FAMILIES}, span_origins={}, scope=SourceRequest((), (), '주제', 0))
    token = CURRENT.set(turn)
    try:
        out = VisitorWriter(backend).generate_json(
            [{'role': 'system', 'content': 't'}, {'role': 'user', 'content': json.dumps({'question': 'q', 'recent_dialogue': [], 'oral_episodes': [], 'sources': []})}],
            base._DRAFT, 600)
    finally:
        CURRENT.reset(token)
    return backend, turn, out


def test_retry_unfinished_retries_once_with_the_same_budget(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, out = run_cut(['length', 'stop'])
    assert backend.budgets == [600, 600] and out[1] == 'stop'
    assert turn['generation_retry'] == {'error': 'length', 'sources_before': 0, 'sources_after': 0, 'dialogue_turns_after': 0}


def test_retry_unfinished_gives_up_after_the_second_failure(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, out = run_cut(['length', 'length'])
    assert backend.budgets == [600, 600] and out[1] == 'length'


def test_no_retry_when_the_first_draft_finished_or_the_switch_is_off(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, _ = run_cut(['stop'])
    assert backend.budgets == [600] and 'generation_retry' not in turn
    env(monkeypatch, '')
    backend, turn, out = run_cut(['length'])
    assert backend.budgets == [600] and out[1] == 'length' and 'generation_retry' not in turn


class Raises:
    def __init__(self, script):
        self.script, self.budgets = list(script), []

    def generate_json(self, messages, schema, max_tokens):
        self.budgets.append(max_tokens)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return json.dumps({'action': 'answer', 'claims': [], 'missing': '', 'clarification': ''}), step


def run_raises(script):
    backend = Raises(script)
    global Cut
    saved = Cut
    Cut = lambda finishes: backend
    try:
        try:
            return (*run_cut([]), None)
        except ValueError as error:
            return backend, None, None, error
    finally:
        Cut = saved


def test_retry_fires_when_the_generator_raises_value_error(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, out, error = run_raises([ValueError('x'), 'stop'])
    assert error is None and backend.budgets == [600, 600] and out[1] == 'stop'
    assert turn['generation_retry']['error'] == 'ValueError'


def test_second_value_error_propagates_and_switch_off_calls_once(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, _, _, error = run_raises([ValueError('x'), ValueError('y')])
    assert isinstance(error, ValueError) and backend.budgets == [600, 600]
    env(monkeypatch, '')
    backend, _, _, error = run_raises([ValueError('x'), 'stop'])
    assert isinstance(error, ValueError) and backend.budgets == [600]


# --- Task 11 -----------------------------------------------------------------------------------------

STARTERS = [('아루', '여민루는 어떤 곳인가요?', 'aru_yeominru'), ('다온', '기록집에는 어떤 이야기가 담겨 있나요?', 'daon_book_contents')]


@pytest.mark.parametrize('persona,question,key', STARTERS)
@pytest.mark.parametrize('on', ['starter_answers', 'starter_answers,' + ALL])
def test_starter_button_answers_without_the_pipeline(monkeypatch, persona, question, key, on):
    env(monkeypatch, on)
    inner = Inner()
    session = {'persona': persona, 'turns': [{'question': 'x', 'answer': 'y', 'citations': [{'id': 'E'}]}],
               'offer': {'question': 'q', 'answer': 'y', 'n': 1}}
    result = VisitorGuide(inner).ask(question, session, persona=persona)
    assert inner.calls == [] and inner.planned == []
    assert result['mode'] == 'answer' and result['items'] == [] and result['media'] == []
    assert result['retrieval_trace']['starter_answer'] == key and 'starter_answers' in result['retrieval_trace']['switches']
    assert result['answer'] == first_visit.starter_answer(question, persona)[1]
    assert [t['question'] for t in session['turns']] == ['x', question] and session['turns'][-1]['citations'] == []
    assert 'offer' not in session
    json.dumps(result)


def test_starter_history_is_capped(monkeypatch):
    env(monkeypatch, 'starter_answers')
    turns = [{'question': str(i), 'answer': 'a', 'citations': []} for i in range(8)]
    session = {'persona': '아루', 'turns': turns}
    VisitorGuide(Inner()).ask('여민루는 어떤 곳인가요?', session, persona='아루')
    assert len(session['turns']) == 8 and session['turns'][0]['question'] == '1'


@pytest.mark.parametrize('on', ['', 'quick_replies'])
def test_starter_text_goes_to_the_pipeline_when_the_switch_is_off(monkeypatch, on):
    env(monkeypatch, on)
    inner = Inner()
    result = VisitorGuide(inner).ask('여민루는 어떤 곳인가요?', {}, persona='아루')
    assert inner.calls == ['여민루는 어떤 곳인가요?'] and 'starter_answer' not in result['retrieval_trace']


@pytest.mark.parametrize('persona,question', [('다온', '여민루는 어떤 곳인가요?'), ('아루', '여민루는 어떤 곳인가요? 더 알려줘')])
def test_other_persona_or_extra_words_go_to_the_pipeline(monkeypatch, persona, question):
    env(monkeypatch, 'starter_answers')
    inner = Inner()
    VisitorGuide(inner).ask(question, {}, persona=persona)
    assert inner.calls == [question]


class Recording:
    """Fails once, then answers with claims citing refs 1 and 5."""

    def __init__(self, first):
        self.first, self.calls = first, []

    def generate_json(self, messages, schema, max_tokens):
        self.calls.append((messages, schema, max_tokens))
        if len(self.calls) == 1:
            if isinstance(self.first, Exception):
                raise self.first
            return '', self.first
        claims = [{'text': '가', 'support': [{'ref': 1, 'quote': '본문1'}]}, {'text': '나', 'support': [{'ref': 5, 'quote': '본문5'}]}]
        return json.dumps({'action': 'answer', 'claims': claims, 'missing': '', 'clarification': ''}), 'stop'


def run_overflow(first, on='retry_unfinished'):
    from tools.asan_visitor.test_scene_scope import group as make_group
    sources = [make_group(1, True), make_group(2, True), make_group(3), make_group(4), make_group(5)]
    dialogue = [{'question': f'q{i}', 'answer': '가' * 400} for i in range(4)]
    data = {'question': 'q', 'recent_dialogue': dialogue, 'oral_episodes': [], 'sources': sources}
    turn = base_turn([on] if on else [], photos=[], regular_refs=5, scene_refs=[[] for _ in range(5)],
                     scene_ids=[set() for _ in range(5)], scene_texts=['']*5, document_refs=[3, 4], document_names={3: [], 4: []},
                     photo_refs={}, families={**FAMILIES, 1: 'project_interview', 2: 'project_interview'},
                     span_origins={n: (f'E{n}', 'r', 0) for n in range(1, 6)}, scope=SourceRequest((), (), '주제', 0))
    backend = Recording(first)
    token = CURRENT.set(turn)
    try:
        out = VisitorWriter(backend).generate_json(
            [{'role': 'system', 'content': 'instr'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 600)
    finally:
        CURRENT.reset(token)
    return backend, turn, out


def _payload(call):
    body = json.loads(call[0][1]['content'])
    return body


@pytest.mark.parametrize('first', ['length', ValueError('overflow')])
def test_the_retry_sends_a_smaller_payload_with_the_same_refs_instruction_schema_and_budget(monkeypatch, first):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, out = run_overflow(first)
    assert len(backend.calls) == 2
    (m1, s1, b1), (m2, s2, b2) = backend.calls
    assert b1 == b2 == 600 and s1 is s2 and m1[0] == m2[0]
    one, two = _payload(backend.calls[0]), _payload(backend.calls[1])

    def refs(body):
        sources = body['sources']
        return [w[0] for g in sources for w in g[2]] if body.get('source_metadata') else [s['ref'] for g in sources for s in g['spans']]
    assert refs(one) == [1, 2, 3, 4, 5] and refs(two) == [1, 2, 3]
    assert len(one['recent_dialogue']) == 4 and len(two['recent_dialogue']) == 2
    assert all(len(t['answer']) == 150 for t in two['recent_dialogue']) and two['question'] == one['question']
    trace = turn['generation_retry']
    assert trace['sources_before'] == 5 and trace['sources_after'] == 3 and trace['dialogue_turns_after'] == 2


def test_a_retried_claim_citing_a_dropped_ref_is_rejected(monkeypatch):
    env(monkeypatch, 'retry_unfinished')
    backend, turn, out = run_overflow('length')
    claims = json.loads(out[0])['claims']
    assert [c['support'][0]['ref'] for c in claims] == [1] and turn['rejected_claims'] == 1
    assert turn['writer_refs'] == [1, 2, 3] or turn['writer_refs'] == [1, 2]


def test_a_retry_that_fails_again_gives_up_and_off_sends_one_call(monkeypatch):
    env(monkeypatch, '')
    backend, turn, out = run_overflow('length', on='')
    assert len(backend.calls) == 1 and out[1] == 'length' and 'generation_retry' not in turn
