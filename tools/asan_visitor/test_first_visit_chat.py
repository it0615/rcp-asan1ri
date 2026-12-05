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
        self.retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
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
                'retrieval_trace': {'packet_ids': []}}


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
    assert session == {'persona': '다온', 'turns': [{'question': '안녕', 'answer': result['answer'], 'citations': []}]}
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
    turn = base_turn(['elaborate_previous'], previous_turns=previous, elaborate={'turn': 1, 'query': 'x'})
    _, _, turn = run_search(monkeypatch, turn)
    assert turn['scope'].scene == 2
    turn = base_turn([], previous_turns=previous, elaborate={'turn': 1, 'query': 'x'})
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
    assert turn['writer_refs'] == [3, 4]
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
