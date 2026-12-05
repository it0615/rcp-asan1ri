from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.asan_visitor import previous_quote, source_request
from tools.asan_visitor.chat import CURRENT, VisitorGuide, VisitorReferences
from tools.asan_visitor.scope_rules import is_followup, release_narrator, tied_documents
from tools.asan_visitor.source_request import SourceRequest

SAME = SourceRequest((), (), '야영', 0, 'recollection', False, 'same')


def test_release_when_no_prior_speaker():
    scope, prior, released = release_narrator(SAME, set())
    assert (scope.narrator, prior, released) == ('any', None, True)


def test_release_applies_to_different():
    scope, prior, released = release_narrator(replace(SAME, narrator='different'), set())
    assert (scope.narrator, prior, released) == ('any', None, True)


def test_keep_when_prior_speaker_known():
    scope, prior, released = release_narrator(SAME, {'R1'})
    assert (scope.narrator, prior, released) == ('same', {'R1'}, False)


def test_keep_when_not_evaluated():
    assert release_narrator(replace(SAME, narrator='any'), None) == (replace(SAME, narrator='any'), None, False)


class Stop(Exception):
    pass


def run_search_resolved(monkeypatch, switch):
    if switch:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', switch)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    monkeypatch.setattr(source_request, 'resolve', lambda *a, **k: SAME)
    monkeypatch.setattr(previous_quote, 'select', lambda *a, **k: None)

    def halt(*args, **kwargs):
        raise Stop

    refs = object.__new__(VisitorReferences)
    refs.engine = SimpleNamespace(encoder=SimpleNamespace(encode_query=lambda text: 0),
                                  search_resolved=halt, metadata={})
    refs.scenes = []
    turn = {'planner': 'fake', 'history': [], 'previous_turns': []}
    token = CURRENT.set(turn)
    try:
        with pytest.raises(Stop):
            refs.search_resolved('q', 'q')
    finally:
        CURRENT.reset(token)
    return turn


def test_search_resolved_releases_narrator_when_switch_on(monkeypatch):
    turn = run_search_resolved(monkeypatch, 'narrator_release')
    assert turn['scope'].narrator == 'any'
    assert 'prior_narrators' not in turn
    assert turn['narrator_released'] == 'no_prior_speaker'


def test_search_resolved_unchanged_when_switch_off(monkeypatch):
    turn = run_search_resolved(monkeypatch, None)
    assert turn['scope'].narrator == 'same'
    assert turn['prior_narrators'] == set()
    assert 'narrator_released' not in turn


class FakeInner:
    def __init__(self):
        self.retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
        self.generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))

    def ask(self, question, session=None, *, persona=None, graph=True):
        turn = CURRENT.get()
        turn['scope'] = SimpleNamespace(describe=lambda: {})
        if self.release:
            turn['narrator_released'] = 'no_prior_speaker'
        return {'persona': 'p', 'mode': 'answer', 'answer': 'a', 'items': [], 'media': [],
                'retrieval_trace': {'packet_ids': []}}


def test_ask_copies_narrator_released_to_trace():
    inner = FakeInner()
    inner.release = True
    assert VisitorGuide(inner).ask('q')['retrieval_trace']['narrator_released'] == 'no_prior_speaker'
    inner.release = False
    assert 'narrator_released' not in VisitorGuide(inner).ask('q')['retrieval_trace']


def test_followup_uses_latest_cited_turn():
    turns = [{'citations': [{'id': 'SEG1'}]}, {'citations': []}]
    assert is_followup(turns, {'SEG1', 'SEG2'})
    assert not is_followup(turns, {'SEG9'})
    assert not is_followup([], {'SEG1'})


def test_document_tied_by_scene_text():
    names = {5: ['영인아산1리경로당', '아산1리 경로당'], 6: ['여민루'], 7: []}
    assert tied_documents(names, '이 길이 시장 기능을 했었고', '어떤 길 말하는거야?') == set()
    assert tied_documents(names, '여민루 기둥을 타고 올라가', '거기 주소가 뭐야?') == {6}


def test_document_tied_by_question_despite_spacing():
    names = {5: ['영인아산1리경로당', '아산1리 경로당']}
    assert tied_documents(names, '이 길이', '아산 1리 경로당 주소는?') == {5}


def test_short_names_never_tie():
    assert tied_documents({1: ['시장']}, '시장 거리', '시장 어디?') == set()


def test_followup_latest_citing_turn_decides():
    scene = {'citations': [{'id': 'SEG1'}]}
    other = {'citations': [{'id': 'SEG9'}]}
    assert not is_followup([scene, other], {'SEG1'})
    assert is_followup([other, scene], {'SEG1'})
