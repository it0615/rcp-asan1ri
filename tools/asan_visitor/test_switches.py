from types import SimpleNamespace

import pytest

from tools.asan_visitor import switches
from tools.asan_visitor.chat import CURRENT, SourcePlanningError, VisitorGuide


def test_default_is_all_off(monkeypatch):
    monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    assert switches.active() == []
    assert not switches.enabled('narrator_release')


def test_reads_list(monkeypatch):
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'anchor_row, narrator_release')
    assert switches.active() == ['anchor_row', 'narrator_release']
    assert switches.enabled('anchor_row')
    assert not switches.enabled('graph_off')


def test_unknown_name_fails(monkeypatch):
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'narator_release')
    with pytest.raises(ValueError):
        switches.active()


def test_enabled_rejects_unknown_name(monkeypatch):
    monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    with pytest.raises(ValueError):
        switches.enabled('nope')


class FakeInner:
    def __init__(self):
        self.retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
        self.generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))
        self.graph_seen = []

    def ask(self, question, session=None, *, persona=None, graph=True):
        self.graph_seen.append(graph)
        CURRENT.get()['scope'] = SimpleNamespace(describe=lambda: {})
        return {'persona': 'p', 'mode': 'answer', 'answer': 'a', 'items': [], 'media': [],
                'retrieval_trace': {'packet_ids': []}}


def test_graph_off_switch_forces_graph_false(monkeypatch):
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'graph_off')
    inner = FakeInner()
    result = VisitorGuide(inner).ask('q', graph=True)
    assert inner.graph_seen == [False]
    assert result['retrieval_trace']['switches'] == switches.active() == ['graph_off']


def test_without_switch_graph_passes_through(monkeypatch):
    monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    inner = FakeInner()
    result = VisitorGuide(inner).ask('q', graph=True)
    VisitorGuide(inner).ask('q', graph=False)
    assert inner.graph_seen == [True, False]
    assert result['retrieval_trace']['switches'] == []


def test_unavailable_result_still_has_switches(monkeypatch):
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'anchor_row')
    inner = FakeInner()

    def boom(*args, **kwargs):
        raise SourcePlanningError

    inner.ask = boom
    result = VisitorGuide(inner).ask('q')
    assert result['mode'] == 'unavailable'
    assert result['retrieval_trace']['switches'] == ['anchor_row']


def test_ask_uses_one_switch_snapshot_even_if_env_changes_mid_turn(monkeypatch):
    from types import SimpleNamespace
    from tools.asan_visitor.chat import CURRENT, VisitorGuide, _enabled

    seen = {}

    class Inner:
        retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
        generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))

        def ask(self, question, session=None, *, persona=None, graph=True):
            monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'adjacent_utterances,graph_off')
            seen['anchor_row'] = _enabled('anchor_row')
            seen['adjacent'] = _enabled('adjacent_utterances')
            seen['graph'] = graph
            CURRENT.get()['scope'] = SimpleNamespace(describe=lambda: {})
            return {'persona': 'p', 'mode': 'answer', 'answer': 'a', 'items': [], 'media': [],
                    'retrieval_trace': {'packet_ids': []}}

    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'anchor_row')
    result = VisitorGuide(Inner()).ask('q')
    assert seen == {'anchor_row': True, 'adjacent': False, 'graph': True}
    assert result['retrieval_trace']['switches'] == ['anchor_row']


def stub_open_followup(monkeypatch, opened):
    from contextlib import contextmanager
    from tools.asan_visitor import chat

    @contextmanager
    def fake(*args, **kwargs):
        opened.append(args)
        yield SimpleNamespace(retriever=SimpleNamespace(engine=object()), generator=SimpleNamespace(backend=object()))
    monkeypatch.setattr(chat, 'open_followup', fake)
    monkeypatch.setattr(chat, 'VisitorReferences', lambda engine: engine)
    monkeypatch.setattr(chat, 'VisitorWriter', lambda backend: backend)
    monkeypatch.setattr(chat, 'VisitorGuide', lambda guide: guide)
    return chat


@pytest.mark.parametrize('raw', ['"narrator_release,anchor_row"', 'Narrator_Release', 'narator_release'])
def test_open_visitor_invalid_switches_fail_before_opening(monkeypatch, raw):
    opened = []
    chat = stub_open_followup(monkeypatch, opened)
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', raw)
    with pytest.raises(ValueError):
        with chat.open_visitor(1, 2):
            pass
    assert opened == []


def test_open_visitor_prints_active_switches(monkeypatch, capsys):
    opened = []
    chat = stub_open_followup(monkeypatch, opened)
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'narrator_release, anchor_row')
    with chat.open_visitor(1, 2):
        pass
    out = capsys.readouterr().out
    assert out == "visitor switches: ['anchor_row', 'narrator_release']\n"
    out.encode('ascii')
    assert len(opened) == 1


def test_open_visitor_prints_empty_list(monkeypatch, capsys):
    chat = stub_open_followup(monkeypatch, [])
    monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    with chat.open_visitor(1, 2):
        pass
    assert capsys.readouterr().out == 'visitor switches: []\n'
