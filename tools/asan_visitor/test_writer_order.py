import json

from types import SimpleNamespace

from tools.asan_visitor.chat import CURRENT, VisitorGuide
from tools.asan_visitor.writer_order import adjacent, adjacent_with_count
from tools.asan_visitor import test_scene_scope as scope_tests


def spans(*refs):
    return [{'ref': r, 'text': f't{r}', 'label': f'l{r}'} for r in refs]


def refs(group):
    return [s['ref'] for s in group['spans']]


def test_parts_become_neighbours_in_episode_order():
    groups = [{'metadata': {}, 'spans': spans(1, 4, 7, 11)}]
    out = adjacent(groups, [{'parts': [{'ref': 11}, {'ref': 1}]}])
    assert refs(out[0]) == [11, 1, 4, 7]
    assert out[0]['spans'][0] == {'ref': 11, 'text': 't11', 'label': 'l11'}
    assert refs(groups[0]) == [1, 4, 7, 11]


def test_single_part_or_all_different_metadata_is_untouched():
    groups = [{'metadata': {'a': 1}, 'spans': spans(1, 2)}, {'metadata': {'a': 2}, 'spans': spans(3)}]
    assert adjacent(groups, [{'parts': [{'ref': 2}]}, {'parts': [{'ref': 3}, {'ref': 1}]}]) == groups


def test_absent_parts_ignored_and_first_position_kept():
    groups = [{'metadata': {}, 'spans': spans(1, 4, 7, 11)}]
    out = adjacent(groups, [{'parts': [{'ref': 7}, {'ref': 99}, {'ref': 4}]}])
    assert refs(out[0]) == [1, 7, 4, 11]


def test_moved_span_is_not_moved_again_by_later_episode():
    groups = [{'metadata': {}, 'spans': spans(1, 2, 3, 4, 5)}]
    out = adjacent(groups, [{'parts': [{'ref': 5}, {'ref': 2}]}, {'parts': [{'ref': 4}, {'ref': 5}]}])
    assert refs(out[0]) == [1, 5, 2, 3, 4]


def test_later_episode_moves_only_unmoved_spans():
    groups = [{'metadata': {}, 'spans': spans(1, 2, 3, 4, 5)}]
    out = adjacent(groups, [{'parts': [{'ref': 5}, {'ref': 2}]}, {'parts': [{'ref': 5}, {'ref': 4}, {'ref': 3}]}])
    assert refs(out[0]) == [1, 5, 2, 4, 3]


def sent_refs(content):
    body = json.loads(content)
    found = []
    for entry in body['sources']:
        for span in (entry['spans'] if isinstance(entry, dict) else entry[2]):
            found.append(span['ref'] if isinstance(span, dict) else span[0])
    return found


ORAL = {'role': 'resident', 'use': 'reviewed_resident', 'kind': 'audio', 'source': 's',
        'speaker': 'x', 'title': 't'}


def run(monkeypatch, switches, sources=None, parts=(5, 1)):
    sources = sources or [{'metadata': ORAL, 'spans': [{'text': f'본문{r}', 'ref': r, 'label': '구간'} for r in (1, 2, 5)]}]
    episodes = [{'parts': [{'ref': r} for r in parts], 'anchor_refs': []}]
    sent = []
    writer_refs = scope_tests.run_writer(monkeypatch, switches, sources=sources, episodes=episodes,
                                         scene=2, scene_text='', sent=sent)
    return writer_refs, sent_refs(sent[-1][1]['content'])


def test_switch_reorders_model_input_but_not_writer_refs(monkeypatch):
    off_writer, off_sent = run(monkeypatch, 'scene_followup_only')
    on_writer, on_sent = run(monkeypatch, 'scene_followup_only,adjacent_utterances')
    assert off_sent == [1, 2, 5]
    assert on_sent == [5, 1, 2]
    assert on_writer == off_writer == [1, 2, 5]


def test_cross_group_same_metadata_gathers_and_drops_empty_group():
    groups = [{'metadata': {'a': 1}, 'spans': spans(1, 2)}, {'metadata': {'a': 2}, 'spans': spans(3)},
              {'metadata': {'a': 1}, 'spans': spans(4, 5)}]
    out = adjacent(groups, [{'parts': [{'ref': 5}, {'ref': 1}, {'ref': 4}]}])
    assert [refs(g) for g in out] == [[5, 1, 4, 2], [3]]
    assert len(out) == 2
    assert [refs(g) for g in groups] == [[1, 2], [3], [4, 5]]


def test_cross_group_different_metadata_untouched():
    groups = [{'metadata': {'a': 1}, 'spans': spans(1, 2)}, {'metadata': {'a': 2}, 'spans': spans(3)}]
    assert adjacent(groups, [{'parts': [{'ref': 3}, {'ref': 1}]}]) == groups


def test_cross_group_source_family_must_match():
    groups = [{'metadata': {}, 'source_family': 'a', 'spans': spans(1)},
              {'metadata': {}, 'source_family': 'b', 'spans': spans(2)}]
    assert adjacent(groups, [{'parts': [{'ref': 2}, {'ref': 1}]}]) == groups


def test_mixed_metadata_gathers_each_equal_subset_only():
    q = {'metadata': {'role': 'interviewer'}, 'spans': spans(1)}
    a = {'metadata': {'role': 'resident'}, 'spans': spans(2, 3)}
    b = {'metadata': {'role': 'resident'}, 'spans': spans(4)}
    out = adjacent([q, a, b], [{'parts': [{'ref': 4}, {'ref': 1}, {'ref': 2}]}])
    assert [refs(g) for g in out] == [[1], [4, 2, 3]]


def test_mixed_metadata_two_subsets_gathered_independently():
    x = {'metadata': {'k': 1}, 'spans': spans(1, 5)}
    y = {'metadata': {'k': 2}, 'spans': spans(2, 6)}
    out = adjacent([x, y], [{'parts': [{'ref': 5}, {'ref': 6}, {'ref': 1}, {'ref': 2}]}])
    assert [refs(g) for g in out] == [[5, 1], [6, 2]]


def test_count_includes_merge_without_order_change():
    groups = [{'metadata': {}, 'spans': spans(1)}, {'metadata': {}, 'spans': spans(2)}]
    out, count = adjacent_with_count(groups, [{'parts': [{'ref': 1}, {'ref': 2}]}])
    assert len(out) == 1 and count == 1


def test_count_ignores_spans_that_only_shift():
    groups = [{'metadata': {}, 'spans': spans(1, 2, 3, 4)}]
    assert adjacent_with_count(groups, [{'parts': [{'ref': 4}, {'ref': 1}]}])[1] == 2


def test_count_is_number_of_spans_that_changed_position():
    groups = [{'metadata': {}, 'spans': spans(1, 2, 3, 4)}]
    assert adjacent_with_count(groups, [{'parts': [{'ref': 1}, {'ref': 2}]}])[1] == 0
    assert adjacent_with_count(groups, [])[1] == 0


class FakeInner:
    def __init__(self):
        self.retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
        self.generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))

    def ask(self, question, session=None, *, persona=None, graph=True):
        CURRENT.get()['scope'] = SimpleNamespace(describe=lambda: {})
        if self.moved is not None:
            CURRENT.get()['adjacent_moved'] = self.moved
        return {'persona': 'p', 'mode': 'answer', 'answer': 'a', 'items': [], 'media': [],
                'retrieval_trace': {'packet_ids': []}}


def test_trace_carries_adjacent_moved_when_present(monkeypatch):
    monkeypatch.setenv('ASAN_VISITOR_SWITCHES', 'adjacent_utterances')
    inner = FakeInner()
    inner.moved = 3
    assert VisitorGuide(inner).ask('q')['retrieval_trace']['adjacent_moved'] == 3
    inner.moved = None
    assert 'adjacent_moved' not in VisitorGuide(inner).ask('q')['retrieval_trace']


def test_compact_context_path_sees_gathered_order(monkeypatch):
    sources = [{'metadata': ORAL, 'spans': [{'text': '본문1', 'ref': 1, 'label': '구간'}]},
               scope_tests.group(3),
               {'metadata': ORAL, 'spans': [{'text': '본문2', 'ref': 2, 'label': '구간'}]}]
    off_writer, off_sent = run(monkeypatch, 'scene_followup_only', sources, (2, 1))
    on_writer, on_sent = run(monkeypatch, 'scene_followup_only,adjacent_utterances', sources, (2, 1))
    assert off_sent == [1, 3, 2]
    assert on_sent == [2, 1, 3]
    assert on_writer == off_writer
