import json

from tools.asan_visitor.writer_order import adjacent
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


def test_single_part_or_cross_group_is_untouched():
    groups = [{'metadata': {}, 'spans': spans(1, 2)}, {'metadata': {}, 'spans': spans(3)}]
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


def run(monkeypatch, switches):
    oral = {'role': 'resident', 'use': 'reviewed_resident', 'kind': 'audio', 'source': 's',
            'speaker': 'x', 'title': 't'}
    sources = [{'metadata': oral, 'spans': [{'text': f'본문{r}', 'ref': r, 'label': '구간'} for r in (1, 2, 5)]}]
    episodes = [{'parts': [{'ref': 5}, {'ref': 1}], 'anchor_refs': []}]
    sent = []
    writer_refs = scope_tests.run_writer(monkeypatch, switches, sources=sources, episodes=episodes,
                                         scene=2, scene_text='', sent=sent)
    return writer_refs, sent_refs(sent[-1][1]['content'])


def test_switch_reorders_model_input_but_not_writer_refs(monkeypatch):
    off_writer, off_sent = run(monkeypatch, 'scene_followup_only')
    on_writer, on_sent = run(monkeypatch, 'scene_followup_only,adjacent_utterances')
    assert off_sent == [1, 2, 5]
    assert on_sent == [5, 1, 2]
    assert on_writer == off_writer
