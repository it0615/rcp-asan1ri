import copy
import json

import pytest

from tools.persona_chat.public_knowledge_graph import PublicKnowledgeGraph


def ident(kind, index):
    return f'RCP-{kind}-{index:024x}'


@pytest.fixture
def graph_data():
    market = ident('P', 1)
    dam = ident('P', 2)
    market_day = ident('E', 1)
    winter = ident('E', 2)
    first_memory = ident('M', 1)
    facts = [
        ('새들장터에서 추수한 보리를 팔았다.', first_memory, market, market_day, ['장날', '보리']),
        ('장날에 저울을 빌렸다.', ident('M', 2), market, market_day, ['저울']),
        ('새들장터에서 겨울에 팥죽을 나눴다.', ident('M', 3), market, winter, ['겨울']),
        ('새들장터의 천막을 접었다.', first_memory, market, None, ['천막']),
        ('새들둑에서 벼 수확을 도왔다.', ident('M', 4), dam, None, ['수확']),
    ]
    payload = {
        'schema_version': 1,
        'source_pins': {'knowledge_graph_manifest_sha256': 'a' * 64,
                        'resident_archive_sha256': 'b' * 64,
                        'public_catalog_sha256': 'c' * 64},
        'places': [{'id': market, 'name': '새들장터', 'aliases': ['새들 장터']},
                   {'id': dam, 'name': '새들둑', 'aliases': []}],
        'events': [{'id': market_day, 'name': '장날', 'aliases': []},
                   {'id': winter, 'name': '겨울', 'aliases': []}],
        'statements': [{'id': ident('S', i), 'text': text, 'memory_id': memory,
                        'place_ids': [place], 'event_ids': [event] if event else [], 'topics': topics,
                        'evidence_ids': [ident('A', i)]}
                       for i, (text, memory, place, event, topics) in enumerate(facts, 1)],
    }
    evidence = {ident('A', i): {'text': fact[0]} for i, fact in enumerate(facts, 1)}
    return payload, evidence


def open_graph(tmp_path, payload, evidence, **kwargs):
    path = tmp_path / 'public-knowledge-graph.json'
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    return PublicKnowledgeGraph(path, evidence, **kwargs)


def test_imported_place_and_typed_event_hop_use_actual_edge(tmp_path, graph_data):
    graph = open_graph(tmp_path, *graph_data, catalog_sha256='c' * 64, archive_sha256='b' * 64)
    assert graph.state['statements'] == 5
    assert graph.state['memories'] == 4
    assert graph.state['events'] == 2
    place, = graph.mentioned_places('새들 장터에서 예전에는 뭐 했어요?')
    assert (place.id, place.name, place.aliases) == (ident('P', 1), '새들장터', ('새들 장터',))
    first, neighbor, *_ = graph.search('새들장터에서 보리 팔던 얘기를 들려주세요.', limit=4)
    assert first.id == ident('S', 1)
    assert neighbor.id == ident('S', 2)
    assert neighbor.evidence_ids == (ident('A', 2),)
    assert all(row.place_ids == (place.id,) for row in graph.search('새들장터에서 수확한 건 뭐예요?'))


def test_another_story_excludes_same_event_across_different_sources(tmp_path, graph_data):
    graph = open_graph(tmp_path, *graph_data)
    seen = graph.seen_context([ident('A', 1)])
    assert seen.statement_ids == (ident('S', 1),)
    assert seen.memory_ids == (ident('M', 1),)
    assert seen.event_ids == (ident('E', 1),)
    assert graph.related_evidence(event_ids=seen.event_ids) == (ident('A', 1), ident('A', 2))
    assert graph.related_evidence(memory_ids=seen.memory_ids) == (ident('A', 1), ident('A', 4))
    result = graph.search('새들장터에서 다른 추억을 말해 주세요.', place_ids=(ident('P', 1),),
                          exclude_statement_ids=seen.statement_ids, exclude_memory_ids=seen.memory_ids,
                          exclude_event_ids=seen.event_ids)
    assert tuple(row.id for row in result) == (ident('S', 3),)


def test_shared_excerpt_requires_text_alignment_or_explicit_pinned_statement(tmp_path, graph_data):
    payload, evidence = graph_data
    evidence[ident('A', 1)]['text'] += ' ' + evidence[ident('A', 4)]['text']
    payload['statements'][3]['evidence_ids'] = [ident('A', 1)]
    graph = open_graph(tmp_path, payload, evidence)
    assert graph.seen_context([ident('A', 1)]).statement_ids == ()
    assert graph.seen_context([ident('A', 1)], answer_text='그날은 새들장터에서 추수한 보리를 팔았다죠.').statement_ids == (ident('S', 1),)
    assert graph.seen_context([ident('A', 1)], statement_ids=(ident('S', 2),)).statement_ids == ()
    assert graph.seen_context([ident('A', 1)], statement_ids=(ident('S', 4),)).statement_ids == (ident('S', 4),)


@pytest.mark.parametrize('change', [
    lambda payload: payload['statements'][0].update(evidence_ids=[ident('A', 99)]),
    lambda payload: payload['statements'][0].update(place_ids=[ident('P', 99)]),
    lambda payload: payload['statements'][0].update(event_ids=[ident('E', 99)]),
    lambda payload: payload['statements'][0].update(text='출처에 없는 문장이다.'),
    lambda payload: payload['statements'][0].update(raw_id='private-canonical-id'),
    lambda payload: payload['source_pins'].update(public_catalog_sha256='d' * 64),
    lambda payload: payload['statements'].append(copy.copy(payload['statements'][0])),
])
def test_unproven_or_unpinned_graph_is_rejected(tmp_path, graph_data, change):
    payload, evidence = graph_data
    change(payload)
    with pytest.raises(ValueError, match='public knowledge graph'):
        open_graph(tmp_path, payload, evidence, catalog_sha256='c' * 64)


def test_no_scope_spill_for_ambiguous_and_excluded_aliases(tmp_path, graph_data):
    payload, evidence = graph_data
    for place in payload['places']:
        place['aliases'].append('새들')
    graph = open_graph(tmp_path, payload, evidence)
    assert graph.mentioned_places('새들에서 있었던 일 알려주세요.') == ()
    assert graph.search('새들에서 보리 이야기를 들려 주세요.') == ()
    explicit = graph.search('새들에서 보리 이야기를 들려 주세요.', place_ids=(ident('P', 1), ident('P', 2)))
    assert explicit[0].id == ident('S', 1)
    subset = graph.search('새들에서 보리 이야기를 들려 주세요.', place_ids=(ident('P', 1),))
    assert subset[0].id == ident('S', 1) and all(row.place_ids == (ident('P', 1),) for row in subset)
    assert graph.search('새들장터 말고 보리 얘기를 들려주세요.') == ()
    assert graph.search('새들장터 말고 보리 얘기를 들려주세요.', place_ids=(ident('P', 1),)) == ()
    assert graph.search('새들둑에서 수확한 이야기 알려줘요.', place_ids=(ident('P', 1),)) == ()
    assert graph.search('근처에 달기지에서 쏜 로켓이 있나요?') == ()


def test_a_numeric_separator_cannot_be_dropped_from_the_approved_source(tmp_path, graph_data):
    payload, evidence = graph_data
    evidence[ident('A', 1)]['text'] = '1.3석을 수확했다.'
    payload['statements'][0]['text'] = '13석을 수확했다.'
    with pytest.raises(ValueError, match='public knowledge graph'):
        open_graph(tmp_path, payload, evidence)


def test_same_label_nodes_require_discriminating_document_context_to_search(tmp_path, graph_data):
    payload, evidence = graph_data
    old_market, other = (place['id'] for place in payload['places'])
    payload['places'][1]['name'] = '새들장터'
    new_text = '새들장터에 새로 들인 계량저울과 노란 포대를 창고에 보관했다.'
    payload['statements'][-1].update(text=new_text, topics=['창고', '계량저울', '포대'])
    evidence[ident('A', 5)]['text'] = new_text
    graph = open_graph(tmp_path, payload, evidence)
    assert graph.mentioned_places('새들장터의 옛 이야기') == ()
    assert graph.search('새들장터의 이야기를 알려주세요.') == ()
    assert graph.search('새들장터에 무슨 계량저울과 포대가 있었나요?')[0].place_ids == (other,)
    assert graph.search('새들장터에서 추수한 보리를 팔았다.')[0].place_ids == (old_market,)
    assert graph.search('새들장터의 계량저울과 포대가 있었나요?', place_ids=(old_market,))[0].place_ids == (old_market,)
