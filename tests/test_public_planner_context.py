import json
from types import SimpleNamespace

from tools.persona_chat.public_ontology import Place
from tools.persona_chat.public_planner_context import PublicPlannerContext


def _context():
    places = {
        'hall': Place('hall', '연화서원', '문화유산', ('official-hall',), None),
        'bridge': Place('bridge', '달빛다리', '장소', ('official-bridge',), None),
        'market': Place('market', '물길시장', '장소', (), None),
    }
    aliases = {'연화서원': ('hall',), '달빛다리': ('bridge',), '물길시장': ('market',),
               '서쪽 배움터': ('hall',), '옛 배움터': ('hall', 'market')}
    catalog = SimpleNamespace(records={
        'official-hall': {'id': 'official-hall', 'title': '연화서원 학교 기록', 'place': '연화서원',
                          'topics': ['서원', '유생', '강당'], 'text': '글공부 수업 자료 원문토큰'},
        'official-bridge': {'id': 'official-bridge', 'title': '달빛다리와 하천 기록', 'place': '달빛다리',
                            'topics': ['하천', '석교'], 'text': '교각 구조 비표시본문'},
    })
    archive = SimpleNamespace(records={
        'oral-first': {'id': 'oral-first', 'title': '공개 구술 기록 01', 'places': ['물길시장'],
                       'topics': ['장날', '나룻배'], 'text': '나룻배 옛날 발췌숨김'},
        'oral-second': {'id': 'oral-second', 'title': '공개 구술 기록 02', 'places': [],
                        'topics': ['놀이'], 'text': '주민이 놀이표를 샀다고 말했다'},
    })
    return PublicPlannerContext(SimpleNamespace(places=places, aliases=aliases), catalog, archive)


def test_public_alias_and_signed_visit_provide_separate_place_candidates():
    previous = {'turns': [{'place_ids': ['bridge', 'internal-site']}],
                'place_turn': {'place_ids': ['bridge']}}
    result = _context().build('서쪽 배움터는 글공부를 하던 곳이야?', previous, visit_places=('bridge',))
    assert result['visit_place_ids'] == ['bridge']
    candidates = {row['id']: row for row in result['place_candidates']}
    assert candidates['hall'] == {'id': 'hall', 'name': '연화서원', 'kind': '문화유산', 'match': 'mentioned'}
    assert candidates['bridge']['match'] == 'prior'
    assert 'internal-site' not in candidates


def test_public_rank_suggests_document_places_without_claiming_exact_mention():
    result = _context().build('유생들은 강당 어디서 글공부를 했어?')
    assert result['place_candidates'][0]['id'] == 'hall'
    assert result['place_candidates'][0]['match'] == 'lexical'
    source = result['source_candidates'][0]
    assert source == {'id': 'official-hall', 'title': '연화서원 학교 기록', 'kind': 'official',
                      'topics': source['topics'], 'place_ids': ['hall']}
    assert set(source['topics']) == {'유생', '강당', '서원'}
    assert '원문토큰' not in json.dumps(result, ensure_ascii=False)


def test_ambiguous_alias_includes_both_public_candidates():
    result = _context().build('옛 배움터가 어디지?')
    assert {row['id'] for row in result['place_candidates'] if row['match'] == 'mentioned'} == {'hall', 'market'}


def test_excluded_venue_does_not_dominate_nearby_lexical_hints():
    result = _context().build('연화서원 말고 석교나 교각 얘기를 해줘', visit_places=('hall',))
    assert {'id': 'hall', 'name': '연화서원', 'kind': '문화유산', 'match': 'prior'} in result['place_candidates']
    assert [source['id'] for source in result['source_candidates']] == ['official-bridge']
    assert next(row for row in result['place_candidates'] if row['match'] == 'lexical')['id'] == 'bridge'


def test_previous_stories_expose_approved_metadata_only_and_keep_original_order():
    first = {'memory_ids': ['oral-first', 'unknown-source'], 'place_ids': ['market'],
             'user': '비밀 질의', 'assistant': '비밀 답변'}
    last = {'memory_ids': ['oral-second'], 'place_ids': []}
    previous = {'resident_turns': [first, last], 'resident_turn': last,
                'story_turns': [{'memory_ids': ['official-hall'], 'place_ids': ['hall']}]}
    result = _context().build('아까 처음에 나온 이야기는?', previous)
    assert [(story['ref'], story['active']) for story in result['previous_stories']] == [
        ('resident:1', False), ('resident:2', True), ('catalog:1', False),
    ]
    story = result['previous_stories'][0]
    assert story['place_ids'] == ['market']
    assert [source['id'] for source in story['sources']] == ['oral-first']
    data = json.dumps(result, ensure_ascii=False)
    assert all(private not in data for private in ('unknown-source', '비밀', '발췌숨김', '비표시본문'))


def test_empty_public_context_is_serializable_and_does_not_guess():
    context = PublicPlannerContext(SimpleNamespace(places={}, aliases={}), SimpleNamespace(records={}))
    assert context.build('아까 어디죠?', {'turns': [{}]}, visit_places=('unknown',)) == {
        'place_candidates': [], 'visit_place_ids': [], 'source_candidates': [], 'previous_stories': [],
    }


def test_resolver_uses_the_exact_same_prior_turns_as_the_prompt():
    turns = [{'memory_ids': ['oral-first'], 'user': str(index)} for index in range(1, 7)]
    previous = {'resident_turns': turns}
    context = _context()
    stories = context.build('전에 들은 이야기', previous)['previous_stories']
    assert [story['ref'] for story in stories] == ['resident:1', 'resident:5', 'resident:6']
    assert context.resolve_story(previous, 'resident:5') is turns[4]
    assert context.resolve_story(previous, 'resident:2') is None
    assert context.resolve_story(previous, 'catalog:1') is None


def test_archive_context_includes_non_story_citations_in_original_order():
    first = {'memory_ids': ['official-bridge', 'official-hall', 'unapproved'],
             'archive_ordinal': 1, 'user': '숨은 질의', 'assistant': '임의 문장'}
    later = {'memory_ids': ['oral-first'], 'archive_ordinal': 9, 'place_ids': ['market']}
    previous = {'archive_turns': [first, later], 'turns': [later]}
    entries = _context().archive_context('처음 자료를 다시 볼래요.', previous)
    assert _context().archive_context('처음 자료를 다시 볼래요.', {'turns': [first]})['archive:1'][1] is first
    assert _context().archive_context('처음 자료를 다시 볼래요.', {'archive_turns': [], 'turns': [first]}) == {}
    assert list(entries) == ['archive:1', 'archive:9']
    record, raw = entries['archive:1']
    assert raw is first
    assert [source['id'] for source in record['sources']] == ['official-bridge', 'official-hall']
    assert record['place_ids'] == ['bridge', 'hall']
    data = json.dumps(record, ensure_ascii=False)
    assert all(phrase not in data for phrase in ('unapproved', '숨은 질의', '임의 문장', '원문토큰'))
