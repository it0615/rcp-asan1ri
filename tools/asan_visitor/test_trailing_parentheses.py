import json

import pytest

from tools.asan_ontology import chat as base
from tools.asan_visitor.chat import CURRENT, PRESENTATION, VisitorWriter, strip_reference_parentheses
from tools.asan_visitor.source_request import SourceRequest


@pytest.mark.parametrize('before,after', [
    ('현재 자리로 이전하게 된 것입니다. (id: 41)', '현재 자리로 이전하게 된 것입니다.'),
    ('처음 빵을 팔던 가게는 도장포 뒤였어요. (id: 4, id: 5)', '처음 빵을 팔던 가게는 도장포 뒤였어요.'),
    ('선비 놀음을 했다고 회상합니다 (8).', '선비 놀음을 했다고 회상합니다.'),
    ('“옛날 이야기”라고 합니다 (12)”', '“옛날 이야기”라고 합니다”'),
    ('읍내장의 장날(매달 4, 9, 14, 19, 24, 29일)', '읍내장의 장날(매달 4, 9, 14, 19, 24, 29일)'),
    ('누각을 다시 세웠습니다 (1819)', '누각을 다시 세웠습니다 (1819)'),
    ('옛 관아였습니다 (미검수 OCR 판독)', '옛 관아였습니다'),
    ('옛 관아였습니다 (미검수 OCR 판독, 사진 캡션).', '옛 관아였습니다.'),
    ('번호 (3)이 먼저 나옵니다.', '번호 (3)이 먼저 나옵니다.'),
])
def test_strip_reference_parentheses(before, after):
    assert strip_reference_parentheses(before) == after


@pytest.mark.parametrize('before,after', [
    ('…했습니다 (id:41) (id:42).', '…했습니다.'),
    ('했습니다 (id:41) (id:42)', '했습니다'),
    ('했습니다 (ID: 41).', '했습니다.'),
    ('했습니다 (id 41).', '했습니다.'),
    ('했습니다 (id:41, 42).', '했습니다.'),
    ('했습니다 (id: 41, id: 42).', '했습니다.'),
    ('했습니다 [id: 41].', '했습니다.'),
    ('했습니다 ［id:41］.', '했습니다.'),
    ('했습니다 （id:41）.', '했습니다.'),
    ('했습니다 (출처 3).', '했습니다.'),
    ('했습니다 (근거 2).', '했습니다.'),
    ('했습니다 (자료 1)', '했습니다'),
    ('했습니다. (id:41) (id:42)', '했습니다.'),
    ('했습니다 (id:41). (id:42)', '했습니다.'),
    ('앞 문장입니다 (id:1). 뒤 문장입니다 (id:2).', '앞 문장입니다. 뒤 문장입니다.'),
    ('앞 문장입니다. (id:1) 뒤 문장입니다. (id:2)', '앞 문장입니다. 뒤 문장입니다.'),
    ('앞 문장입니다 (출처 1)! 뒤 문장입니까 (id:2)?', '앞 문장입니다! 뒤 문장입니까?'),
    ('1970년대 (1970년대) 이야기입니다 (id:3).', '1970년대 (1970년대) 이야기입니다.'),
    ('이곳에 약 (약 30명)이 살았습니다.', '이곳에 약 (약 30명)이 살았습니다.'),
    ('그곳은 옛 터였습니다 (1970년대).', '그곳은 옛 터였습니다 (1970년대).'),
    ('인원은 (약 30명)', '인원은 (약 30명)'),
    ('여기는 (현 영인면사무소)', '여기는 (현 영인면사무소)'),
    ('여기는 (토정관).', '여기는 (토정관).'),
    ('시위는 (3·1운동).', '시위는 (3·1운동).'),
    ('자료 (출처: 향토지).', '자료 (출처: 향토지).'),
])
def test_strip_variants_and_keeps_content_parentheses(before, after):
    assert strip_reference_parentheses(before) == after


def test_no_stray_spaces_after_strip():
    out = strip_reference_parentheses('A입니다 (id:1) (id:2). B입니다 [id: 3].')
    assert '  ' not in out and ' .' not in out


ROW_TEXT = '이 길이 시장 기능을 했었고 사람들이 모였다'
DRAFT = {'action': 'answer', 'missing': '', 'clarification': '',
         'claims': [{'text': '이 길이 시장 역할을 했습니다.', 'support': [{'ref': 1, 'quote': '이 길이 시장 기능을 했었고'}]}]}


def make_row(status):
    return {'evidence_id': 'EV1', 'revision_id': 'R1', 'source_id': 'S1', 'source_kind': 'public_catalog',
            'role': 'document', 'speaker': None, 'citation_status': status, 'status': 'indexed',
            'text': ROW_TEXT, 'start': 100, 'end': 100 + len(ROW_TEXT), 'locator': {}, 'title': '기록'}


class Retriever:
    def __init__(self, row):
        self.row = row

    def resolve(self, evidence_id, start, end):
        offset = start - self.row['start']
        return {**self.row, 'start': start, 'end': end, 'text': self.row['text'][offset:offset + end - start]}


@pytest.mark.parametrize('status', ['unreviewed_ocr', 'caption_only', 'instrument_only', 'editorial_only'])
def test_items_keep_status_without_note(status):
    row = make_row(status)
    items = base._items(DRAFT, [row], Retriever(row))
    assert len(items) == 1
    assert items[0]['answer'] == DRAFT['claims'][0]['text']
    assert items[0]['quotes'][0]['citation_status'] == status
    assert items[0]['quotes'][0]['label'] == base._LABELS[status]


class Backend:
    def generate_json(self, messages, schema, max_tokens):
        if schema is PRESENTATION:
            out = {'request': 'text', 'map': 'none', 'photo': 0}
        else:
            out = {'action': 'answer', 'missing': '', 'clarification': '', 'claims': [
                {'text': '지금 자리로 옮겼습니다. (id: 41)', 'support': [{'ref': 1, 'quote': '본문1'}]}]}
        return json.dumps(out, ensure_ascii=False), 'stop'


def test_writer_strips_reference_parentheses():
    data = {'question': '언제 옮겼어?', 'recent_dialogue': [], 'oral_episodes': [], 'sources': [
        {'metadata': {'role': 'document', 'use': 'source_document', 'kind': 'public_catalog',
                      'source': 'source1', 'speaker': None, 'title': '기록'},
         'spans': [{'text': '본문1', 'ref': 1, 'label': '구간'}]}]}
    state = {'photos': [], 'media': [], 'regular_refs': 1, 'scene_refs': [[]], 'scene_ids': [set()],
             'scene_texts': [''], 'document_refs': [1], 'document_names': {1: []}, 'previous_turns': [],
             'photo_refs': {}, 'families': {1: 'public_record'}, 'scope': SourceRequest((), (), '', 0)}
    token = CURRENT.set(state)
    try:
        content, _ = VisitorWriter(Backend()).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    claims = json.loads(content)['claims']
    assert [c['text'] for c in claims] == ['지금 자리로 옮겼습니다.']


def run_writer(draft):
    class B:
        def generate_json(self, messages, schema, max_tokens):
            return json.dumps(draft, ensure_ascii=False), 'stop'
    data = {'question': '질문', 'recent_dialogue': [], 'oral_episodes': [], 'sources': [
        {'metadata': {'role': 'document', 'use': 'source_document', 'kind': 'public_catalog',
                      'source': 'source1', 'speaker': None, 'title': '기록'},
         'spans': [{'text': '본문1', 'ref': 1, 'label': '구간'}]}]}
    state = {'photos': [], 'media': [], 'regular_refs': 1, 'scene_refs': [[]], 'scene_ids': [set()],
             'scene_texts': [''], 'document_refs': [1], 'document_names': {1: []}, 'previous_turns': [],
             'photo_refs': {}, 'families': {1: 'public_record'}, 'scope': SourceRequest((), (), '', 0)}
    token = CURRENT.set(state)
    try:
        content, _ = VisitorWriter(B()).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    return json.loads(content)


def test_writer_strips_clarification_and_missing():
    out = run_writer({'action': 'clarify', 'missing': '', 'claims': [],
                      'clarification': '어느 장소를 말씀하시나요 (id: 3)?'})
    assert out['clarification'] == '어느 장소를 말씀하시나요?'


def test_display_answer_strips_term_explanation():
    from tools.asan_visitor.chat import display_answer
    result = {'retrieval_trace': {}, 'answer': '', 'items': []}
    turn = {'media': [], 'term_explanation': {'answer': '도장포는 도장을 새기던 곳입니다 (id: 5).', 'term': 'x'}}
    session = {'turns': [{}]}
    display_answer(result, turn, session)
    assert result['answer'] == '도장포는 도장을 새기던 곳입니다.'
    assert session['turns'][-1]['answer'] == '도장포는 도장을 새기던 곳입니다.'


QUOTE_KEPT = [
    '기록에는 이렇게 적혀 있어요. “아산현 호구는 다음과 같다 (3)”',
    '기록에는 “호수 (12)”.',
    '기록에는 “옛 관아였다 (사진 캡션)” 라고 해요.',
    '기록에는 “옛 관아였다 (id:41)”.',
    "기록에는 '호수 (12)' 라고 해요.",
    '기록에는 「호수 (12)」 라고 해요.',
]
TAGS_REMOVED = [
    ('제방을 쌓았고 (id:41), 다리도 놓았어요 (id:42).', '제방을 쌓았고, 다리도 놓았어요.'),
    ('이 내용(id:41)은 맞아요.', '이 내용은 맞아요.'),
    ('했어요 (근거 2)라고 해요.', '했어요라고 해요.'),
    ('했어요 (id:41) 😊', '했어요 😊'),
    ('했어요（id：41）。', '했어요。'),
    ('했어요 (ref 3).', '했어요.'),
    ('했어요 (ref: 3, 4).', '했어요.'),
    ('했어요 (id=41).', '했어요.'),
    ('했어요 (ids: 41, 42).', '했어요.'),
    ('했어요 (id:41-43).', '했어요.'),
    ('했어요 (id:41~43).', '했어요.'),
    ('했어요 (id:41; id:42).', '했어요.'),
    ('했어요 (id:1234).', '했어요.'),
    ('했어요 (출처 3번).', '했어요.'),
    ('했어요 (#3).', '했어요.'),
    ('했어요 (참고 3).', '했어요.'),
    ('했어요 【출처 3】.', '했어요.'),
    ('했어요 〔id:3〕.', '했어요.'),
    ('했어요 (id: ASAN1RI-ADMIN).', '했어요.'),
    ('했어요 (id: SRC003-SEG000623).', '했어요.'),
    ('했어요 (id: 그 주민).', '했어요.'),
    ('했어요 (근거: id 41).', '했어요.'),
    ('했어요 ((id:4)).', '했어요.'),
    ('했어요 (id:41) .', '했어요.'),
    ('- 첫째 항목 (id:1)\n- 둘째 항목 (id:2)', '- 첫째 항목\n- 둘째 항목'),
    ('(id:1) 첫 문장입니다.\n  (id:2) 둘째입니다.', '첫 문장입니다.\n  둘째입니다.'),
    ('했어요 (출처: 향토지).', '했어요 (출처: 향토지).'),
    ('했어요 (id값 설명).', '했어요 (id값 설명).'),
]
NOTES = [
    ('옛 관아였습니다 (미검수 OCR 판독 · 12쪽).', '옛 관아였습니다.'),
    ('옛 관아였습니다 (사진 캡션, 3쪽)\n다음 줄', '옛 관아였습니다\n다음 줄'),
    ('옛 관아였습니다 (조사 양식). 다음 문장.', '옛 관아였습니다. 다음 문장.'),
    ('옛 관아였습니다. (편집 기록) 다음 문장.', '옛 관아였습니다. 다음 문장.'),
    ('옛 관아였습니다 (미검수 OCR 판독) 라고 해요.', '옛 관아였습니다 (미검수 OCR 판독) 라고 해요.'),
]
BARE = [
    ('그렇게 전해져요 (3).', '그렇게 전해져요.'),
    ('가구 수는 1반(12), 2반(15), 3반(9).', '가구 수는 1반(12), 2반(15), 3반(9).'),
    ('아산리 (1), 신화리 (2), 강청리 (3)', '아산리 (1), 신화리 (2), 강청리 (3)'),
    ('방은 세 칸(3)', '방은 세 칸(3)'),
    ('인구는 300명(1970)이었어요 (100)', '인구는 300명(1970)이었어요 (100)'),
    ('전화번호는 (041)', '전화번호는'),
]
CONTENT = ['(1970년대)', '(약 30명)', '(현 영인면사무소)', '(토정관)', '(3·1운동)', '(1973년)', '(2통)',
           '(523-29번지)', '(주민 3명)', '(제2권 45쪽)', '(41세)']


@pytest.mark.parametrize('text', QUOTE_KEPT)
def test_quoted_text_is_never_altered(text):
    assert strip_reference_parentheses(text) == text


@pytest.mark.parametrize('before,after', TAGS_REMOVED + NOTES + BARE)
def test_round_two_rules(before, after):
    assert strip_reference_parentheses(before) == after


@pytest.mark.parametrize('content', CONTENT)
def test_content_parentheses_unchanged(content):
    for text in (f'그곳{content}은 컸어요.', f'그곳은 컸어요 {content}.', f'그곳은 컸어요 {content}'):
        assert strip_reference_parentheses(text) == text


def test_tag_outside_quote_goes_while_quote_stays():
    assert strip_reference_parentheses('“호수 (12)”라고 해요 (id:3).') == '“호수 (12)”라고 해요.'


def test_scene_excerpt_fallback_claim_is_not_stripped():
    excerpt = '이야기를 했어요 (id:41) 정말로요 (3)'

    class B:
        def generate_json(self, messages, schema, max_tokens):
            return json.dumps({'action': 'answer', 'missing': '', 'clarification': '', 'claims': []}), 'stop'
    from tools.asan_visitor import scenes
    from tools.asan_visitor.test_scene_scope import SCENE_ID, group
    src = group(2, True)
    src['spans'][0]['text'] = excerpt
    scope = SourceRequest((), (), '', 2)
    scope = SimpleNamespaceScope(scope)
    data = {'question': '이야기해 줘', 'recent_dialogue': [], 'oral_episodes': [], 'sources': [src]}
    scene_refs = [[] for _ in range(5)]
    scene_refs[1] = [src['spans'][0]['ref']]
    state = {'photos': [], 'media': [], 'regular_refs': 5, 'scene_refs': scene_refs,
             'scene_ids': [set() for _ in range(5)], 'scene_texts': ['' for _ in range(5)],
             'document_refs': [], 'document_names': {}, 'previous_turns': [], 'photo_refs': {},
             'families': {src['spans'][0]['ref']: 'project_interview'}, 'scope': scope}
    token = CURRENT.set(state)
    try:
        content, _ = VisitorWriter(B()).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    claims = json.loads(content)['claims']
    assert claims and excerpt in claims[0]['text']


@pytest.mark.parametrize('excerpt', [
    '그분이 “좋았다” 하고 말씀하셨어요 (3)',
    '그때 사진을 보여 주셨어요 (사진 캡션)',
    '이야기를 했어요” 라고 하시고 (id:41) 웃으셨어요 (3)',
])
def test_verbatim_fallback_claim_is_byte_identical(excerpt):
    from tools.asan_visitor.test_scene_scope import group

    class B:
        def generate_json(self, messages, schema, max_tokens):
            return json.dumps({'action': 'answer', 'missing': '', 'clarification': '', 'claims': []}), 'stop'
    src = group(2, True)
    src['spans'][0]['text'] = excerpt
    scope = SimpleNamespaceScope(SourceRequest((), (), '', 2))
    data = {'question': '이야기해 줘', 'recent_dialogue': [], 'oral_episodes': [], 'sources': [src]}
    scene_refs = [[] for _ in range(5)]
    scene_refs[1] = [2]
    state = {'photos': [], 'media': [], 'regular_refs': 5, 'scene_refs': scene_refs,
             'scene_ids': [set() for _ in range(5)], 'scene_texts': ['' for _ in range(5)],
             'document_refs': [], 'document_names': {}, 'previous_turns': [], 'photo_refs': {},
             'families': {2: 'project_interview'}, 'scope': scope}
    token = CURRENT.set(state)
    try:
        content, _ = VisitorWriter(B()).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    claims = json.loads(content)['claims']
    assert [c['text'] for c in claims] == ['인터뷰에서 한 주민이 이렇게 회고했어요. “' + excerpt + '”']


def SimpleNamespaceScope(scope):
    from dataclasses import replace
    return replace(scope, content='recollection', open_subject=True)


@pytest.mark.parametrize('text', ['앞 \ue000 뒤 (id:1)', '\ue0007\ue001 (id:1)', '표시 \ue002 (id:1).', '“a”\ue001'])
def test_text_with_sentinel_characters_is_returned_unchanged(text):
    assert strip_reference_parentheses(text) == text


def test_internal_failure_returns_original_text(monkeypatch):
    from tools.asan_visitor import chat

    def boom(text):
        raise RuntimeError('x')
    monkeypatch.setattr(chat, '_strip_tags', boom)
    assert strip_reference_parentheses('했어요 (id:1).') == '했어요 (id:1).'
