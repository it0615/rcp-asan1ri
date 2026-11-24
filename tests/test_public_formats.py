import csv
import io
import json

import pytest

from tools.persona_chat.public_formats import format_reply, requested_format


@pytest.mark.parametrize(('message', 'expected'), [
    ('여민루의 주소와 지정일을 표 형식으로 정리해 주세요.', 'table'),
    ('아산1리 반 이름을 두 열짜리 표로 적어 주세요.', 'table'),
    ('비석군의 내용을 목록으로 알려줘.', 'list'),
    ('표 말고 항목별로 정리해 주세요.', 'list'),
    ('오래된 기록을 CSV 파일로 내려받고 싶어요.', 'csv'),
    ('출처와 함께 JSON으로 제공해 줘.', 'json'),
    ('표로 정리하지 말고 원래 말투대로 알려 주세요.', None),
    ('CSV와 JSON 파일은 무슨 차이가 있나요?', None),
    ('공고에서 시설을 표로 정리했는지 알려 주세요.', None),
    ('공고에서 시설을 표로 적었는지 알려 주세요.', None),
    ('공고에 표로 정리된 내용이 있어요?', None),
    ('“표로 정리해 주세요”라는 표현을 더 자연스럽게 고쳐 주세요.', None),
    ('지도에서 위치를 보여주세요.', None),
    ('사진을 보여주세요.', None),
])
def test_requested_format_is_an_affirmative_output_instruction(message, expected):
    assert requested_format(message) == expected


def _answer(message):
    return {'status': 'answer', 'message': message, 'retrieved_source_ids': ['private-internal-id'],
            'sources': [{'id': 'public-id', 'title': '시설 안내', 'publisher': '공공기관',
                         'url': 'https://www.asan.go.kr/guide', 'quote': '내부 데이터로 취급하는 필드'}]}


def test_table_preserves_dates_decimals_and_attributed_quotes():
    message = ('공고일은 2005. 10. 28.이고 길이는 2.5m예요. '
               '아산시가 “방문할 수 있나요? 입구는 앞쪽이에요.”라고 안내했어요.\n'
               '출입 주소는 No. 12 (A. 구역)예요.')
    reply = format_reply(_answer(message), 'table')
    assert reply['type'] == 'table'
    assert reply['columns'] == ['번호', '내용']
    assert reply['rows'] == [
        ['1', '공고일은 2005. 10. 28.이고 길이는 2.5m예요.'],
        ['2', '아산시가 “방문할 수 있나요? 입구는 앞쪽이에요.”라고 안내했어요.'],
        ['3', '출입 주소는 No. 12 (A. 구역)예요.'],
    ]
    assert reply['sources'] == [{'title': '시설 안내', 'publisher': '공공기관',
                                 'url': 'https://www.asan.go.kr/guide'}]


def test_list_keeps_answer_and_qualification():
    reply = format_reply(_answer('도로명 주소는 여민루길 20이에요.\n\n운영 시간은 공개 자료에서 확인하기 어려워요.'), 'list')
    assert reply['type'] == 'list'
    assert reply['items'] == ['도로명 주소는 여민루길 20이에요.', '운영 시간은 공개 자료에서 확인하기 어려워요.']


def test_table_keeps_evidence_with_its_structured_answer_item():
    result = _answer('공식 설명과 주민 구술이에요.')
    official, = result['sources']
    oral = {'id': 'RCP-A-' + '1' * 16, 'title': '주민 구술 발췌', 'publisher': '기억이음',
            'url': '/asan/archive/e/RCP-A-' + '1' * 16}
    result['sources'].append(oral)
    result['answer_items'] = [
        {'label': '공식 기록', 'text': '공개 안내에 적혀 있어요.', 'sources': [official]},
        {'label': '주민 구술', 'text': '구술에서 이렇게 회상했어요.', 'sources': [oral]},
    ]
    table = format_reply(result, 'table')
    assert table['columns'] == ['항목', '내용']
    assert [row[0] for row in table['rows']] == ['공식 기록', '주민 구술']
    assert [[source['id'] for source in row] for row in table['row_sources']] == [['public-id'], [oral['id']]]


def test_csv_quotes_formula_prefix_and_keeps_provenance_separate():
    result = _answer('=SUM(1,2) 같은 표기예요.\n두 번째 줄이에요.')
    result['sources'][0]['title'] = '\t+일반 안내'
    reply = format_reply(result, 'csv')
    assert reply['type'] == 'download' and reply['filename'].endswith('.csv')
    rows = list(csv.reader(io.StringIO(reply['text'].removeprefix('\ufeff'))))
    assert rows[0] == ['종류', '답변', '출처 제목', '발행 기관', '출처 URL']
    assert rows[1] == ['답변', "'" + result['message'], '', '', '']
    assert rows[2] == ['출처', '', "'\t+일반 안내", '공공기관', 'https://www.asan.go.kr/guide']


def test_csv_protects_formula_prefix_after_non_ascii_whitespace():
    reply = format_reply(_answer('\u2003-123은 실측값이에요.'), 'csv')
    rows = list(csv.reader(io.StringIO(reply['text'].removeprefix('\ufeff'))))
    assert rows[1][1] == "'\u2003-123은 실측값이에요."


def test_json_does_not_include_internal_fields_or_add_claims():
    result = _answer('공고에는 계획으로 적혀 있어요.\n완료 여부는 확인되지 않아요.')
    reply = format_reply(result, 'json')
    assert reply['type'] == 'download' and reply['format'] == 'json'
    assert json.loads(reply['text']) == {'message': result['message'],
                                         'sources': [{'title': '시설 안내', 'publisher': '공공기관',
                                                      'url': 'https://www.asan.go.kr/guide'}]}


@pytest.mark.parametrize('status', ['unknown', 'out_of_scope', 'clarification', 'greeting'])
def test_nonanswer_does_not_get_a_format_card(status):
    result = _answer('시청 근처예요.')
    result['status'] = status
    assert format_reply(result, 'table') is None


def test_unattributed_answer_does_not_get_a_format_card():
    result = _answer('시청 근처예요.')
    result['sources'] = []
    assert format_reply(result, 'csv') is None
