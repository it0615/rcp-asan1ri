import pytest

from tools.persona_chat.public_requests import media_request_parts, split_public_requests


@pytest.mark.parametrize(('question', 'prose', 'media'), [
    (
        '여민루가 예전에 무슨 곳인지 설명하고 사진이랑 지도를 보여줘.',
        '여민루가 예전에 무슨 곳인지 설명해 주세요.',
        '사진이랑 지도를 보여줘.',
    ),
    (
        '여민루 옛 쓰임을 소개하고 아산향교 건물 사진도 보여 주세요.',
        '여민루 옛 쓰임을 소개해 주세요.',
        '아산향교 건물 사진도 보여 주세요.',
    ),
    (
        '여민루 사진이 보고 싶은데 옛 역할도 알려줘.',
        '여민루 사진이 보고 싶은데.',
        '옛 역할도 알려줘.',
    ),
    (
        '여민루가 옛날에 뭐 하던 곳인지랑 사진을 같이 보여 주세요.',
        '여민루가 옛날에 뭐 하던 곳인지 알려 주세요.',
        '사진을 같이 보여 주세요.',
    ),
])
def test_fact_and_media_requests_keep_independent_clauses(question, prose, media):
    assert media_request_parts(question) == [prose, media]


@pytest.mark.parametrize('question', [
    '여민루의 역사는 설명하지 말고 사진이랑 지도를 보여줘.',
    '여민루 위치를 설명하고 나서 찍은 사진도 보여줘.',
    '“옛 쓰임을 설명하고 사진을 보여줘”라고 쓴 문장을 읽어 줘.',
    '여민루를 설명하고 지도자에 대해서도 알려줘.',
])
def test_media_connector_ignores_negation_narration_quotes_and_substrings(question):
    assert media_request_parts(question) == [question]


def test_item_count_and_address_are_independent_questions():
    question = '아산리 비석군은 비석이 몇 기예요? 도로명 주소를 알려주세요.'
    name = '아산리 비석군'
    assert split_public_requests(question, lambda text: {name} if name in text else set()) == (
        '아산리 비석군은 비석이 몇 기예요?', '아산리 비석군 도로명 주소를 알려주세요.')
    navigation = '아산리 비석군에는 비석이 몇 기나 있어요? 내비에 넣을 주소'
    assert split_public_requests(navigation, lambda text: {name} if name in text else set()) == (
        '아산리 비석군에는 비석이 몇 기나 있어요?', '아산리 비석군 내비에 넣을 주소')
