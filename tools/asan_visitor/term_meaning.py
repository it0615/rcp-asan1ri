"""Explain an ordinary expression used by the guide without inventing a village source."""
from tools.asan_ontology import chat as archive
from tools.asan_ontology_followup.chat import STAGE


SCHEMA = archive._object({
    'kind': {'enum': ['ordinary_expression', 'needs_record']},
    'explanation': {'type': 'string'},
})
INSTRUCTION = """당신은 한국어 낱말 풀이 도우미입니다. expression은 방금 안내자가 사용한 표현, usage는 그 표현을 쓴 문장입니다.
방문객이 물은 일반어에는 ordinary_expression을 고르고 그 통상적인 뜻을 일상적인 한국어 한 문장으로 답하세요.
예를 들어 ‘길목’의 뜻을 물으면 “사람들이 오가는 길에서 다른 길로 이어지거나 꼭 지나게 되는 곳이에요.”처럼 풉니다.
풀이에는 그 말에 꼭 필요한 특징만 쓰세요. 흔히 보이는 예나 전형적인 위치·시설·도구가 반드시 있어야 한다는 식으로 뜻을 좁히지 마세요.
사용 문장은 여러 뜻 가운데 맞는 뜻을 고르는 단서입니다. 그 문장에 사전 정의가 따로 적혀 있을 필요는 없습니다.
주민의 말로 돌리거나 그때의 사건을 다시 서술하지 말고 낱말만 설명하세요.
특정 장소나 사람을 식별하거나 명칭의 유래처럼 별도 조사할 내용을 묻는 경우에는 needs_record입니다."""


def explain(backend, scope, question, history):
    if scope.content != 'term_meaning' or scope.constrained:
        return None
    term = scope.topic.strip()
    if not term or len(term) > 60:
        return None
    for number, turn in reversed(list(enumerate(history, 1))):
        if number < len(history) and term not in question:
            return None
        usage = turn.get('answer', '')
        if term in usage:
            break
    else:
        return None
    marker = STAGE.set('term_meaning')
    try:
        result = archive._generate(backend, INSTRUCTION, {
            'question': question, 'expression': term, 'usage': usage,
        }, SCHEMA, 128)
    finally:
        STAGE.reset(marker)
    explanation = result['explanation'].strip()
    if result['kind'] != 'ordinary_expression' or not explanation or explanation in usage:
        return None
    return {'term': term, 'usage_turn': number, 'answer': explanation,
            'origin': 'guide_language_explanation'}
