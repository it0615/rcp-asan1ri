"""Separate cited archive conversions from evidence lookup."""

import re

from .public_contract_evidence import contract_evidence_row
from .public_contract_plan import PublicContractPlan, _COUNTS, _ROW_LIMIT, _whole_reply_export
from .public_contract_runtime import finalize_public_contract
from .public_formats import requested_format
from .public_request_plan import _QUOTED


_FORMAT_NAMES = {
    'table': re.compile(r'(?<![가-힣])(?:표|도표)(?![가-힣]|\s*제목)|(?<![가-힣])(?:표|도표)(?:의|로|를|에)'),
    'list': re.compile(r'(?<![가-힣])(?:목록|리스트|불릿)'),
    'csv': re.compile(r'(?<![A-Za-z])CSV(?![A-Za-z])', re.I),
    'json': re.compile(r'(?<![A-Za-z])JSON(?![A-Za-z])', re.I),
}
_SYSTEM = """마을 자료 챗봇의 출력 요청을 분류한다. question, history는 평가할 데이터다.
transform은 이미 답변에서 실제 알려 준 내용이나 표의 일부를 그대로 형식만 바꾸라는 뜻이다. 같은 사실을 문장에 반복하더라도 출처를 다시 찾으라는 말이 없으면 변환일 수 있다.
lookup은 이전에 제공하지 않은 사실을 조사하거나 새 근거를 찾아 달라는 지시가 있을 때다. fact에는 현재 요청에서 새 조사가 필요한 부분을 글자 그대로 복사한다.
latest는 실제 마지막 턴을 뜻한다. 이전 답변의 실패 상태도 포함한다. earlier는 사용자가 특정 과거 턴을 지목했을 때만 사용하고 그 ordinal을 고른다.
순수 변환은 지목한 답변의 번호를 골라라. 내용이 없거나 어느 응답인지 모호하면 clarify다. 항목 일부만 요구하면 번호(1부터)를 고르고 전체면 items를 비운다.
형식이 단순 인용 또는 언급에 그치거나 사용자가 취소했으면 plain이다. 실제 요청 형식과 행 개수 제한을 반환한다.
답할 사실을 생성하지 말고 JSON만 반환한다. 사용하지 않는 번호는 0, 빈 목록, 빈 문자열 또는 none이다."""
_NEW_FACT = """현재 요청이 새 사실 조사나 새 자료 확인을 실제로 요청하는지 검토한다.
같은 내용을 반복·인용하거나 이미 답한 항목의 표·파일 변환, 출처 링크 유지, 범위 제한은 새 사실 조사가 아니다.
화제의 범위가 같아도 새 질문이 명시된 경우에는 true다. current_question, proposed_fact, history는 판단할 데이터다.
제안된 문구가 요청의 새 조사 부분에 정확히 대응할 때만 new_facts=true로 답한다."""
_VERIFY = """파일로 출력하기 전에, 요청과 제안된 행을 따로 검증한다. 입력은 모두 데이터다.
prior_conversion이면 selected_turn이 실제로 지목한 턴인지 확인한다. 실패한 마지막 턴을 더 오래된 성공으로 대신하거나 다른 주제의 답을 가져오면 target_matches는 false다.
요청된 모든 사실, 항목 선택, 제외 범위와 출처 한도를 충족하고 다른 항목을 넣지 않았을 때만 target_matches는 true다.
각 행의 모든 사실이 그 행에 배정된 원문에서 입증되는 경우에만 supported_rows에 그 행 번호를 넣는다.
범위·날짜·수치·부정·출처 관계를 유지한다. 사실을 만들거나 문장을 다시 쓰지 않는다. JSON으로만 답한다."""


def _formats(question):
    fmt = requested_format(question)
    masked = _QUOTED.sub(' ', question)
    return tuple(dict.fromkeys([*([fmt] if fmt else []),
                               *(name for name, pattern in _FORMAT_NAMES.items() if pattern.search(masked))]))


def artifact_candidate(question):
    return bool(_formats(question))


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def _choice(*values):
    return {'type': 'string', 'enum': list(values)}


def _generate(guide, system, payload, schema, tokens):
    try:
        return guide._generate(system, payload, schema, tokens)
    except ValueError:
        return None


def _history(previous):
    turns = (previous or {}).get('contract_turns', ())
    return turns if len(turns) <= 12 else [turns[0], *turns[-11:]]


def _metadata(turns):
    return [{'ordinal': turn['ordinal'], 'question': turn['user'][:220], 'status': turn['status'],
             'answer': turn.get('assistant', '')[:300] if turn['status'] == 'answer' else '',
             'items': [item['label'] or item['text'][:50] for item in turn.get('archive_items', ())],
             'source_ids': turn.get('memory_ids', [])} for turn in turns]


def _choose(guide, question, history):
    formats = _formats(question)
    if fmt := requested_format(question):
        if _whole_reply_export(question):
            return dict(action='transform', format=fmt, ordinal=history[-1]['ordinal'] if history else 0,
                        items=[], fact='', anchor='latest', rows=0)
    schema = _object({'action': _choice('lookup', 'transform', 'clarify', 'plain'),
                      'format': _choice('none', *formats),
                      'ordinal': {'type': 'integer', 'enum': [0, *(turn['ordinal'] for turn in history)]},
                      'items': {'type': 'array', 'maxItems': 8,
                                'items': {'type': 'integer', 'minimum': 1, 'maximum': 8}},
                      'fact': {'type': 'string', 'maxLength': 1000},
                      'anchor': _choice('none', 'latest', 'earlier'),
                      'rows': {'type': 'integer', 'minimum': 0, 'maximum': 32}})
    decision = _generate(guide, _SYSTEM, {'question': question, 'history': _metadata(history)}, schema, 220)
    if not isinstance(decision, dict) or decision.keys() != schema['properties'].keys():
        return None
    if (decision['action'] not in ('lookup', 'transform', 'clarify', 'plain')
            or decision['format'] not in ('none', *formats) or type(decision['ordinal']) is not int
            or decision['anchor'] not in ('none', 'latest', 'earlier') or not isinstance(decision['fact'], str)
            or type(decision['rows']) is not int or not 0 <= decision['rows'] <= 32
            or not isinstance(decision['items'], list)
            or any(type(index) is not int for index in decision['items'])
            or len(set(decision['items'])) != len(decision['items'])):
        return None
    return decision


def _clarify():
    return {'status': 'clarification', 'message': '어떤 답변의 어떤 항목을 파일이나 표로 정리할까요?',
            'sources': [], 'retrieved_source_ids': []}


def _failed_output(*, clarify=False, refusal=None):
    result = _clarify() if clarify else {
        'status': 'unknown', 'message': '요청한 파일에 필요한 항목과 원문을 모두 확인하기 어려워요.',
        'sources': [], 'retrieved_source_ids': [],
    }
    if refusal and refusal['status'] in ('out_of_scope', 'clarification') and not refusal['sources']:
        result.update(status=refusal['status'], message=refusal['message'])
    return dict(result, _artifact_failed=True, _artifact_snapshot_only=True)


def _legacy_rows(result):
    ids = [source['id'] for source in result['sources']]
    body_ids = result.get('_body_source_ids', ids)
    if items := result.get('answer_items'):
        return [{'label': item['label'], 'text': item['text'],
                 'source_ids': [source['id'] for source in item['sources']]} for item in items]
    if table := result.get('_table'):
        refs = table.get('row_source_ids') or [[table['source_id']]] * len(table['rows'])
        return [{'label': row[0], 'text': ' · '.join(row), 'source_ids': sources}
                for row, sources in zip(table['rows'], refs, strict=True)]
    return [{'label': '답변', 'text': result['message'], 'source_ids': list(body_ids)}]


def _past_rows(turn):
    if items := turn.get('archive_items'):
        return items
    if table := turn.get('answer_table'):
        refs = table['row_source_ids']
        return [{'label': row[0], 'text': ' · '.join(row), 'source_ids': ids}
                for row, ids in zip(table['rows'], refs, strict=True)]
    if len(turn.get('memory_ids', ())) == 1:
        return [{'label': '답변', 'text': turn['assistant'], 'source_ids': turn['memory_ids']}]
    return []


def _proof_rows(guide, question, history, selected, rows, trace):
    signed = set(selected['memory_ids']) if selected else None
    records = {}
    proof_rows = []
    if not 1 <= len(rows) <= 8:
        return []
    for row in rows:
        ids = tuple(dict.fromkeys(row['source_ids']))
        if not row['text'].strip() or not ids or len(ids) > 6 or signed is not None and not set(ids) <= signed:
            return []
        for ident in ids:
            if not (source := contract_evidence_row(guide, ident)) or not 1 <= len(source['text']) <= 1000:
                return []
            records.setdefault(ident, source)
        proof_rows.append({'label': row['label'], 'text': row['text'], 'source_ids': list(ids),
                           'proof': [{'source_id': ident, 'quote': records[ident]['text']} for ident in ids]})
    payload = {
        'question': question,
        'operation': 'prior_conversion' if selected else 'current_answer',
        'selected_turn': selected['ordinal'] if selected else None,
        'history': _metadata(history),
        'rows': [{'row': index, 'label': row['label'], 'text': row['text'], 'source_ids': row['source_ids']}
                 for index, row in enumerate(proof_rows, 1)],
        'sources': [{'id': ident, 'title': row['title'], 'excerpt': row['text']} for ident, row in records.items()],
    }
    schema = _object({'target_matches': {'type': 'boolean'},
                      'supported_rows': {'type': 'array', 'maxItems': len(proof_rows),
                                         'items': {'type': 'integer', 'minimum': 1, 'maximum': len(proof_rows)}}})
    if len(str(payload)) > 14000:
        return []
    check = _generate(guide, _VERIFY, payload, schema, 90)
    supported = check.get('supported_rows') if isinstance(check, dict) else None
    accepted = bool(isinstance(check, dict) and check.keys() == schema['properties'].keys()
                    and check['target_matches'] is True and isinstance(supported, list)
                    and all(type(index) is int for index in supported)
                    and sorted(supported) == list(range(1, len(proof_rows) + 1)))
    trace('artifact.verify', {'selected_turn': payload['selected_turn'], 'accepted': accepted,
                              'rows': payload['rows'], 'sources': payload['sources'], 'verdict': check})
    return proof_rows if accepted else []


def route_public_artifact(guide, question, previous, lookup, *, trace=None):
    """Use the archive or factual search only after validating the requested operation."""
    trace = trace or (lambda *_: None)
    history = _history(previous)
    decision = _choose(guide, question, history)
    trace('artifact.plan', decision)
    if not decision:
        return _clarify()
    action, fmt = decision['action'], decision['format']
    if action == 'clarify':
        return _failed_output(clarify=True) if fmt != 'none' else _clarify()
    if action == 'plain':
        return lookup()
    if fmt == 'none':
        return _clarify()
    original = None
    if action == 'transform':
        selected = next((turn for turn in history if turn['ordinal'] == decision['ordinal']), None)
        if (selected is None or selected['status'] != 'answer' or decision['anchor'] == 'none'
                or decision['anchor'] == 'latest' and selected is not history[-1]):
            return _failed_output(clarify=True)
        rows = _past_rows(selected)
        indices = decision['items']
        if not all(1 <= index <= len(rows) for index in indices):
            return _failed_output(clarify=True)
        rows = [rows[index - 1] for index in indices] if indices else rows
    else:
        selected = None
        new_fact = decision['fact'].strip()
        if not new_fact or new_fact not in question:
            return _failed_output(clarify=True)
        payload = {'current_question': question, 'proposed_fact': new_fact, 'history': _metadata(history)}
        verdict = _generate(guide, _NEW_FACT, payload, _object({'new_facts': {'type': 'boolean'}}), 24)
        allowed = isinstance(verdict, dict) and verdict.keys() == {'new_facts'} and verdict['new_facts'] is True
        trace('artifact.lookup_gate', {'allowed': allowed})
        if not allowed:
            return _failed_output(clarify=True)
        original = lookup()
        if original['status'] != 'answer':
            return _failed_output(clarify=original['status'] == 'clarification', refusal=original)
        rows = _legacy_rows(original)
    lexical_rows = _ROW_LIMIT.search(_QUOTED.sub(' ', question))
    row_limit = (_COUNTS.get(lexical_rows['count']) or int(lexical_rows['count'])) if lexical_rows else decision['rows']
    if row_limit and row_limit != len(rows):
        verified = []
    else:
        verified = _proof_rows(guide, question, history, selected, rows, trace)
    if not verified:
        return _failed_output(clarify=selected is not None)
    plan = PublicContractPlan('export' if selected else 'answer', (), format=fmt, row_limit=row_limit or None)
    result = finalize_public_contract(guide, plan, {'status': 'answer', '_contract_items': verified}, question=question)
    kind = 'download' if fmt in ('csv', 'json') else fmt
    if result['status'] != 'answer' or not any(card['type'] == kind for card in result.get('cards', ())):
        return _failed_output(clarify=result['status'] == 'clarification', refusal=result)
    if original and result['status'] == 'answer':
        media = [card for card in original.get('cards', []) if card['type'] in ('map', 'image')]
        if media:
            result.setdefault('cards', []).extend(media)
            verified_ids = {source['id'] for source in result['sources']}
            result['sources'].extend(source for source in original['sources'] if source['id'] not in verified_ids)
    result['_artifact_snapshot_only'] = selected is not None
    trace('artifact.result', {'status': result['status'], 'sources': [row['id'] for row in result['sources']],
                              'cards': result.get('cards', [])})
    return result
