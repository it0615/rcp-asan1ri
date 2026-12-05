import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from tools.asan_ontology import chat as base
from tools.asan_visitor import previous_quote, source_request
from tools.asan_visitor.anchor_row import anchors, find_rows, row_span
from tools.asan_visitor.chat import CURRENT, PRESENTATION, VisitorReferences, VisitorWriter
from tools.asan_visitor.source_request import SourceRequest

TABLE = '온양3동모종동285-22신호대기시간에 따른 차량정체영인면신화리523-29상시점멸신호로 위험온양5동용화동12-3시야 불량'


def test_anchors_in_question():
    assert anchors('영인면 신화리 523-29는 왜 올라갔나요? 모종동 285-22는요?') == ['523-29', '285-22']
    assert anchors('2019-2026년 계획') == []
    assert anchors('신화리 523-29 그리고 신화리 523-29') == ['523-29']
    assert anchors('523-29번지는 왜요?') == ['523-29']
    assert anchors('신화리 523-29 번지') == ['523-29']


def test_anchors_need_place_context():
    for text in ['1-2학년 때 이야기', '전화 041-541-2345', '2024-03-15 행사', '523-29 어디야?']:
        assert anchors(text) == [], text


def test_anchors_reject_unit_suffix_but_keep_lot_markers():
    assert anchors('우리 1-2학년 때 이야기') == []
    assert anchors('아산리 3-4명이 갔다') == []
    assert anchors('아산리 3-4 명 갔다') == []
    assert anchors('아산리 3-4 명 정도 갔다') == []
    assert anchors('신화리 523-29번지는요?') == ['523-29']
    assert anchors('영인면 신화리 523-29는 왜') == ['523-29']
    assert anchors('신화리 523-29에 뭐가 있나요?') == ['523-29']


@pytest.mark.parametrize('tail', [' 일대는', ' 일원', ' 대지는', ' 대로변', ' 등은', ' 위치가', ' 회전교차로는 왜 올라갔나요?',
                                  ' 차량정체', ' 차선', ' 개발', ' 시유지', ' 분할', ' 명의', ' 세대', ' 반대', ' 월세',
                                  ' 년도', ' 살던 곳', '는', '에', '번지는요?', ' 번지'])
def test_real_lot_tails_keep_anchor(tail):
    assert anchors('영인면 신화리 523-29' + tail) == ['523-29']


@pytest.mark.parametrize('tail', [' 일은', ' 시가', ' 일이', ' 차는', ' 대가', ' 분을', ' 반이', ' 명이'])
def test_spaced_unit_followed_by_particle_keeps_anchor(tail):
    assert anchors('신화리 523-29' + tail) == ['523-29']


@pytest.mark.parametrize('text', ['아산리 3-4 명', '아산리 3-4 명 정도 갔다', '아산리 3-4 명?', '아산리 3-4 일, 머물렀다'])
def test_spaced_whole_word_unit_rejects_anchor(text):
    assert anchors(text) == []


@pytest.mark.parametrize('text', ['우리 1-2학년 때', '아산리 3-4명이 갔다', '아산리 3-4 명', '우리 동 2-3년 전',
                                  '우리 마을 동 3-4시간', '아산리 5-6가구'])
def test_unit_tokens_reject_anchor(text):
    assert anchors(text) == []


def test_row_ends_at_bare_lot_after_place_suffix():
    real = ('영인면신화리523-29상시점멸신호로 위험온양5동용화2통용화동775GS자이아파트 입주 및 온양농협 대규모 점포 개점 시 '
            '차량 대폭증가예상(교통 체증)온양5동용화2통용화동1392GS자이아파트')
    start, end = row_span(real, '523-29')
    row = real[start:end]
    assert row == '영인면신화리523-29상시점멸신호로 위험온양5동용화2통용화동'
    assert 'GS자이아파트' not in row and '교통 체증' not in row and '상시점멸신호로 위험' in row


def test_row_holds_its_own_reason_only():
    start, end = row_span(TABLE, '523-29')
    row = TABLE[start:end]
    assert row.startswith('영인면신화리523-29상시점멸신호로 위험')
    assert '차량정체' not in row and '12-3' not in row and '시야 불량' not in row


def test_last_row_is_capped_by_text_end():
    start, end = row_span(TABLE, '12-3')
    assert TABLE[start:end].endswith('시야 불량') and end == len(TABLE)


def test_last_row_is_capped_at_120_after_anchor():
    text = '앞 설명77-8' + '가' * 300
    start, end = row_span(text, '77-8')
    assert start == text.index('77-8')
    assert end == start + len('77-8') + 120


def test_other_lot_not_in_question_ends_row():
    start, end = row_span(TABLE, '285-22')
    assert TABLE[start:end].endswith('차량정체영인면신화리')


def test_missing_anchor_and_longer_number():
    assert row_span(TABLE, '999-9') is None
    assert row_span('가1523-29나', '523-29') is None
    assert row_span('가523-299나', '523-29') is None


def make_index(records):
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.execute('CREATE TABLE record(id TEXT, kind TEXT, title TEXT, text TEXT, locator TEXT)')
    for ident, text in records.items():
        kind = 'audio' if ident.startswith('AUDIO') else 'public_catalog'
        db.execute('INSERT INTO record(id, kind, text) VALUES (?, ?, ?)', (ident, kind, text))
    return db


def test_find_rows_all_occurrences_and_two_anchors():
    twice = '갑523-29하나을523-29둘병285-22셋'
    index = make_index({'T1': TABLE, 'T2': twice, 'T3': '관련 없음'})
    found = find_rows(index, ['523-29', '285-22'])
    assert ('T1', *row_span(TABLE, '523-29')) in found
    assert ('T1', *row_span(TABLE, '285-22')) in found
    spans = [(s, e) for i, s, e in found if i == 'T2']
    assert len(spans) == 3 and spans[0][1] == twice.index('523-29', 5)
    assert not any(i == 'T3' for i, _, _ in found)
    assert find_rows(index, ['999-9']) == []


def test_find_rows_scans_only_document_kinds():
    index = make_index({'AUDIO-1': TABLE, 'T1': TABLE})
    assert {i for i, _, _ in find_rows(index, ['523-29'])} == {'T1'}


def test_find_rows_ignores_anchor_that_is_everywhere():
    common = {f'T{n}': f'가동1-2나{n}' for n in range(13)}
    assert find_rows(make_index(common), ['1-2']) == []
    assert len(find_rows(make_index({f'T{n}': f'가동1-2나{n}' for n in range(12)}), ['1-2'])) == 12


# --- search_resolved ---

def run_search(monkeypatch, switch, records, question):
    if switch:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', switch)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    scope = SourceRequest((), (), '주소', 0, 'recollection', False, 'any')
    monkeypatch.setattr(source_request, 'resolve', lambda *a, **k: scope)
    monkeypatch.setattr(previous_quote, 'select', lambda *a, **k: None)

    def resolve(ident, start, end):
        return {'id': ident, 'start': start, 'end': end, 'text': records[ident][start:end], 'kind': 'public_catalog',
                'evidence_id': 'ev-' + ident, 'revision_id': 'rev', 'citation_status': 'x'}

    refs = object.__new__(VisitorReferences)
    refs.engine = SimpleNamespace(encoder=SimpleNamespace(encode_query=lambda text: np.zeros(3)),
                                  search_resolved=lambda *a, **k: ([], {}), metadata={},
                                  index=make_index(records), resolve=resolve)
    refs.facilities = {}
    refs.scenes = []
    refs.vectors = np.zeros((0, 3))
    refs.rows = []
    refs.recollection_scene = lambda *a: 0
    turn = {'planner': 'fake', 'history': [], 'previous_turns': []}
    token = CURRENT.set(turn)
    try:
        _, trace = refs.search_resolved(question, question)
    finally:
        CURRENT.reset(token)
    return turn, trace


def test_search_adds_anchor_rows_to_supplements(monkeypatch):
    turn, trace = run_search(monkeypatch, 'anchor_row', {'T1': TABLE}, '신화리 523-29는 왜 올라갔나요?')
    start, end = row_span(TABLE, '523-29')
    assert turn['anchor_rows'] == {'T1': [(start, end)]}
    assert [(r['id'], r['start'], r['end']) for r in turn['supplements']] == [('T1', start, end)]
    assert turn['supplements'][0]['text'].startswith('영인면신화리523-29상시점멸')
    assert trace['visitor_reference_ids'] == ['T1']


def test_search_two_lots_allow_both_rows(monkeypatch):
    turn, _ = run_search(monkeypatch, 'anchor_row', {'T1': TABLE}, '신화리 523-29와 모종동 285-22는 왜요?')
    assert len(turn['anchor_rows']['T1']) == 2
    assert len(turn['supplements']) == 2


def test_search_switch_off_or_no_hit_changes_nothing(monkeypatch):
    turn, _ = run_search(monkeypatch, None, {'T1': TABLE}, '신화리 523-29는?')
    assert 'anchor_rows' not in turn and turn['supplements'] == []
    turn, _ = run_search(monkeypatch, 'anchor_row', {'T1': TABLE}, '신화리 999-9는?')
    assert 'anchor_rows' not in turn and turn['supplements'] == []
    turn, _ = run_search(monkeypatch, 'anchor_row', {'T1': TABLE}, '주소가 어디예요?')
    assert 'anchor_rows' not in turn and turn['supplements'] == []


# --- writer_packet ---

def bound(ident, start, end, text):
    return {'id': ident, 'start': start, 'end': end, 'text': text, 'kind': 'public_catalog',
            'evidence_id': 'ev-' + ident, 'revision_id': 'rev'}


def test_writer_packet_records_relative_ref_spans():
    regular = bound('T1', 0, 40, 'x' * 40)           # overlaps the anchor row at 30..50 -> 30..40
    far = bound('T1', 100, 130, 'y' * 30)            # same record, no overlap
    other = bound('T2', 30, 50, 'z' * 20)            # other record: absent
    anchor = bound('T1', 30, 50, 'a' * 20)
    refs = object.__new__(VisitorReferences)
    refs.engine = SimpleNamespace(writer_packet=lambda rows: ([regular, far, other], {}))
    refs.catalog = {}
    refs.scenes = []
    refs.source_family = lambda r: 'x'
    turn = {'supplements': [anchor], 'photos': [], 'previous_turns': [], 'anchor_rows': {'T1': [(30, 50)]}}
    token = CURRENT.set(turn)
    try:
        final, _ = refs.writer_packet([])
    finally:
        CURRENT.reset(token)
    assert turn['anchor_ref_spans'] == {1: [(30, 40)], 2: [], 4: [(0, 20)]}
    assert final[3] is anchor


def test_writer_packet_without_anchor_rows_records_nothing():
    refs = object.__new__(VisitorReferences)
    refs.engine = SimpleNamespace(writer_packet=lambda rows: ([bound('T1', 0, 5, 'abcde')], {}))
    refs.catalog = {}
    refs.scenes = []
    refs.source_family = lambda r: 'x'
    turn = {'supplements': [], 'photos': [], 'previous_turns': []}
    token = CURRENT.set(turn)
    try:
        refs.writer_packet([])
    finally:
        CURRENT.reset(token)
    assert 'anchor_ref_spans' not in turn


# --- VisitorWriter ---

ROW = '523-29상시점멸신호로 위험'


class Quoting:
    def __init__(self, claims):
        self.claims = claims

    def generate_json(self, messages, schema, max_tokens):
        if schema is PRESENTATION:
            out = {'request': 'text', 'map': 'none', 'photo': 0}
        else:
            out = {'action': 'answer', 'claims': self.claims, 'missing': '', 'clarification': ''}
        return json.dumps(out, ensure_ascii=False), 'stop'


def doc_group(ref, text):
    return {'metadata': {'role': 'document', 'use': 'source_document', 'kind': 'public_catalog',
                         'source': f'source{ref}', 'speaker': None, 'title': '기록'},
            'spans': [{'text': text, 'ref': ref, 'label': '구간'}]}


def run_writer(monkeypatch, switch, spans, claims, ref_spans=None, intent=None):
    if switch:
        monkeypatch.setenv('ASAN_VISITOR_SWITCHES', switch)
    else:
        monkeypatch.delenv('ASAN_VISITOR_SWITCHES', raising=False)
    data = {'question': '523-29는 왜?', 'recent_dialogue': [], 'oral_episodes': [],
            'sources': [doc_group(ref, text) for ref, text in spans.items()]}
    state = {'photos': [], 'media': [], 'regular_refs': len(spans), 'scene_refs': [], 'scene_ids': [],
             'scene_texts': [], 'document_refs': [], 'document_names': {}, 'previous_turns': [], 'photo_refs': {},
             'families': {ref: 'public_record' for ref in spans}, 'scope': SourceRequest((), (), '주소', 0),
             'document_intent': intent, 'anchor_ref_spans': {1: [], 2: [(0, len(ROW))]} if ref_spans is None else ref_spans}
    token = CURRENT.set(state)
    try:
        out, _ = VisitorWriter(Quoting(claims)).generate_json(
            [{'role': 'system', 'content': 'test'}, {'role': 'user', 'content': json.dumps(data)}], base._DRAFT, 150)
    finally:
        CURRENT.reset(token)
    return state, json.loads(out)


SPANS = {1: '앞 문단 ' + '차량정체 이야기', 2: ROW, 3: '다른 기록의 문장'}


def claim(ref, quote):
    return {'text': '답', 'support': [{'ref': ref, 'quote': quote}]}


def test_ref_without_overlap_is_not_offered(monkeypatch):
    state, _ = run_writer(monkeypatch, 'anchor_row', SPANS, [])
    assert state['writer_refs'] == [2, 3]


def test_switch_off_offers_everything(monkeypatch):
    state, _ = run_writer(monkeypatch, None, SPANS, [claim(1, '차량정체')])
    assert state['writer_refs'] == [1, 2, 3]
    assert state['rejected_claims'] == 0


def test_quote_outside_row_is_rejected_inside_kept(monkeypatch):
    spans = {**SPANS, 2: ROW + '온양5동 다른 사유'}
    claims = [claim(2, '상시점멸신호로 위험'), claim(2, '다른 사유'), claim(3, '다른 기록'), claim(2, '없는 말')]
    state, out = run_writer(monkeypatch, 'anchor_row', spans, claims)
    assert [c['support'][0]['quote'] for c in out['claims']] == ['상시점멸신호로 위험', '다른 기록']
    assert state['rejected_claims'] == 2


def test_empty_anchor_ref_spans_changes_nothing(monkeypatch):
    state, out = run_writer(monkeypatch, 'anchor_row', SPANS, [claim(1, '차량정체')], ref_spans={})
    assert state['writer_refs'] == [1, 2, 3]
    assert state['rejected_claims'] == 0 and len(out['claims']) == 1


def test_quote_passes_if_any_occurrence_is_inside_row(monkeypatch):
    spans = {**SPANS, 2: '위험 앞부분 ' + ROW}
    # first occurrence of '위험' lies outside the row range, the second inside
    state, out = run_writer(monkeypatch, 'anchor_row', spans, [claim(2, '위험')],
                            ref_spans={1: [], 2: [(len('위험 앞부분 '), len(spans[2]))]})
    assert len(out['claims']) == 1 and state['rejected_claims'] == 0


def test_document_intent_citations_are_filtered_to_row(monkeypatch):
    from tools.asan_visitor import document_identity
    cites = [{'ref': 2, 'quote': '상시점멸신호로 위험'}, {'ref': 2, 'quote': '다른 사유'}, {'ref': 3, 'quote': '다른 기록'}]
    monkeypatch.setattr(document_identity, 'choose', lambda *a, **k: [dict(c) for c in cites])
    spans = {**SPANS, 2: ROW + '온양5동 다른 사유'}
    _, out = run_writer(monkeypatch, 'anchor_row', spans, [], intent='other')
    assert [c['support'][0]['quote'] for c in out['claims']] == ['상시점멸신호로 위험', '다른 기록']


def test_document_intent_falls_through_when_nothing_remains(monkeypatch):
    from tools.asan_visitor import document_identity
    monkeypatch.setattr(document_identity, 'choose', lambda *a, **k: [{'ref': 2, 'quote': '다른 사유'}])
    spans = {**SPANS, 2: ROW + '온양5동 다른 사유'}
    _, out = run_writer(monkeypatch, 'anchor_row', spans, [claim(3, '다른 기록')], intent='other')
    assert [c['support'][0]['quote'] for c in out['claims']] == ['다른 기록']


def test_document_intent_unchanged_when_switch_off(monkeypatch):
    from tools.asan_visitor import document_identity
    monkeypatch.setattr(document_identity, 'choose', lambda *a, **k: [{'ref': 1, 'quote': '차량정체'}])
    _, out = run_writer(monkeypatch, None, SPANS, [], intent='other')
    assert len(out['claims']) == 1


def test_ask_copies_anchor_rows_to_trace():
    from tools.asan_visitor.chat import VisitorGuide

    class Inner:
        retriever = SimpleNamespace(engine=SimpleNamespace(facilities={}))
        generator = SimpleNamespace(backend=SimpleNamespace(backend='fake'))

        def __init__(self, rows):
            self.rows = rows

        def ask(self, question, session=None, *, persona=None, graph=True):
            turn = CURRENT.get()
            turn['scope'] = SimpleNamespace(describe=lambda: {})
            if self.rows:
                turn['anchor_rows'] = self.rows
            return {'persona': 'p', 'mode': 'answer', 'answer': 'a', 'items': [], 'media': [],
                    'retrieval_trace': {'packet_ids': []}}

    trace = VisitorGuide(Inner({'T1': [(3, 9)]})).ask('q')['retrieval_trace']
    assert trace['anchor_rows'] == {'T1': [[3, 9]]}
    assert 'anchor_rows' not in VisitorGuide(Inner(None)).ask('q')['retrieval_trace']


PROSE = '아산시는 2026년 회전교차로 타당성조사 대상지에 영인면 신화리 523-29를 포함했다. 다음 문장.'


def test_prose_anchor_row_is_whole_sentence():
    start, end = row_span(PROSE, '523-29')
    assert PROSE[start:end] == '아산시는 2026년 회전교차로 타당성조사 대상지에 영인면 신화리 523-29를 포함했다.'


def test_prose_sentence_after_another_sentence():
    text = '앞 문장이다. 대상지에 신화리 523-29를 포함했다.\n다음'
    start, end = row_span(text, '523-29')
    assert text[start:end] == '대상지에 신화리 523-29를 포함했다.'


def test_flat_table_row_gains_only_attached_place_names():
    flat = '온양5동용화2통용화동523-29상시점멸신호로 위험온양5동용화2통용화동3-21GS자이아파트 입주'
    start, end = row_span(flat, '523-29')
    assert flat[start:end] == '용화동523-29상시점멸신호로 위험온양5동용화2통용화동'


def test_sentence_with_earlier_lot_starts_at_anchor():
    text = '신화리 12-3과 523-29를 포함했다.'
    start, end = row_span(text, '523-29')
    assert text[start:end].startswith('523-29를 포함했다')


def row_of(text, anchor):
    start, end = row_span(text, anchor)
    return text[start:end]


def test_pdf_flat_table_with_spaced_neighbour_lots():
    text = ('스마트팜 사관학교염치읍 염성리 3131,008쌈채소수직형염치읍 염성리 3161,776딸기고설베드염치읍 염성리 3161,420쪽파고설베드'
            '스마트농업 테스트베드염치읍 염성리 187-11,12448딸기, 쌈채소계단식, 고설베드')
    row = row_of(text, '187-11')
    assert row.startswith('염치읍 염성리 187-11') and '313' not in row and '316' not in row


def test_bunji_table_row_does_not_swallow_neighbours():
    text = ('구분위치사업내용신동·남동지구신동 330번지 일원배수펌프장, 하천정비외암지구송악면 역촌리 50번지 일원관로정비, 하천정비'
            '권곡지구권곡동 157번지 일원배수펌프장, 관로정비실옥지구실옥동 300-6번지 일원배수펌프장, 하천정비'
            '기곡지구도고면 기곡리 338번지 일원… · 2025.')
    row = row_of(text, '300-6')
    assert row.startswith('실옥동 300-6번지 일원배수펌프장, 하천정비')
    for other in ('330', '50번지', '157', '338'):
        assert other not in row
    assert row.endswith('기곡리 ')


def test_date_period_is_not_a_prose_terminator():
    text = '담당자 02-123-4567 기간 : 2018. 북수리 611-4 정비사업 시행'
    row = row_of(text, '611-4')
    assert row.startswith('북수리 611-4') and '2018' not in row


def test_legal_district_sentence_is_whole():
    text = '이전 문장입니다. 해당 부지는 영인면 신화리 일대로 (법정리 아산리 445-1)이다. 다음.'
    assert row_of(text, '445-1') == '해당 부지는 영인면 신화리 일대로 (법정리 아산리 445-1)이다.'
