"""Bounded composition and recovery for the local source-grounded route."""
import copy
import re

from .graph_persona import _SUMMARY_FIELDS, _used_citations, citation_ref
from .rag_trace import emit, publish, quote_projection
from .search import terms
from .source_support import in_recording_order, recording_start_seconds


_DURATION_REQUEST = re.compile(r'몇\s*(?P<unit>년|개월|달|주|일|시간)\s*(?P<limit>이상|넘게)')
_DURATION_SPEECH = re.compile(
    r'(?<![가-힣])(?:저는|제가|나는|내가)\s+(?P<value>[1-9]\d*)\s*(?P<unit>년|개월|달|주|일|시간)'
    r'\s*(?P<limit>이상|넘게)(?:은|으로)?\s+(?P<negation>안|못|하지\s*않)\s*(?:(?<=않)|[해하할했])'
)
_NEGATIVE_DURATION_REQUEST = re.compile(r'(안|못|하지\s*않)\s*(?:(?<=않)|[한하할해했])')
_REPORT_DURATION_REQUEST = re.compile(r'말했|말했는|하겠다고|했다고|거라고|했어|했어요')
_ADDITIONAL_REQUEST = re.compile(r'그리고|각각|왜|어떻게|이유|(?:[?？]\s*\S)')
_PAIRED_FEELINGS_REQUEST = re.compile(r'(?:두\s*(?:가지\s*)?(?:마음|감정)|서로\s*다른\s*(?:마음|감정))')
_FEELING_CLAUSE = re.compile(r'[가-힣]+(?:지만|는데도)\s+')
_FEELING_WORD = re.compile(r'아쉬|뿌듯|기쁘|기뻐|기뻤|슬프|슬펐|부끄|섭섭|서운|두려|속상|후련|안심|반갑|그립|감사')


def duration_plan(question, records):
    """Select a bounded, attributed pair of source sentences for an explicit duration request."""
    request = _DURATION_REQUEST.search(question)
    negation = _NEGATIVE_DURATION_REQUEST.search(question[request.end():]) if request else None
    if (not negation
            or not _REPORT_DURATION_REQUEST.search(question[request.end():])
            or _ADDITIONAL_REQUEST.search(question)):
        return None
    topic = {word for word in terms(question[:request.start()]) if not re.match(r'화자|주민|본인|인터뷰|정작|한다', word)}
    if not topic:
        return None
    candidates = {}
    values = set()
    for row in records:
        ordered = in_recording_order(row['evidence'], lambda source: source)
        for index, source in enumerate(ordered):
            if source.get('kind') != 'audio':
                continue
            matches = [m for m in _DURATION_SPEECH.finditer(source['quote'])
                       if m['unit'] == request['unit'] and m['limit'] == request['limit']
                       and m['negation'].startswith('못') == negation[1].startswith('못')]
            values.update(m['value'] for m in matches)
            if not matches:
                continue
            # The earlier clause must locate the reported action, with the same
            # narrator and recording. Never pick a duration solely by its unit.
            if index == 0:
                continue
            context = ordered[index - 1]
            if (context.get('kind') != 'audio' or any(source.get(k) != context.get(k) for k in ('source_id','narrator_id'))
                    or not topic.intersection(terms(context['quote']))):
                continue
            start, prior_start = map(recording_start_seconds, (source, context))
            if None not in (start, prior_start) and not 0 < start - prior_start <= 35:
                continue
            clauses = []
            for excerpt in (context, source):
                sentences = re.findall(r'[^.!?。！？\n]+[.!?。！？]?', excerpt['quote'])
                clause = next((line.strip() for line in sentences
                               if (_DURATION_SPEECH.search(line) if excerpt is source else topic.intersection(terms(line)))), '')
                if (not 5 <= len(clause) <= 135 or any(mark in clause for mark in ('“', '”', '"'))
                        or re.search(r'(?:다고|라고)\s*(?:[가-힣]+\s*){0,2}들었', clause)):
                    break
                clauses.append((clause, citation_ref(row['id'], excerpt['id'], excerpt['quote'])))
            if len(clauses) == 2:
                candidates.setdefault(tuple((i['id'], clause) for i, (clause, _) in zip((context, source), clauses)), clauses)
    if len(values) != 1 or len(candidates) != 1:
        return None
    clauses = next(iter(candidates.values()))
    return {'facts': [{'id': f'f{i}', 'text': f'화자는 “{clause}”라고 말했어요.', 'evidence_ids': [ref]}
                      for i, (clause, ref) in enumerate(clauses, 1)]}


def paired_feelings_plan(question, records):
    """Quote a book's explicit two-sided emotion only with nearby topic terms."""
    request = _PAIRED_FEELINGS_REQUEST.search(question)
    if not request:
        return None
    topic = [word for word in terms(question[:request.start()])
             if len(word) >= 3 and not re.match(r'글쓴이|저자|어르신|마음|감정', word)]
    if not topic:
        return None
    eligible = {}
    for row in records:
        for source in row['evidence']:
            if source.get('kind') != 'book':
                continue
            previous = ''
            for sentence in re.findall(r'[^.!?。！？\n]+[.!?。！？]?', source['quote']):
                clause = sentence.strip()
                transition = _FEELING_CLAUSE.search(clause)
                if (transition and 8 <= len(clause) <= 140 and not any(mark in clause for mark in ('“','”','"'))
                        and _FEELING_WORD.search(clause[:transition.end()]) and _FEELING_WORD.search(clause[transition.end():])
                        and any(word[:3] in previous + clause for word in topic)):
                    eligible.setdefault((source['id'], clause), citation_ref(row['id'], source['id'], source['quote']))
                previous = clause
    if len(eligible) != 1:
        return None
    ((_, clause), ref), = eligible.items()
    return {'facts': [{'id': 'f1', 'text': f'글쓴이는 “{clause}”라고 적었어요.', 'evidence_ids': [ref]}]}


def planner_records(memories, direct, *, previous=(), recover_graph=False):
    # Interleave existing memory ranks with independent original-source ranks.
    # Reserve similar space for each path and count a quote only once per path.
    ordered = [row for pair in zip(memories, direct) for row in pair]
    ordered += memories[len(direct):] + direct[len(memories):]
    keep = []
    seen = set()
    signatures = set()
    evidence_chars = 0
    used_sources = 0
    previous_ids = {r['id'] for r in previous}
    if previous:
        # Give fresh source hits one place during a search retry without
        # losing the evidence from which already-supported facts were read.
        fresh = [r for r in direct if r['id'] not in previous_ids]
        ordered = fresh[:1] + list(previous[:3]) + ordered
        if recover_graph:
            unused_graph = [row for row in memories if row['id'] not in previous_ids]
            ordered = list(previous[:2]) + unused_graph[:2] + ordered
    for row in ordered:
        if row['id'] in seen or not row['evidence']:
            continue
        is_direct = row['id'].startswith('source:')
        if is_direct and used_sources >= 3:
            continue
        signature = frozenset((e['id'], e['quote']) for e in row['evidence'])
        chars = sum(len(quote) for _, quote in signature - signatures)
        if not chars or evidence_chars + chars > 4400:
            continue
        keep.append(row)
        seen.add(row['id'])
        signatures.update(signature)
        evidence_chars += chars
        used_sources += int(is_direct)
        if len(keep) >= 6:
            break
    return keep


def verify_plan(engine, prompt, records, *, plan=None):
    memory_ids = [r['id'] for r in records if not r['id'].startswith('source:')]
    direct_sources = [quote_projection(e) for r in records if r['id'].startswith('source:') for e in r['evidence']]
    if direct_sources:
        publish({'type': 'direct_sources', 'sources': direct_sources})
    emit('generating', context_memory_ids=memory_ids)
    payload = {**prompt, 'records': records}
    if plan is None:
        plan = engine.answer_planner.plan(payload)
    if not plan['facts']:
        issue = plan.get('issue', {'claim_id': '', 'kind': 'missing_evidence',
                                  'detail': '질문에 직접 답하는 원문을 골라 문장을 작성하세요.'})
        return {'supported': False, 'issues': [issue], 'approved': [], 'sentences': [], 'records': records}
    compose_plan = {key: val for key, val in plan.items() if key != 'requirements'}
    draft = engine.composer.compose({**payload, 'answer_plan': compose_plan})
    sentences = draft['sentences']
    used = list(dict.fromkeys(ref for item in sentences for ref in item['evidence_ids']))
    catalog, *_ = _used_citations(records, used)
    selection = [r for r in records if r['id'] in draft['memory_ids']]
    check = {**prompt, 'draft': draft, 'answer_plan': plan,
             'main_text': ' '.join(s['text'] for s in sentences), 'citation_catalog': catalog,
             'selected_memories': selection, 'source_coverage': {'scope': 'retrieved_quotes', 'whole_document_verified': False}}
    emit('verifying')
    review = engine.verifier.inspect_claims(check)
    approved = [s for i, s in enumerate(sentences, 1) if f'f{i}' in review['approved_ids']]
    return {**review, 'approved': approved, 'sentences': sentences, 'records': records}


def grounded_result(engine, review, persona, request, trace, binding):
    sentences = list(review['approved'])
    if not any(item['kind'] == 'grounded' for item in sentences):
        return engine._missing_source_answer(persona, request, binding)
    if not review['supported']:
        # Only previously verified claims survive. The deterministic notice
        # describes the system's evidence scope; it adds no fact about the village.
        sentences = [item for item in sentences if item['kind'] == 'grounded']
        rejected_grounded = len(sentences) < sum(s['kind']=='grounded' for s in review['sentences'])
        incomplete = any(issue['claim_id']=='' for issue in review['issues'])
        if rejected_grounded or incomplete:
            notice = '질문의 나머지 부분은 지금 찾은 기록으로 확인하기 어려워요.'
            if len(' '.join([s['text'] for s in sentences] + [notice])) <= 900:
                sentences.append({'text': notice, 'kind': 'character', 'evidence_ids': []})
    used = list(dict.fromkeys(ref for sentence in sentences for ref in sentence['evidence_ids']))
    catalog, sources, refs, source_ids = _used_citations(review['records'], used)
    ids = list(dict.fromkeys(catalog[ref]['memory_id'] for ref in used))
    records = [engine._lookup_record(ident) for ident in ids]
    memories = [row for row in records if not row['id'].startswith('source:')]
    used_graph_ids = {row['id'] for row in memories}
    trace = {**trace, 'paths': [p for p in trace['paths'] if p['target_id'] in used_graph_ids]}
    text = ' '.join(sentence['text'] for sentence in sentences)
    figures = []
    for row in records:
        for figure in row['figure_refs']:
            if figure not in figures:
                figures.append(figure)
    result = {'status': 'answered', 'message': text, 'sources': sources, 'figures': figures,
              'selected_memory_ids': ids, 'graph_trace': trace,
              'memory_summaries': [{k: copy.deepcopy(r[k]) for k in _SUMMARY_FIELDS if k in r} for r in memories],
              'narration': {'kind': 'graph_persona', 'text': text, 'persona': persona, 'source_ids': source_ids,
                            'evidence_refs': refs, 'verified': True, 'mode': 'memory', 'sentences': sentences}}
    result = engine._seal(result, persona, request)
    if not engine.validate_result(result, persona, **request):
        raise ValueError('invalid direct grounded result')
    return result
