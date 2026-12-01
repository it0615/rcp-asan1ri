"""Conservative subject checks for explicitly attributed oral recollections."""

import re
import unicodedata

from .source_support import in_recording_order, recording_start_seconds


_CLAUSE = re.compile(r'[.!?。！？;；\n]+')
_QUOTATION = re.compile(r'“[^”\n]+”|‘[^’\n]+’|「[^」\n]+」|『[^』\n]+』|"[^"\n]+"|\'[^\'\n]+\'')
_FIRST_PERSON = re.compile(r'(?<![가-힣])(?:내가|제가|나는|저는)(?=\s|[,.!?]|$)')
_NARRATOR_LABEL = re.compile(
    r'(?<![가-힣])(?:화자|구술자|발화자|인터뷰이|말한\s*사람|본인|당사자|어르신|그분)'
    r'(?:은|는|이|가|께서)(?=\s|[,.!?]|$)'
)
_GROUP_SUBJECT = re.compile(r'(?<![가-힣])[가-힣]{1,18}들(?:은|이)(?=\s|[,.!?]|$)')
_OVERT_SUBJECT = re.compile(r'(?<![가-힣])[가-힣]{1,18}(?:은|는|이|가|께서)(?=\s|[,.!?]|$)')
_AFFECT = re.compile(
    r'(?P<worry>걱정(?:[을이]\s*(?:많이|크게|한참|좀|꽤|매우|무척|굉장히)?\s*)?(?:됐|되|했|하|해)|'
    r'우려(?:를\s*)?(?:했|하|해))|'
    r'(?P<upset>속상(?:했|하|해)|서운(?:했|하|해)|섭섭(?:했|하|해))|'
    r'(?P<regret>아쉬웠|아쉬워|아쉽)|'
    r'(?P<joy>기뻤|기뻐|기쁘)|(?P<pride>뿌듯(?:했|하|해))'
)
_EMBEDDED_END = re.compile(
    r'(?:[가-힣]+(?:을까|ㄹ까|을지|ㄹ지|면서|는데|더니|지만|라면)|[가-힣]+까\s*봐|'
    r'[가-힣]+(?:다고|라고)\s*(?:생각|느끼|걱정)|[가-힣]+(?:[으느]면|해서|여서|라서|어서))'
    r'(?=\s|[,.!?]|$)'
)
_HEARING_FEEDBACK = re.compile(r'(?:말|소리|꾸중|욕)(?:을|를|도)?\s*(?:듣|들)[가-힣]*\s*(?:까|으면|을까|을지|기|게)?')
_CAUSAL_END = re.compile(r'[가-힣]+(?:라서|아서|어서|여서|워서|해서)(?=\s|[,，]|$)')
_SOURCE_TRANSITION = re.compile(r'[가-힣]+\s*(?:하고\s*나서|한\s*뒤|했더니|했는데|하니까)(?=\s|[,，]|$)')
_WORRY_QUESTION = re.compile(r'(?:뭘|무얼|무엇을?|뭐가|어떤|무슨).{0,14}?(?:걱정|우려)')
_REACTION_QUESTION = re.compile(r'(?:실제(?:로는?)?|결국|막상).{0,12}?(?:반응|뭐라|어떻게\s*받아)')
_CONCERN = re.compile(r'(?:을까|[가-힣]지)\s*봐|(?:어쩌나|어떡하|어쩌지)|말할까|할까\s*하고')
_REPORTED_RESULT = re.compile(
    r'(?<![가-힣])(?:다들|모두(?:가|는)?|[가-힣]+들(?:은|이))\s+'
    r'.{1,52}?(?:다고|라고|박수(?:를\s*)?쳤|웃었|환호(?:를\s*)?했)(?=\s|[가-힣,.!?]|$)'
)
_TENTATIVE = re.compile(r'(?:을까|할까|할지|을지|겠지|한다면|라고\s*생각|줄\s*알았|지도\s*모르|경우|이면|하자고)')
_UNSAFE_QUOTE = re.compile(r'["“”\n]|(?<![a-z0-9])[fem]\s*\d+(?![a-z0-9])', re.IGNORECASE)


def _narrator_affects(sources):
    narrator = set()
    ambiguous = set()
    heard_feedback = False
    for source in sources:
        for clause in _CLAUSE.split(source['quote']):
            heard_feedback |= bool(_HEARING_FEEDBACK.search(clause))
            for affect in _AFFECT.finditer(clause):
                subject = clause[:affect.start()]
                first = list(_FIRST_PERSON.finditer(subject))
                following = subject[first[-1].end():] if first else ''
                changed = _SOURCE_TRANSITION.search(following)
                if first and not _GROUP_SUBJECT.search(following) and not (
                    changed and _OVERT_SUBJECT.search(following, changed.end())
                ):
                    narrator.add(affect.lastgroup)
                else:
                    ambiguous.add(affect.lastgroup)
    return narrator - ambiguous, heard_feedback


def local_attribution_issue(visible, sources):
    """Reject an overt group transfer only when the cited audio identifies an experiencer."""
    if not sources or any(source.get('kind') != 'audio' for source in sources):
        return None
    origins = {(source.get('source_id'), source.get('narrator_id')) for source in sources}
    if len(origins) != 1 or not all(next(iter(origins))):
        return None
    _, narrator_id = next(iter(origins))
    narrator_subject = re.compile(
        r'(?<![\w-])' + re.escape(narrator_id) + r'(?:은|는|이|가|께서)(?=\s|[,.!?]|$)'
    )
    narrator_affects, heard_feedback = _narrator_affects(sources)
    if not narrator_affects:
        return None
    clauses = _CLAUSE.split(_QUOTATION.sub(' ', unicodedata.normalize('NFC', visible)))
    for clause in clauses:
        for affect in _AFFECT.finditer(clause):
            if affect.lastgroup not in narrator_affects:
                continue
            before_affect = clause[:affect.start()]
            if _NARRATOR_LABEL.search(before_affect) or narrator_subject.search(before_affect):
                continue
            subjects = list(_GROUP_SUBJECT.finditer(before_affect))
            if not subjects:
                continue
            dependency = before_affect[subjects[-1].end():]
            hearing = _HEARING_FEEDBACK.search(dependency) if heard_feedback and affect.lastgroup == 'worry' else None
            embedded_end = _EMBEDDED_END.search(dependency) or _CAUSAL_END.search(dependency)
            causal_before_hearing = hearing and _CAUSAL_END.search(dependency[:hearing.start()])
            if not embedded_end or (hearing and not causal_before_hearing):
                return ('attribution', '발췌에서 경험을 말한 사람은 화자입니다. 주변 사람들의 행동이나 발언과 구분하세요.')
    return None


def _safe_audio(source):
    quote = source.get('quote', '').strip()
    return source.get('kind') == 'audio' and 4 <= len(quote) <= 140 and not _UNSAFE_QUOTE.search(quote)


def _within_episode(sources, seconds):
    origins = {(source.get('source_id'), source.get('narrator_id')) for source in sources}
    if len(origins) != 1 or not all(next(iter(origins))):
        return False
    starts = [recording_start_seconds(source) for source in sources]
    return None not in starts and all(0 < later - earlier <= seconds for earlier, later in zip(starts, starts[1:]))


def _oral_reaction_episode(sources, index):
    concern, worry, reaction = sources[index - 1:index + 2]
    if not all(_safe_audio(source) for source in (concern, worry, reaction)):
        return None
    if not _within_episode((concern, worry, reaction), 8):
        return None
    if not _CONCERN.search(concern['quote']) or 'worry' not in _narrator_affects([worry])[0]:
        return None
    if not _REPORTED_RESULT.search(reaction['quote']) or _TENTATIVE.search(reaction['quote']):
        return None
    return concern, worry, reaction


def oral_reaction_plan(question, records):
    """Extract the narrator's concern and an immediately following reported reaction."""
    if not (_WORRY_QUESTION.search(question) and _REACTION_QUESTION.search(question)):
        return None

    match = {}
    for row in records:
        sources = in_recording_order(row['evidence'], lambda source: source)
        for index in range(1, len(sources) - 1):
            if episode := _oral_reaction_episode(sources, index):
                match.setdefault(tuple(source['id'] for source in episode), (row['id'], episode))
    if len(match) != 1:
        return None

    from .graph_persona import citation_ref

    memory_id, (concern, worry, reaction) = next(iter(match.values()))
    references = [citation_ref(memory_id, source['id'], source['quote']) for source in (concern, worry, reaction)]
    return {'facts': [
        {'id': 'f1', 'text': f'화자는 “{concern["quote"].strip()}”라고 했고, '
                             f'화자는 “{worry["quote"].strip()}”라고 회고했어요.', 'evidence_ids': references[:2]},
        {'id': 'f2', 'text': f'화자는 실제 반응을 전하며 “{reaction["quote"].strip()}”라고 말했어요.',
         'evidence_ids': references[2:]},
    ]}
