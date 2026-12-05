"""Conversation moves of a first-time visitor and plain wording for the visible answer.

Pure functions only: no model call, no retrieval, nothing that raises on odd input.
"""
import re
import unicodedata

MAX_UTTERANCE = 80
_TRAIL_CHARS = 'ㅋㅎㅠㅜ'
_INNER = re.compile(r'[,.~!?…·]+')
_VOCATIVE_HEAD = re.compile(r'^(?:아루|다온)[야아]?(?=.)')
_VOCATIVE_TAIL = re.compile(r'(?<=.)(?:아루|다온)[야아]?$')


def _edge(ch):
    return ch in _TRAIL_CHARS or unicodedata.category(ch)[0] in 'PSZC'


def normalise(text):
    """Strip, drop trailing punctuation/laughter/emoji, collapse spaces. '' for anything unusable."""
    if not isinstance(text, str):
        return ''
    # NFKC folds full-width forms but would turn compatibility jamo (ㅎㅇ, ㅋㅋ) into conjoining ones.
    text = ''.join(c if '\u3130' <= c <= '\u318f' else unicodedata.normalize('NFKC', c) for c in text[:400]).strip()
    while text and _edge(text[-1]):
        text = text[:-1]
    while text and unicodedata.category(text[0])[0] in 'PSZC':
        text = text[1:]
    return ' '.join(text.split())


def key(text):
    """Matching form: normalised, lower case, no spaces or inner punctuation, vocative removed."""
    base = normalise(text)
    if not base or len(base) > MAX_UTTERANCE:
        return ''
    base = _INNER.sub('', ''.join(base.split()).lower())
    base = _VOCATIVE_HEAD.sub('', base)
    return _VOCATIVE_TAIL.sub('', base)


def _rx(*parts):
    return re.compile('(?:' + '|'.join(parts) + ')')


_GREET = (r'(?:안녕(?:하세요|하셔요|하세여|하십니까|하시죠|하신가요)?|안뇽(?:하세요)?|안냥|하이|헬로우?|ㅎㅇ|hi|hello|hey|'
          r'반가워(?:요)?|반갑습니다|만나서반가워(?:요)?|만나서반갑습니다|처음뵙겠습니다|좋은아침|굿모닝)')
GREETING = re.compile(_GREET + '(?:' + _GREET + ')?')

_SUBJ = r'(?:너|넌|너는|너도|니가|네가|당신|당신은|당신도)'
_COP = r'(?:이?야|이니|이냐|이에요|예요|입니까|인가요|이세요|맞아|맞나요|맞니|인거야|인가|이죠|지)'
_THING = r'(?:ai|에이아이|인공지능|사람|로봇|챗봇|봇|기계|컴퓨터|진짜사람|가짜)'
IDENTITY = _rx(
    _SUBJ + r'(?:는|도)?(?:누구(?:야|니|냐|예요|에요|세요|입니까|인가요|임|신가요|죠)|뭐(?:야|니|냐|예요|에요|세요|입니까|인가요|임|죠)|'
    r'뭐하는(?:애|앱|거|것|사람|분|프로그램|서비스)(?:야|니|냐|예요|에요|세요|입니까|인가요|임|죠)?)',
    r'(?:누구|뭐)(?:야|냐|니)(?:너|넌)',
    r'누구(?:세요|십니까|신가요|시죠|신데요)',
    r'(?:' + _SUBJ + r'(?:는|도)?)?' + _THING + _COP,
    _SUBJ + r'(?:는|도)?' + _THING,
    r'이름(?:이)?뭐(?:야|예요|에요|니|죠|냐)|이름알려줘|이름이뭔데',
    r'자기소개(?:좀)?(?:해줘|해봐|해주세요|부탁해|해줄래)?|너소개(?:좀)?(?:해줘|해봐|해주세요)',
)
_ASK = (r'(?:뭐|뭘|무엇을?|무슨(?:것|질문|얘기|이야기|말)을?|어떤(?:것|질문|얘기|이야기|말)을?)(?:를|을|좀)?')
HELP = _rx(
    r'(?:그럼|그러면|이제|우선|그래서)?' + _ASK +
    r'(?:물어보면|물어봐도|물어봐야|물어보지|물어볼까|물어볼수있(?:어|나요|어요|을까|죠)|질문하면|질문해도|'
    r'질문할수있(?:어|나요|어요|을까|죠)|묻으면|말하면|얘기하면|이야기하면)'
    r'(?:돼|돼요|되나요|되니|될까요?|됩니까|되죠|되는데|되는거야|좋아|좋을까요?|좋아요|있어|있나요|있죠)?',
    r'(?:그럼|그러면|이제)?(?:뭐|뭘|무엇을?)(?:좀)?(?:할수있(?:어|나요|어요|니|죠)|해줄수있(?:어|나요|어요|니|죠)|'
    r'알려줄수있(?:어|나요|어요|니|죠)|알고있(?:어|나요|어요|니|죠)|알아|알아요)',
    r'어떻게(?:쓰는|사용하는|이용하는|쓰면|사용하면|이용하면|써야)(?:거|건지|것|지|건데)?'
    r'(?:야|예요|에요|인가요|죠|돼|되나요|해|돼요)?',
    r'(?:사용법|쓰는법|이용방법|사용방법)(?:좀)?(?:알려줘|알려주세요)?',
    r'(?:좀)?도와(?:줘|줘요|주세요|줄래|줄수있어|주실래요)|도움(?:이필요해|이필요해요)|헬프|help',
    r'(?:뭐|뭘)(?:도와줄수있(?:어|나요|어요)|하면돼|해야돼|해야되나요|하면되나요)',
    r'어떻게시작(?:해|하면돼|하면되나요|하는거야)',
)

_WPREFIX = (r'(?:오늘|내일|지금|현재|요즘|이번주말|주말|오늘밤|오늘저녁|오늘아침)?(?:은|는|의|도)?'
            r'(?:거기|여기|아산1리|아산|영인면|영인산)?(?:은|는|의|도|에|에서)?')
_WTOPIC = r'(?:날씨|기온|온도|미세먼지|초미세먼지|황사|일기예보|강수확률|강수량|체감온도)'
_WEND = (r'(?:어때|어때요|어떻게돼|어떻게되나요|어떤가요|어떠니|어떠냐|어떤지|어떤지알려줘|알려줘|알려줘요|알려주세요|'
         r'궁금해|궁금해요|좋아|좋아요|좋나요|맑아|맑나요|흐려|흐리나요|추워|추워요|더워|더워요|덥니|춥니|몇도야|몇도예요|'
         r'몇도인가요|몇도|얼마야|심해|심해요|나빠|나빠요|좋은가요|어떤가)')
REALTIME = _rx(
    _WPREFIX + _WTOPIC + r'(?:은|는|이|가|도)?' + _WEND + '?',
    _WPREFIX + r'(?:비|눈)(?:가|이)?(?:와|와요|오나요|올까|올까요|오니|오냐|옴|오는지알려줘|내려|내려요|내리나요|올것같아|올것같아요)',
    r'(?:지금|현재)?(?:이)?몇시(?:야|예요|에요|니|인가요|지|입니까|죠|쯤)?',
    r'(?:지금|현재)(?:시간|시각)(?:이)?(?:몇시야|몇시|알려줘|뭐야|얼마야)?',
    r'(?:오늘|지금|오늘은|오늘이|오늘의)?(?:이)?(?:며칠|몇일|몇월며칠|몇월몇일|무슨요일|날짜|몇월)'
    r'(?:이야|야|예요|에요|이에요|니|인가요|인지|지|입니까|죠|알려줘|좀알려줘|알려주세요)?',
)

_STORY = r'(?:얘기|이야기|옛날얘기|옛날이야기|옛이야기|옛얘기|스토리|썰|일화|사연|경험담|거|것|건|걸)'
_DO = (r'(?:해줘|해줘요|해주세요|해봐|해봐요|해줄래|해줄래요|해줄수있어|들려줘|들려줘요|들려주세요|들려줄래|들려줄래요|'
       r'들려줄수있어|알려줘|알려줘요|알려주세요|말해줘|말해줘요|말해주세요|보여줘|없어|없나요|없을까|있어|있나요|있을까)')
STORY_REQUEST = _rx(
    r'(?:그럼|그러면|음|아|그리고)?(?:또)?(?:다른|새로운)' + _STORY + r'(?:도|는|를|을|가|좀)?(?:좀)?(?:더)?' + _DO + '?',
    r'(?:그럼|그러면|음|아|그리고)?(?:또)?하나(?:더|만더)' + r'(?:해줘|들려줘|말해줘|알려줘|해주세요|들려주세요|없어|있어|해줘요)?',
    r'(?:그럼|그러면|음|아|그리고)?또' + _STORY + r'?(?:를|도)?(?:들려줘|해줘|말해줘|알려줘|들려주세요|해주세요|들려줄래|해줄래|'
    r'얘기해줘|이야기해줘|얘기해주세요|이야기해주세요)',
    r'(?:또)?(?:다른)?(?:얘기|이야기)(?:를|도)?(?:하나|한번)더(?:해줘|들려줘|해주세요|들려주세요)?',
)

ELABORATION = _rx(
    r'(?:좀|조금|더|좀더)?자세(?:히|하게)(?:좀)?(?:더)?(?:알려줘|알려줘요|알려주세요|말해줘|말해줘요|말해주세요|설명해줘|'
    r'설명해주세요|얘기해줘|이야기해줘|들려줘|들려주세요|해줘|해주세요|알려줄래|말해봐)?',
    r'(?:좀|조금)?더(?:알려줘|말해줘|얘기해줘|이야기해줘|설명해줘|들려줘|알려주세요|말해주세요|얘기해주세요|'
    r'이야기해주세요|설명해주세요|들려주세요|얘기해봐|말해봐|알려줄래|들려줄래)',
    r'좀더(?:알려줘|말해줘|얘기해줘|이야기해줘|설명해줘|들려줘|알려주세요)',
    r'그래서(?:요)?',
    r'그(?:다음|뒤|후|이후)(?:은|엔|에는|로는|에)?(?:요)?(?:어떻게됐어|어떻게됐나요|어떻게돼|뭐야|뭐)?',
    r'계속(?:해줘|해|해주세요|말해줘|얘기해줘|이어서해줘)?',
    r'이어서(?:해줘|말해줘|얘기해줘|해주세요)?',
)


def _whole(pattern, text):
    k = key(text)
    return bool(k) and pattern.fullmatch(k) is not None


def is_story_request(question):
    try:
        return _whole(STORY_REQUEST, question)
    except Exception:
        return False


def is_elaboration(question):
    try:
        return _whole(ELABORATION, question)
    except Exception:
        return False


def quick_kind(question):
    """greeting | identity | help | realtime, or None when the utterance is anything more than the move."""
    try:
        k = key(question)
        if not k:
            return None
        for kind, pattern in (('greeting', GREETING), ('identity', IDENTITY), ('help', HELP), ('realtime', REALTIME)):
            if pattern.fullmatch(k):
                return kind
        return None
    except Exception:
        return None


# --- replies ---------------------------------------------------------------------------------

_INTRO = {
    '아루': '안녕하세요, 아산1리의 가상 안내자이자 기억지기인 아루예요. 마을의 장소가 예전과 어떻게 달라졌는지 기록을 함께 살펴봐요.',
    '다온': '안녕하세요, 아산1리의 가상 안내자이자 이야기지기인 다온이에요. 이웃들이 들려준 이야기를 구술 기록에서 찾아 들려드릴게요.',
}
_OFFER = {
    '아루': '예를 들면 ‘아산1리가 어디야?’, ‘가볼 만한 곳 추천해줘’, ‘여민루가 뭐야?’처럼 물어보셔도 좋아요.',
    '다온': '예를 들면 ‘재밌는 옛이야기 하나 들려줘’, ‘어르신들은 무슨 얘기 하셔?’, ‘아산1리가 어디야?’처럼 물어보셔도 좋아요.',
}
_IDENTITY = {
    '아루': ('저는 아산1리를 안내하는 가상 안내자 아루예요. 사람이 아니라 AI이고, 마을 주민 인터뷰와 마을 책, 공공 기록에 '
             '나온 내용만 바탕으로 장소가 어떻게 달라졌는지 알려드려요. 그 밖의 일은 제가 알 수 없어요.'),
    '다온': ('저는 아산1리를 안내하는 가상 안내자 다온이에요. 사람이 아니라 AI이고, 마을 주민 인터뷰와 마을 책, 공공 기록에 '
             '나온 내용만 바탕으로 이웃들이 들려준 이야기를 전해 드려요. 그 밖의 일은 제가 알 수 없어요.'),
}
_HELP = {
    '아루': ('이런 걸 물어보시면 돼요. ‘아산1리가 어디야?’, ‘가볼 만한 곳 추천해줘’, ‘여민루가 뭐야?’, '
             '‘마을에 사람이 얼마나 살아?’ 같은 질문이요. ‘지도 보여줘’나 ‘사진 있어?’라고 하면 약도와 현장 사진도 보여 드려요.'),
    '다온': ('이런 걸 물어보시면 돼요. ‘재밌는 옛이야기 하나 들려줘’, ‘어르신들은 무슨 얘기 하셔?’, ‘아산1리가 어디야?’, '
             '‘여민루가 뭐야?’ 같은 질문이요. ‘지도 보여줘’나 ‘사진 있어?’라고 하면 약도와 현장 사진도 보여 드려요.'),
}
_REALTIME = {
    '아루': '저는 날씨나 시각처럼 지금 바뀌는 정보는 알 수 없지만, ‘가볼 만한 곳 추천해줘’처럼 마을의 장소와 기록이라면 얼마든지 도와드릴게요.',
    '다온': '저는 날씨나 시각처럼 지금 바뀌는 정보는 알 수 없지만, ‘재밌는 옛이야기 하나 들려줘’처럼 이웃들의 이야기라면 얼마든지 들려드릴게요.',
}
_SUGGEST = {
    '아루': '대신 ‘가볼 만한 곳 추천해줘’나 ‘여민루가 뭐야?’ 같은 질문은 답해 드릴 수 있어요.',
    '다온': '대신 ‘재밌는 옛이야기 하나 들려줘’나 ‘어르신들은 무슨 얘기 하셔?’ 같은 질문은 답해 드릴 수 있어요.',
}
_NO_NEW_STORY = {
    '아루': '가지고 있는 기록 안에서는 아직 들려드리지 않은 새 이야기를 찾지 못했어요. 앞에서 말씀드린 내용이나 다른 장소를 물어보셔도 좋아요.',
    '다온': '가지고 있는 기록 안에서는 아직 들려드리지 않은 새 이야기를 찾지 못했어요. 앞에서 들려드린 이야기나 다른 장소를 물어보셔도 좋아요.',
}


def _persona(name):
    return name if name in _INTRO else '아루'


def quick_reply(kind, persona):
    name = _persona(persona)
    if kind == 'greeting':
        return _INTRO[name] + ' ' + _OFFER[name]
    return {'identity': _IDENTITY, 'help': _HELP, 'realtime': _REALTIME}[kind][name]


def no_new_story(persona):
    return _NO_NEW_STORY[_persona(persona)]


# --- elaboration / story helpers -------------------------------------------------------------

def cited_ids(turns):
    """Evidence ids kept in the stored citations of these turns (the session keeps four per turn)."""
    ids = set()
    for turn in turns or ():
        for anchor in (turn.get('citations') or []) if isinstance(turn, dict) else ():
            if isinstance(anchor, dict) and anchor.get('id'):
                ids.add(anchor['id'])
    return ids


def elaboration_target(question, previous):
    """The plan for a bare 'tell me more': resolve against the immediately previous turn.

    Returns {'turn': n, 'query': text} or None. The previous turn must have cited something;
    otherwise there is nothing to stay on and the normal pipeline decides. When the previous
    question was itself a bare elaboration the query comes from the nearest question that was not.
    """
    try:
        if not previous or not is_elaboration(question):
            return None
        if not previous[-1].get('citations'):
            return None
        for turn in reversed(previous):
            text = turn.get('question')
            if isinstance(text, str) and text.strip() and not is_elaboration(text):
                return {'turn': len(previous), 'query': text.strip()[:1200]}
        return None
    except Exception:
        return None


def cited_scene(turn, scene_rows):
    """1-based index of the scene whose passages the given turn cited, else 0."""
    try:
        ids = cited_ids([turn])
        for number, rows in enumerate(scene_rows, 1):
            if ids & {row['id'] for row in rows}:
                return number
    except Exception:
        pass
    return 0


def row_id(row):
    if isinstance(row, dict):
        return row.get('evidence_id') or row.get('id')
    return None


def drop_prior(rows, prior_ids, limit):
    """Rows whose evidence was not cited earlier (first `limit` of them), and the ids that were dropped."""
    kept = [row for row in rows if row_id(row) not in prior_ids]
    dropped = sorted({row_id(row) for row in rows} & set(prior_ids))
    return kept[:limit], dropped


# --- plain wording ---------------------------------------------------------------------------

_FRAME = re.compile(
    r'(?P<head>(?:해당 기록에는|인터뷰 당시 한 주민은|인터뷰 당시의 발화에는|해당 지면의 잠정 OCR 판독에는|오늘 날짜의 현장 기록에는) )'
    r'“(?P<q>[^”]*)”(?P<tail>라고 나와요\.|라고 말했어요\.|라는 말이 나와요\.)')
_SENTENCE_END = re.compile(r'[.!?。]+(?=\s|$)')
MAX_FRAME_QUOTE = 120


def _balanced(prefix):
    for opener, closer in (('(', ')'), ('‘', '’'), ('[', ']'), ('「', '」'), ('『', '』')):
        while prefix.count(opener) > prefix.count(closer):
            prefix = prefix[:prefix.rindex(opener)]
    return prefix.rstrip()


def shorten_quote(text, limit=MAX_FRAME_QUOTE):
    """A prefix of text: whole leading sentences within limit, else a hard cut, then an ellipsis."""
    if len(text) <= limit:
        return text
    end = 0
    for match in _SENTENCE_END.finditer(text):
        if match.end() > limit:
            break
        end = match.end()
    if end:
        prefix = text[:end]
    else:
        cut = text[:limit]
        space = cut.rfind(' ')
        prefix = _balanced(cut[:space] if space >= limit // 2 else cut)
    return prefix.rstrip() + '…'


def _frames(text):
    def cut(match):
        quote = match['q']
        if len(quote) <= MAX_FRAME_QUOTE:
            return match.group(0)
        return match['head'] + '“' + shorten_quote(quote) + '”' + match['tail']
    return _FRAME.sub(cut, text)


_LEAD = re.compile(r"""(^|(?<=[.!?。]) )방문객이 물은 (?:'[^']*'|‘[^’]*’|“[^”]*”|"[^"]*")에 대해,\s*""")
_QUOTED = re.compile(r'“[^”]*”')
_LIMITS = re.compile(
    r'(?P<k1>‘(?P<x>[^’‘]*)’에 관해서는 이 발췌에서 확인하기 어려워요\.)'
    r'|(?P<k2>일부 설명은 원문 인용과 대조해 확인하기 어려워요\.)'
    r'|(?P<k3>방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요\.)'
    r'|(?P<k4>이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요\.)')
_K2 = '더 자세한 내용은 기록에서 확인하지 못했어요.'
_K3 = '지금도 그런지는 가기 전에 한 번 확인해 보세요.'
_K4 = '그건 제가 가진 기록에서 찾지 못했어요.'


def _plain(answer, mode, persona):
    text = _LEAD.sub(r'\1', _frames(answer))
    held = []

    def hide(match):
        held.append(match.group(0))
        return '%d' % (len(held) - 1)

    text = _QUOTED.sub(hide, text)
    found = []
    for m in _LIMITS.finditer(text):
        if m['k1']:
            found.append((m, 1, f"{m['x']}에 대해서는 제가 가진 기록에서 찾지 못했어요."))
        elif m['k2']:
            found.append((m, 2, _K2))
        elif m['k3']:
            found.append((m, 3, _K3))
        else:
            found.append((m, 4, _K4))
    if found:
        kinds = {kind for _, kind, _ in found}
        pieces, keep, seen_three = [], [], False
        cursor = 0
        gaps = []
        for m, _, _ in found:
            gaps.append(text[cursor:m.start()].strip())
            cursor = m.end()
        gaps.append(text[cursor:].strip())
        contentless = not any(gaps)
        kept_main = False
        chosen = []
        for (m, kind, replacement) in found:
            if kind == 3:
                if contentless or seen_three:
                    chosen.append(None)
                else:
                    seen_three = True
                    chosen.append(replacement)
            elif kind == 2 and 1 in kinds:
                chosen.append(None)
            elif kept_main:
                chosen.append(None)
            else:
                kept_main = True
                chosen.append(replacement)
        for index, gap in enumerate(gaps):
            if gap:
                pieces.append(gap)
            if index < len(chosen) and chosen[index]:
                pieces.append(chosen[index])
        if contentless:
            if not kept_main:
                pieces.append(_K4)
            if mode == 'uncertain':
                pieces.append(_SUGGEST[_persona(persona)])
        text = ' '.join(pieces)
    return re.sub('(\\d+)', lambda m: held[int(m.group(1))], text)


def plain(answer, mode='', persona=None):
    """Visitor wording for the visible answer. Anything unexpected returns the answer untouched."""
    try:
        if not isinstance(answer, str) or not answer.strip():
            return answer
        return _plain(answer, mode, persona)
    except Exception:
        return answer
