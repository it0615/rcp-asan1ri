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


_HEAD_FILLER = re.compile(r'^(?:(?:음+|아+|오+|어+|와+|그럼|그러면|근데|그런데|자|저기|혹시|야|[ㅋㅎ]+)(?:[\s,.~!?…]+|$))+')
_TAIL_FILLER = re.compile(r'(?:[\s,.~!?…]+(?:음+|아+|오+|[ㅋㅎ]+))+$')


def key(text):
    """Matching form: normalised, fillers and laughter at the edges removed, lower case, no spaces or inner
    punctuation, persona vocative removed."""
    base = normalise(text)
    if not base or len(base) > MAX_UTTERANCE:
        return ''
    base = _TAIL_FILLER.sub('', _HEAD_FILLER.sub('', base))
    base = _INNER.sub('', ''.join(base.split()).lower())
    base = _VOCATIVE_HEAD.sub('', base)
    return _VOCATIVE_TAIL.sub('', base)


def _forms(k):
    """The key and its polite/cute variants (-요/-용/-욤/-염)."""
    yield k
    if k[-1:] in '용욤염':
        yield k[:-1] + '요'
    if k[-1:] in '요용욤염':
        yield k[:-1]


def _rx(*parts):
    return re.compile('(?:' + '|'.join(parts) + ')')


def _fits(pattern, text):
    k = key(text)
    return bool(k) and any(pattern.fullmatch(f) for f in _forms(k))


_GREET = (r'(?:안녕(?:하세요|하셔요|하세여|하십니까|하시죠|하신가요)?|안뇽(?:하세요)?|안냥|하이|헬로우?|ㅎㅇ|hi|hello|hey|'
          r'반가워(?:요)?|반갑습니다|반가워용|만나서반가워(?:요)?|만나서반갑습니다|처음뵙겠습니다|좋은아침|굿모닝)')
GREETING = re.compile(_GREET + '(?:' + _GREET + ')?')

_SUBJ = r'(?:너|넌|너는|너도|니가|네가|당신|당신은|당신도)'
_COP = r'(?:이?야|이니|이냐|이에요|예요|입니까|인가요|이세요|맞아|맞나요|맞니|인거야|인가|이죠|지|맞죠)'
_THING = r'(?:ai|에이아이|인공지능|사람|로봇|챗봇|봇|기계|컴퓨터|진짜사람|가짜)'
_WHO = r'(?:누구(?:야|니|냐|예요|에요|세요|입니까|인가요|임|신가요|죠|신데요)|뭐(?:야|니|냐|예요|에요|세요|입니까|인가요|임|죠))'
# Forms with an explicit self anchor fire at any point; the others only at the start of a conversation.
IDENTITY_ANCHORED = _rx(
    _SUBJ + r'(?:는|도)?' + _WHO,
    _SUBJ + r'(?:는|도)?뭐하는(?:애|앱|거|것|사람|분|프로그램|서비스)(?:야|니|냐|예요|에요|세요|입니까|인가요|임|죠)?',
    r'(?:누구|뭐)(?:야|냐|니)(?:너|넌)',
    r'누구(?:세요|십니까|신가요|시죠|신데요)',
    _SUBJ + r'(?:는|도)?' + _THING + _COP + '?',
    r'(?:' + _SUBJ + r'(?:의)?|네)이름(?:이)?(?:뭐(?:야|예요|에요|니|죠|냐)|뭔데|뭐죠)',
    r'자기소개(?:좀)?(?:해줘|해봐|해주세요|부탁해|해줄래|해주실래요|해주세요)?',
    r'너소개(?:좀)?(?:해줘|해봐|해주세요)',
)
IDENTITY_LOOSE = _rx(
    _THING + _COP,
    r'이름(?:이)?(?:뭐(?:야|예요|에요|니|죠|냐)|뭔데|뭐죠)|이름알려줘',
)

_ASK = (r'(?:뭐|뭘|무엇을?|무슨(?:것|질문|얘기|이야기|말)을?|어떤(?:것|질문|얘기|이야기|말)을?)(?:를|을|좀)?')
_OK = r'(?:돼|돼요|되나요|되니|될까요?|됩니까|되죠|되는데|되는거야|좋아|좋을까요?|좋아요|있어|있나요|있죠)'
HELP_ANCHORED = _rx(
    r'(?:그럼|그러면|이제|우선|그래서)?' + _ASK +
    r'(?:물어보면|물어봐도|물어보지|물어볼까|물어볼수있(?:어|나요|어요|을까|죠|는데)|질문하면|질문해도|'
    r'질문할수있(?:어|나요|어요|을까|죠|는데)|묻으면|말하면|얘기하면|이야기하면|'
    r'물어봐야(?:해|돼|해요|돼요|하나요|하죠|되나요|합니까)|질문해야(?:해|돼|해요|돼요|하나요|하죠|되나요|합니까))' + _OK + '?',
    r'(?:그럼|그러면|이제)?(?:뭐|뭘|무엇을?)(?:좀)?(?:할수있(?:어|나요|어요|니|죠|는데)|해줄수있(?:어|나요|어요|니|죠|는데)|'
    r'알려줄수있(?:어|나요|어요|니|죠|는데))',
    _SUBJ + r'(?:는|도)?' + _ASK + r'(?:할수있|해줄수있|알려줄수있|알고있)(?:어|나요|어요|니|죠|는데)',
    r'(?:좀)?도와(?:줘|줘요|주세요|주십시오|줄래|줄래요|줄수있어|주실래요)|도움(?:이필요해|이필요해요)|헬프|help',
    r'(?:뭐|뭘)도와줄수있(?:어|나요|어요)',
)
HELP_LOOSE = _rx(
    r'(?:그럼|그러면|이제)?(?:뭐|뭘|무엇을?)(?:좀)?(?:알고있(?:어|나요|어요|니|죠)|알아|알아요)',
    r'어떻게(?:쓰는|사용하는|이용하는|쓰면|사용하면|이용하면|써야)(?:거|건지|것|지|건데)?'
    r'(?:야|예요|에요|인가요|죠|돼|되나요|해|돼요)?',
    r'(?:사용법|쓰는법|이용방법|사용방법)(?:좀)?(?:알려줘|알려주세요)?',
    r'(?:뭐|뭘)(?:하면돼|해야돼|해야되나요|하면되나요|하면돼요|해야해|해야하나요)',
    r'어떻게시작(?:해|하면돼|하면되나요|하는거야)',
)

_NOW = r'(?:오늘|내일|모레|지금|현재|요즘|이번주말|이번주|주말|오늘밤|오늘저녁|오늘아침)'
_PLACE = r'(?:거기|여기|아산1리|아산|영인면|영인산)'
_WPREFIX = r'(?:' + _NOW + r')?(?:은|는|의|도)?(?:' + _PLACE + r')?(?:은|는|의|도|에|에서)?'
_WTOPIC = r'(?:날씨|기온|미세먼지|초미세먼지|황사|일기예보|강수확률)'
_WEND = (r'(?:어때|어때요|어떻게돼|어떻게되나요|어떤가요|어떠니|어떠냐|어떤지|어떤지알려줘|알려줘|알려줘요|알려주세요|'
         r'궁금해|궁금해요|좋아|좋아요|좋나요|맑아|맑나요|흐려|흐리나요|추워|추워요|더워|더워요|덥니|춥니|몇도야|몇도예요|'
         r'몇도인가요|몇도|얼마야|심해|심해요|나빠|나빠요|좋은가요|어떤가)')
_RAIN = r'(?:비|눈)(?:가|이)?(?:와|와요|오나요|올까|올까요|오니|오냐|옴|오는지알려줘|내려|내려요|내리나요|올것같아|올것같아요)'
_TIME_END = r'(?:야|예요|에요|니|인가요|지|입니까|죠|쯤)?'
_DATE_WORD = r'(?:며칠|몇일|몇월며칠|몇월몇일|무슨요일|날짜|몇월)'
_DATE_END = r'(?:이야|야|예요|에요|이에요|니|인가요|인지|지|입니까|죠|알려줘|좀알려줘|알려주세요)?'
# Weather words fire mid-topic only with an explicit now anchor, or as the bare "날씨 어때?".
REALTIME_ANCHORED = _rx(
    _NOW + r'(?:은|는|의|도)?(?:' + _PLACE + r')?(?:은|는|의|도|에|에서)?' + _WTOPIC + r'(?:은|는|이|가|도)?' + _WEND + '?',
    _NOW + r'(?:은|는|의|도)?(?:' + _PLACE + r')?(?:에|에서)?' + _RAIN,
    r'날씨(?:는|가)?(?:어때|어때요|어떻게돼|어떤가요|어떠니|어떠냐)?',
    r'(?:지금|현재)(?:이)?몇시' + _TIME_END,
    r'(?:지금|현재)(?:시간|시각)(?:이)?(?:몇시야|몇시|알려줘|뭐야|얼마야)?',
    r'(?:오늘|지금|오늘은|오늘이|오늘의|현재)(?:이)?' + _DATE_WORD + _DATE_END,
    r'오늘날짜(?:알려줘)?',
)
REALTIME_LOOSE = _rx(
    _WPREFIX + _WTOPIC + r'(?:은|는|이|가|도)?' + _WEND + '?',
    _WPREFIX + _RAIN,
    r'(?:이)?몇시' + _TIME_END,
    r'(?:이)?' + _DATE_WORD + _DATE_END,
    _WPREFIX + r'(?:온도|체감온도|강수량)(?:는|가|이)?' + _WEND + '?',
)

_THANKS = (r'(?:많이|정말|진짜|너무)?(?:고마워|고맙다|고맙습니다|고맙네요|감사합니다|감사해요|감사드려요|감사드립니다|감사|(?:ㄱㅅ)+|땡큐|땡스|'
           r'thanks|thankyou|thx)(?:많이|정말|요)?')
_BYE = (r'(?:안녕히(?:계세요|가세요|계십시오|가십시오)|잘있어|잘가|바이(?:바이)?|수고해|수고하세요|수고했어|다음에봐|또봐|굿바이|'
        r'bye(?:bye)?|이만갈게|갈게)(?:요)?')
THANKS = re.compile(_THANKS)
BYE = re.compile(_BYE)
CLOSING = re.compile(r'(?:응|네|넵|예)?(?:' + _THANKS + '|' + _BYE + r')(?:' + _THANKS + '|' + _BYE + ')?')
# Not a yes: said right after the bot offered something, it closes the offer.
DECLINE = re.compile(r'(?:그래)?(?:알겠어|알았어|알겠습니다)(?:요)?|괜찮아(?:요)?|아니(?:야|요|에요)?|아냐|됐어(?:요)?|됐어요|싫어(?:요)?')
ACK = re.compile(r'(?:응+|네+|넵+|넹|넴|예|웅|ㅇ+|알겠어(?:요)?|알겠습니다|알았어(?:요)?|알았습니다|오키|오케이|ㅇㅋ|ok|okay)')
MOOD = re.compile(r'(?:심심(?:해|하다|하네|한데)?|지루(?:해|하다|하네)|외로워|외롭다|외롭네|우울해|우울하다|졸려|졸리다|'
                  r'배고파|배고프다|배고프네|피곤해|피곤하다)')
_ARRIVE = (r'(?:[가-힣a-z0-9]*?(?:qr|큐알|링크|주소|사이트|페이지)[가-힣a-z0-9]*?(?:는데|더니|고|서)|'
           r'[가-힣]*?(?:들어왔|눌렀|접속했)(?:는데|더니))')
_SERVICE = r'(?:이사이트|이챗봇|이앱|이서비스|이페이지|이화면|이홈페이지)(?:가|는|은)?'
_GENERIC = r'(?:이게|이건|이거|여기|여긴)(?:가|는|은)?'
_WHATIS = (r'(?:뭐(?:야|예요|에요|지|죠|냐|니|하는(?:거|것|사이트|앱|서비스)(?:야|예요|에요|죠|인가요|냐|니)?)|뭔가요|뭡니까)')
# Naming the service explicitly works on any turn without citations; "이게 뭐야?" only opens a session.
WHATIS_SERVICE = re.compile(r'(?:' + _ARRIVE + r')?' + _SERVICE + _WHATIS)
WHATIS = re.compile(r'(?:' + _ARRIVE + r')?' + _GENERIC + _WHATIS)

_STORY_F = r'(?:얘기|이야기|옛날얘기|옛날이야기|옛이야기|옛얘기|스토리|썰|일화|사연|경험담)'
_STORY_A = r'(?:거|것|건|걸)'
_DO = (r'(?:해줘|해줘요|해주세요|해주실래요|해봐|해봐요|해줄래|해줄래요|해줄수있어|들려줘|들려줘요|들려주세요|들려주실래요|들려줄래|'
       r'들려줄래요|들려줄수있어|알려줘|알려줘요|알려주세요|말해줘|말해줘요|말해주세요|보여줘|없어|없나요|없을까|있어|있나요|있을까)')
_LEAD = r'(?:그럼|그러면|음|아|그리고|근데)?'
STORY_FIRM = _rx(
    _LEAD + r'(?:또)?(?:다른|딴|새로운)' + _STORY_F + r'(?:도|는|를|을|가|좀)?(?:좀)?(?:더)?' + _DO + '?',
    _LEAD + r'(?:또)?(?:하나|한번)(?:더|만더)(?:해줘|해줘요|들려줘|들려줘요|말해줘|알려줘|해주세요|들려주세요|해봐)?',
    _LEAD + r'또' + _STORY_F + r'?(?:를|도)?(?:들려줘|해줘|말해줘|알려줘|들려주세요|해주세요|들려줄래|해줄래|들려줘요|해줘요|'
    r'얘기해줘|이야기해줘|얘기해주세요|이야기해주세요)',
    r'(?:또)?(?:다른)?' + _STORY_F + r'(?:를|도)?(?:하나|한번)더(?:해줘|들려줘|해주세요|들려주세요)?',
)
# "다른 거 / 다른 건" alone: another story only when the last cited answer was a story.
STORY_AMBIGUOUS = _rx(
    _LEAD + r'(?:또)?(?:다른|딴)' + _STORY_A + r'(?:도|는|를|은|좀)?(?:좀)?(?:더)?' + _DO + '?',
)

ELABORATION = _rx(
    r'(?:좀|조금|더|좀더)?자세(?:히|하게)(?:좀)?(?:더)?(?:알려줘|알려줘요|알려주세요|말해줘|말해줘요|말해주세요|설명해줘|'
    r'설명해줘요|설명해주세요|얘기해줘|얘기해줘요|이야기해줘|들려줘|들려줘요|들려주세요|해줘|해주세요|알려줄래|알려줄래요|말해봐)?',
    r'(?:좀|조금)?더(?:알려줘|말해줘|얘기해줘|이야기해줘|설명해줘|들려줘|알려주세요|말해주세요|얘기해주세요|'
    r'이야기해주세요|설명해주세요|들려주세요|얘기해봐|말해봐|알려줄래|들려줄래|알려줘요|말해줘요|얘기해줘요|설명해줘요|들려줘요)',
    r'좀더(?:알려줘|말해줘|얘기해줘|이야기해줘|설명해줘|들려줘|알려주세요|말해주세요|얘기해주세요|설명해주세요)',
    r'그래서(?:요)?',
    r'그(?:다음|뒤|후|이후)(?:은|는|엔|에는|로는|에)?(?:요)?(?:어떻게됐어|어떻게됐나요|어떻게돼|뭐야|뭐)?',
    r'계속(?:해줘|해|해주세요|말해줘|얘기해줘|이어서해줘|해줘요)?',
    r'이어서(?:해줘|말해줘|얘기해줘|해주세요)?',
)

_STORY_WORDS = re.compile(r'얘기|이야기|옛날|옛이야기|썰|일화|사연|경험담|스토리')


def is_story_request(question, story_context=False):
    """Another story. A bare 'another one' counts only when the last cited answer was a story."""
    try:
        if _fits(STORY_FIRM, question):
            return True
        return bool(story_context) and _fits(STORY_AMBIGUOUS, question)
    except Exception:
        return False


def is_elaboration(question):
    try:
        return _fits(ELABORATION, question)
    except Exception:
        return False


def story_context(previous, kind_of=None):
    """True when the latest turn that cited anything told a story."""
    try:
        for turn in reversed(previous or ()):
            ids = [a.get('id') for a in (turn.get('citations') or []) if isinstance(a, dict)]
            if not ids:
                continue
            question = turn.get('question') or ''
            if is_story_request(question, True) or _STORY_WORDS.search(question):
                return True
            return bool(kind_of) and any(kind_of(i) == 'audio' for i in ids if i)
    except Exception:
        pass
    return False


def quick_kind(question, mid_topic=False, after_question=False, first_turn=None, offer_pending=False):
    """greeting | identity | help | realtime | closing | mood | whatis, or None when the utterance is more than the move.

    mid_topic is True when the previous turn cited records: forms without an explicit self or now anchor
    ("이름이 뭐야?", "몇 시야?", "뭐 하면 돼?", "이게 뭐야?") are then follow-ups, not conversation moves.
    after_question is True when the previous answer asked the visitor something: a bare "네" answers it.
    """
    try:
        k = key(question)
        if not k:
            return None
        table = [('greeting', GREETING), ('identity', IDENTITY_ANCHORED), ('help', HELP_ANCHORED),
                 ('realtime', REALTIME_ANCHORED), ('closing', CLOSING), ('mood', MOOD)]
        if offer_pending and not _asks_back(question):
            table.append(('closing', DECLINE))
        if not mid_topic:
            table += [('identity', IDENTITY_LOOSE), ('help', HELP_LOOSE), ('realtime', REALTIME_LOOSE),
                      ('whatis', WHATIS_SERVICE)]
            if first_turn is None or first_turn:
                table.append(('whatis', WHATIS))
            if not after_question and not _asks_back(question):
                table.append(('closing', ACK))
        for kind, pattern in table:
            if any(pattern.fullmatch(f) for f in _forms(k)):
                return kind
        return None
    except Exception:
        return None


def closing_kind(question):
    if any(DECLINE.fullmatch(f) for f in _forms(key(question))) and not any(ACK.fullmatch(f) for f in _forms(key(question))):
        return 'decline'
    return 'thanks' if re.search('고마|고맙|감사|ㄱㅅ|땡큐|땡스|thank|thx', key(question)) else \
        ('bye' if any(BYE.search(f) for f in _forms(key(question))) else 'ack')


def mood_kind(question):
    k = key(question)
    for name, marks in (('bored', ('심심', '지루')), ('lonely', ('외로', '외롭', '우울')), ('tired', ('졸', '피곤')),
                        ('hungry', ('배고',))):
        if any(m in k for m in marks):
            return name
    return 'bored'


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
# The example each offering reply shows is the question an accepted offer runs: one source for both.
_OFFERED = {'아루': '가볼 만한 곳 추천해줘', '다온': '재밌는 얘기 해줘'}
_OFFERED_HUNGRY = '맛집 있어?'
_REALTIME = {
    '아루': '저는 날씨나 시각처럼 지금 바뀌는 정보는 알 수 없지만, ‘' + _OFFERED['아루'] + '’처럼 마을의 장소와 기록이라면 얼마든지 도와드릴게요.',
    '다온': '저는 날씨나 시각처럼 지금 바뀌는 정보는 알 수 없지만, ‘' + _OFFERED['다온'] + '’처럼 이웃들의 이야기라면 얼마든지 들려드릴게요.',
}
_NO_NEW_STORY = {
    '아루': '가지고 있는 기록 안에서는 아직 들려드리지 않은 새 이야기를 찾지 못했어요. 앞에서 말씀드린 내용이나 다른 장소를 물어보셔도 좋아요.',
    '다온': '가지고 있는 기록 안에서는 아직 들려드리지 않은 새 이야기를 찾지 못했어요. 앞에서 들려드린 이야기나 다른 장소를 물어보셔도 좋아요.',
}


_STARTERS = {
    ('아루', '여민루는 어떤 곳인가요?'): ('aru_yeominru',
        '여민루는 옛 아산 관아의 입구를 지키던 누각이에요. 조선 태종 때 현감 최안정이 주민들의 도움을 얻어 세웠다고 전하고, '
        '현판 기록으로는 1834년에 다시 세운 것으로 보여요. ‘여민’은 백성을 위한다는 뜻이에요. 아래층 세 칸은 사람들이 오가던 '
        '통로였고, 마을 어르신들께는 어릴 적 기둥을 타고 올라가 놀던 곳이기도 해요. 기록집 ‘장소로 이어지는 기억’ 장에 사진과 함께 실려 있어요.'),
    ('아루', '아산1리의 옛 풍경을 들려주세요.'): ('aru_old_scenes',
        '아산리는 옛 고을의 중심이었어요. 1914년에 세 군이 합쳐진 뒤 군청이 이곳 영인면 아산리에 있었고, 1922년에 온양으로 '
        '옮겨 갔어요. 주민들 기억으로는 예전에 마을 길이 시장 노릇을 했고, 일제강점기에 새 시가지가 생기면서 장터가 따로 '
        '만들어졌다고 해요. 그 장은 1975년에서 1980년 무렵 사라진 것으로 기억하세요. 옛 사진과 지금 모습은 기록집 ‘그때의 사진, 오늘의 풍경’ 장에서 '
        '나란히 볼 수 있어요.'),
    ('다온', '마을 주민의 기억을 어떻게 모았나요?'): ('daon_how_collected',
        '아산1리를 여러 차례 찾아가 어르신들을 만나고, 이야기를 듣고, 받아 적으면서 모았어요. 어르신들과 나눈 대화, 어르신들이 '
        '직접 쓰신 자서전, 마을에서 찍은 사진을 함께 살피며 기록집으로 엮었지요. 어르신들과 함께 식사한 사진도 실려 있어요. '
        '기록집 ‘주민의 말, 만남의 기록’ 장에 그 과정이 담겨 있어요.'),
    ('다온', '기록집에는 어떤 이야기가 담겨 있나요?'): ('daon_book_contents',
        '이 기록집 ‘기억: 이음 충남 · 아산1리 마을기억 기록집’은 일곱 장으로 되어 있어요. 옛 고을의 중심이던 아산리 이야기에서 '
        '시작해, 그때의 사진과 오늘의 풍경, 주민의 말과 만남의 기록, 여민루와 향교처럼 장소로 이어지는 기억, 함께 걸으며 남긴 '
        '장면들, 기억을 들려주신 어르신들 순서로 이어져요. 마지막 장에는 기록 정보와 함께한 사람들이 실려 있어요. 궁금한 장이 '
        '있으면 ‘여민루 이야기 들려줘’처럼 물어봐 주세요.'),
}


def starter_answer(question, persona):
    """(key, text) for the exact starter-button question of this persona, else None. Never raises."""
    try:
        if not isinstance(question, str) or persona not in ('아루', '다온'):
            return None
        text = ' '.join(question.split()).rstrip('.?!~ ')
        for (owner, button), found in _STARTERS.items():
            if owner == persona and text == button.rstrip('.?!~ '):
                return found
    except Exception:
        return None
    return None


def _persona(name):
    return name if name in _INTRO else '아루'


_WHATIS_TEXT = {
    '아루': '여기는 아산1리 마을 기록을 바탕으로 답하는 가상 안내자 아루예요. 마을 주민 인터뷰와 마을 책, 공공 기록에 나온 장소 이야기를 알려드려요. ',
    '다온': '여기는 아산1리 마을 기록을 바탕으로 답하는 가상 안내자 다온이에요. 마을 주민 인터뷰와 마을 책, 공공 기록에 나온 이웃들의 이야기를 들려드려요. ',
}
_CLOSING = {
    'thanks': {'아루': '도움이 됐다니 기뻐요. 마을 장소가 또 궁금해지면 언제든 다시 찾아 주세요.',
               '다온': '도움이 됐다니 기뻐요. 이웃들의 이야기가 또 궁금해지면 언제든 다시 찾아 주세요.'},
    'bye': {'아루': '안녕히 가세요. 아산1리가 궁금해지면 또 놀러 오세요.',
            '다온': '안녕히 가세요. 이웃들의 이야기가 그리워지면 또 놀러 오세요.'},
    'decline': {'아루': '알겠어요. 필요하면 언제든 말씀해 주세요.', '다온': '알겠어요. 필요하면 언제든 말씀해 주세요.'},
    'ack': {'아루': '네, 좋아요. 궁금한 게 더 있으면 편하게 물어봐 주세요.',
            '다온': '네, 좋아요. 궁금한 게 더 있으면 편하게 물어봐 주세요.'},
}
_MOOD_OPEN = {'bored': '심심하셨군요.', 'lonely': '마음이 쓸쓸하셨나 봐요.', 'tired': '피곤하신가 봐요.', 'hungry': '배가 고프시군요.'}
_MOOD_OFFER = {
    '아루': '그럼 마을을 천천히 둘러보는 기분으로 ‘' + _OFFERED['아루'] + '’라고 물어보세요.',
    '다온': '그럼 옛이야기 하나 들려드릴까요? ‘' + _OFFERED['다온'] + '’라고 해 보세요.',
}
_MOOD_HUNGRY = {
    '아루': '‘' + _OFFERED_HUNGRY + '’라고 물어보시면 기록에 있는 곳을 알려드려요.',
    '다온': '‘' + _OFFERED_HUNGRY + '’라고 물어보시면 기록에 있는 곳을 알려드려요.',
}


ACCEPT = re.compile(r'(?:응+|네+|넵+|넹|예|어|웅|ㅇ+|좋아|좋아요|그래|그래요|그래그래|해줘|해줘요|들려줘|들려줘요|부탁해|부탁해요|오케이|ㅇㅋ|ok|okay)')


def offered_question(kind, persona, question=None):
    """The question a quick reply offers to run ("shall I...?": mood and realtime only; lists of examples offer none)."""
    name = _persona(persona)
    if kind == 'mood':
        return _OFFERED_HUNGRY if mood_kind(question or '') == 'hungry' else _OFFERED[name]
    if kind == 'realtime':
        return _OFFERED[name]
    return None


def _asks_back(question):
    return isinstance(question, str) and question.rstrip().endswith(('?', '？'))


def is_accept(question):
    """A bare yes to the bot's own offer."""
    try:
        if _asks_back(question):  # "네?" questions the bot, it does not accept
            return False
        k = key(question) or ''.join(normalise(question).split()).lower()  # a bare 어 is stripped as a filler
        return bool(k) and any(ACCEPT.fullmatch(f) for f in _forms(k))
    except Exception:
        return False


def quick_reply(kind, persona, question=None):
    name = _persona(persona)
    if kind == 'greeting':
        return _INTRO[name] + ' ' + _OFFER[name]
    if kind == 'whatis':
        return _WHATIS_TEXT[name] + _OFFER[name]
    if kind == 'closing':
        return _CLOSING[closing_kind(question or '')][name]
    if kind == 'mood':
        sub = mood_kind(question or '')
        return _MOOD_OPEN[sub] + ' ' + (_MOOD_HUNGRY if sub == 'hungry' else _MOOD_OFFER)[name]
    return {'identity': _IDENTITY, 'help': _HELP, 'realtime': _REALTIME}[kind][name]


_NO_MORE = {
    '아루': '이 이야기는 기록에 여기까지만 남아 있어요. 다른 이야기가 궁금하면 ‘다른 얘기 해줘’라고 해 주세요.',
    '다온': '이 이야기는 기록에 여기까지만 남아 있어요. 다른 이야기가 궁금하면 ‘다른 얘기 해줘’라고 해 주세요.',
}


def no_more_detail(persona):
    return _NO_MORE[_persona(persona)]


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


def scene_chain(previous, scene_rows):
    """(scene number, evidence ids cited by the unbroken chain of latest turns that cited that scene)."""
    try:
        number = cited_scene(previous[-1], scene_rows)
        if not number:
            return 0, set()
        ids = set()
        for turn in reversed(previous):
            if cited_scene(turn, scene_rows) != number:
                break
            ids |= cited_ids([turn])
        return number, ids
    except Exception:
        return 0, set()


_ORAL_CONTENT = {'recollection', 'traditional_narrative'}


def oral_turn(turn, kind_of=None):
    """Did this turn cite oral evidence (resident interview or folklore recording)?

    All of: citations exist, every cited id is an audio (interview or recording) row, and the stored source
    request asked for a recollection or a traditional narrative. A turn that cited any document, book or
    public record is not an oral turn. (Fixed scenes are recognised separately by `scene_chain`.)
    """
    try:
        ids = [a.get('id') for a in (turn.get('citations') or []) if isinstance(a, dict) and a.get('id')]
        if not ids:
            return False
        if (turn.get('source_request') or {}).get('content') not in _ORAL_CONTENT:
            return False
        return bool(kind_of) and all(kind_of(i) == 'audio' for i in ids)
    except Exception:
        return False


def oral_chain(previous, kind_of=None):
    """Evidence ids cited by the unbroken run of latest turns that cited oral evidence (empty if the last did not)."""
    ids = set()
    try:
        for turn in reversed(previous or ()):
            if not oral_turn(turn, kind_of):
                break
            ids |= cited_ids([turn])
    except Exception:
        return set()
    return ids


def row_id(row):
    if isinstance(row, dict):
        return row.get('evidence_id') or row.get('id')
    return None


def drop_prior(rows, prior_ids, limit):
    """Remove (in place, so a RankedSources keeps its type, windows and supplement) the rows whose evidence
    was cited earlier and cut the list back to `limit`. Returns the ids that were dropped."""
    dropped = sorted({row_id(row) for row in rows} & set(prior_ids))
    rows[:] = [row for row in rows if row_id(row) not in prior_ids][:limit]
    return dropped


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


MIN_FRAME_QUOTE = 40


def shorten_quote(text, limit=MAX_FRAME_QUOTE):
    """A prefix of text: whole leading sentences ending between 40 and 120 characters, else a cut at the last
    space before the limit (else at the limit), then an ellipsis."""
    if len(text) <= limit:
        return text
    end = 0
    for match in _SENTENCE_END.finditer(text):
        if match.end() > limit:
            break
        if match.end() >= MIN_FRAME_QUOTE:
            end = match.end()
    if end:
        prefix = text[:end]
    else:
        cut = text[:limit]
        space = cut.rfind(' ')
        prefix = (cut[:space] if space > 0 else cut).rstrip()
        balanced = _balanced(prefix)
        prefix = balanced if len(balanced) >= MIN_FRAME_QUOTE else prefix
    return prefix.rstrip() + '…'


def _frames(text):
    def cut(match):
        quote = match['q']
        if len(quote) <= MAX_FRAME_QUOTE:
            return match.group(0)
        return match['head'] + '“' + shorten_quote(quote) + '”' + match['tail']
    return _FRAME.sub(cut, text)


_LEAD_IN = re.compile(r"""(^|(?<=[.!?。]) )방문객이 물은 (?:'[^']*'|‘[^’]*’|\d+|"[^"]*")에 대해,[ \t]*""")
_QUOTED = re.compile(r'“[^”]*”')
_LIMITS = re.compile(
    r'(?P<k1>‘(?P<x>[^’‘]*)’에 관해서는 이 발췌에서 확인하기 어려워요\.)'
    r'|(?P<k2>일부 설명은 원문 인용과 대조해 확인하기 어려워요\.)'
    r'|(?P<k3>방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요\.)'
    r'|(?P<k4>이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요\.)')
_K2 = '더 자세한 내용은 기록에서 확인하지 못했어요.'
_K3 = '지금도 그런지는 가기 전에 한 번 확인해 보세요.'
_K4 = '그건 제가 가진 기록에서 찾지 못했어요.'
_QUOTED_OTHER = re.compile(r'‘[^’]*’|"[^"]*"|\'[^\']*\'')
# Quotations of a source: nothing inside them is ever edited. A ‘X’ followed by the limit wording is the topic of rule 1.
_MASKED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|〈[^〉]*〉|"[^"]*"|\'[^\']*\'|‘[^’]*’(?!에 관해서는 이 발췌에서)')
_EXCERPT = re.compile(r'이 발췌(?P<j>[가-힣]{0,6})(?![가-힣])')
# What follows 기록 (a consonant-final noun) for each tail we know; any other tail leaves the sentence unedited.
_TAILS = {
    '': '', '와': '과', '와는': '과는', '와도': '과도', '로': '으로', '로는': '으로는', '로서': '으로서', '로써': '으로써',
    '로도': '으로도', '로만': '으로만', '로부터': '으로부터', '가': '이', '는': '은', '를': '을', '랑': '이랑',
    '라고': '이라고', '나': '이나', '든': '이든', '야': '이야', '라는': '이라는', '라서': '이라서', '라도': '이라도',
    '라면': '이라면', '예요': '이에요', '였어요': '이었어요', '였다': '이었다', '는요': '은요', '를요': '을요', '다': '이다',
    '에': '에', '에는': '에는', '에도': '에도', '에만': '에만', '도': '도', '만': '만', '의': '의', '까지': '까지',
    '부터': '부터', '처럼': '처럼', '보다': '보다', '께': '께', '마저': '마저', '조차': '조차',
    '과': '과', '과는': '과는', '과도': '과도', '은': '은', '이': '이', '을': '을', '으로': '으로', '으로는': '으로는',
    '으로서': '으로서', '으로써': '으로써', '으로도': '으로도', '으로만': '으로만', '으로부터': '으로부터',
    '이랑': '이랑', '이라고': '이라고', '이나': '이나', '이든': '이든', '이야': '이야', '이라는': '이라는',
    '이라서': '이라서', '이라도': '이라도', '이라면': '이라면', '이에요': '이에요', '이었어요': '이었어요',
    '이다': '이다', '은요': '은요', '을요': '을요',
}


def _supported(match):
    tail = match['j']
    return tail in _TAILS or tail.startswith('에서')


def _excerpt(match):
    tail = match['j']
    if tail.startswith('에서'):
        return '제가 가진 기록' + tail
    return '이 기록' + _TAILS[tail]


def _rewrite_excerpt(text):
    """이 발췌 -> 이 기록 with the right particle, sentence by sentence; a sentence with a tail we do not know is kept as is."""
    parts = re.split(r'((?<=[.!?])\s+)', text)
    for i in range(0, len(parts), 2):
        found = list(_EXCERPT.finditer(parts[i]))
        if found and all(_supported(m) for m in found):
            parts[i] = _EXCERPT.sub(_excerpt, parts[i])
    return ''.join(parts)


def _quotes_ok(text):
    """“ ” must pair up and must not nest in the same style, or no rewriting is attempted."""
    depth = 0
    for ch in text:
        if ch == '“':
            depth += 1
            if depth > 1:
                return False
        elif ch == '”':
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


_MARKER = re.compile(r'[ \t]*\[(?:청취 ?불명|불명|웃음|겹침|침묵|박수|기침|잡음|중략)\][ \t]*')
_NOT_FOUND = re.compile(r'(?:확인하기 어려워요|확인하기 어렵습니다|확인되지 않(?:았어요|아요|았습니다|습니다)|찾지 못(?:했어요|했습니다|해요)|'
                        r'언급이 없(?:어요|습니다)|나와 있지 않(?:아요|습니다)|기록에 없(?:어요|습니다)|자료에 없(?:어요|습니다))[.]?$')
_ADJACENT_FRAME = re.compile('(해당 기록에는 )(\\d+)(라고 나와요\\.)')

_NEGATIVE = re.compile(r'확인되지 않|확인하기 어렵|찾지 못|나와 있지 않|적혀 있지 않|기록에 없|자료에 없')
_FRAME_SENTENCE = re.compile(r'(?: |^)(?:해당 기록에는|인터뷰 당시 한 주민은|인터뷰 당시의 발화에는|해당 지면의 잠정 OCR 판독에는|'
                             r'오늘 날짜의 현장 기록에는) \d+(?:라고 나와요|라고 말했어요|라는 말이 나와요)\.')
MAX_FRAMES = 3

_SUGGESTIONS = {
    '아루': ['가볼 만한 곳 추천해줘', '여민루가 뭐야?', '아산1리가 어디야?', '마을에 사람이 얼마나 살아?', '지도 보여줘',
            '마을 역사 좀 알려줘'],
    '다온': ['재밌는 옛이야기 하나 들려줘', '어르신들은 무슨 얘기 하셔?', '옛날엔 어땠어?', '살기 좋대?', '축제 같은 거 있어?',
            '아산1리가 어디야?'],
}


def suggestion(persona, asked=(), turns=0):
    """Two example questions the visitor has not asked yet, rotating with the number of turns so far."""
    options = _SUGGESTIONS[_persona(persona)]
    done = {key(q) for q in asked if isinstance(q, str)}
    fresh = [q for q in options if key(q) not in done]
    if not fresh:
        return ''
    start = (turns // 1) % len(fresh)
    picks = [fresh[(start + i) % len(fresh)] for i in range(min(2, len(fresh)))]
    return '대신 ' + '나 '.join('‘' + q + '’' for q in picks) + ' 같은 질문은 답해 드릴 수 있어요.'


def _words(topic):
    return [w for w in re.split(r'\s+', topic) if len(w) >= 2]


def _redundant(topic, content):
    """A content sentence already says the same absence: it names every one of at least two topic words
    (whole words, a trailing particle allowed) and says the records or the knowledge lack it."""
    words = _words(topic)
    if len(words) < 2:
        return False
    whole = [re.compile(r'(?<![가-힣A-Za-z0-9])' + re.escape(w) + r'(?:은|는|이|가|을|를|의|도|에|에서|로|으로|와|과|만)?(?![가-힣])')
             for w in words]
    for sentence in re.split(r'(?<=[.!?])\s+', content):
        if _NEGATIVE.search(sentence) and all(rx.search(sentence) for rx in whole):
            return True
    return False


_TOKEN = re.compile('\ue000(\\d+)\ue001')
_PRIVATE = re.compile('[\ue000-\uf8ff]')


def _restore(text, held):
    """Put masked quotations back, innermost placeholders included, whatever the nesting."""
    for _ in range(len(held) + 1):
        if not _TOKEN.search(text):
            break
        text = _TOKEN.sub(lambda m: held[int(m.group(1))] if int(m.group(1)) < len(held) else m.group(0), text)
    return text


def _plain(answer, mode, persona, asked=(), turns=0):
    if not _quotes_ok(answer):
        return answer
    text = _frames(answer)
    held = []

    def hide(match):
        held.append(match.group(0))
        return '%d' % (len(held) - 1)

    # Quotations are masked first: nothing inside them is edited, and a lead-in is only a lead-in outside one.
    text = _LEAD_IN.sub(r'\1', _MASKED.sub(hide, text))
    if _MARKER.search(text):
        # Listed transcription markers such as [청취불명] are not for visitors (quotations are already masked).
        cleaned = re.sub(r' {2,}', ' ', re.sub(r' +([.,!?])', r'\1', _MARKER.sub(' ', text))).strip(' \t')
        if not ''.join(re.sub('\ue000\\d+\ue001', 'x', cleaned).split()):
            return answer
        text = cleaned
    frames = list(_FRAME_SENTENCE.finditer(text))
    if len(frames) > MAX_FRAMES:
        for m in reversed(frames[MAX_FRAMES:]):
            text = text[:m.start()] + text[m.end():]
    text = _adjacent_frames(text)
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
    said_absent = False
    if found:
        kinds = {kind for _, kind, _ in found}
        rest = _LIMITS.sub('', text)
        contentless = not ''.join(rest.split())
        chosen, kept_main, seen_three = [], False, False
        for m, kind, replacement in found:
            before = [x for x in re.split(r'(?<=[.!?])\s+', _LIMITS.sub('', text[:m.start()]).strip()) if x]
            if kind == 3:
                keep = not contentless and not seen_three
                seen_three = seen_three or keep
            elif kind == 2 and 1 in kinds:
                keep = False
            elif kind == 1 and _absent_before(text[:m.start()]):
                # The sentence right before already says, about the records, that it was not found.
                keep = False
                said_absent = True
            elif kind == 1 and not contentless and _redundant(m['x'], rest):
                keep = False
            else:
                keep = not kept_main
                kept_main = kept_main or keep
            chosen.append(replacement if keep else None)
        # A limit about the question comes before the "check before you go" note.
        three = [i for i, (_, kind, _) in enumerate(found) if kind == 3 and chosen[i]]
        main = [i for i, (_, kind, _) in enumerate(found) if kind != 3 and chosen[i]]
        if three and main and three[0] < main[0]:
            chosen[three[0]], chosen[main[0]] = chosen[main[0]], chosen[three[0]]
        if contentless:
            pieces = [r for r in chosen if r]
            if not kept_main:
                pieces.append(_K4)
            if mode == 'uncertain':
                extra = suggestion(persona, asked, turns)
                if extra:
                    pieces.append(extra)
            text = ' '.join(pieces)
        else:
            out, cursor = [], 0
            for (m, _, _), replacement in zip(found, chosen):
                out.append(text[cursor:m.start()])
                cursor = m.end()
                if replacement:
                    out.append(replacement)
                else:
                    while cursor < len(text) and text[cursor] in ' \t':
                        cursor += 1
            out.append(text[cursor:])
            text = ''.join(out).rstrip(' \t') if cursor >= len(text) else ''.join(out)
    text = _QUOTED_OTHER.sub(hide, text)
    text = text.replace('방문객이 물은', '물으신').replace('제공된 자료에는', '제가 가진 기록에는').replace(
        '제공된 자료에서', '제가 가진 기록에서')
    text = _rewrite_excerpt(text)
    sentences = [x for x in re.split(r'(?<=[.!?])\s+', text.strip()) if x]
    if said_absent and sentences and all(_NOT_FOUND.search(x) for x in sentences) and '답해 드릴 수 있어요' not in text:
        # Only not-found sentences are left: the same one suggestion as for an unanswered question.
        extra = suggestion(persona, asked, turns)
        if extra:
            text = text.rstrip() + ' ' + extra
    return _restore(text, held)


def _absent_before(head):
    sentences = [x for x in re.split(r'(?<=[.!?])\s+', head.strip()) if x]
    last = sentences[-1] if sentences else ''
    return bool(not _LIMITS.search(last) and _NOT_FOUND.search(last) and re.search('기록|자료|발췌', last))


def _adjacent_frames(text):
    """Two or more adjacent 해당 기록에는 frames: the second and later read 또 “…”라고도 나와요. (resident frames are left)."""
    out, cursor, previous_end = [], 0, None
    for m in _ADJACENT_FRAME.finditer(text):
        if previous_end is not None and m.start() == previous_end + 1 and text[previous_end] == ' ':
            out.append(text[cursor:m.start()])
            out.append('또 ' + m.group(2) + '라고도 나와요.')
            cursor = m.end()
        previous_end = m.end()
    out.append(text[cursor:])
    return ''.join(out)


def plain(answer, mode='', persona=None, asked=(), turns=0):
    """Visitor wording for the visible answer. Anything unexpected returns the answer untouched."""
    try:
        if not isinstance(answer, str) or not answer.strip():
            return answer
        if _PRIVATE.search(answer):
            return answer  # the masking characters are not safe to use on this text
        result = _plain(answer, mode, persona, asked, turns)
        return answer if _PRIVATE.search(result) else result
    except Exception:
        return answer
