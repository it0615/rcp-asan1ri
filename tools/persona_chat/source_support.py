"""Canonical excerpt context and literal-year checks for source answers."""
from collections import defaultdict
import re
import unicodedata

from .search import terms


RECORDING_ORDER_RULE = (
    ' recording_start_seconds는 같은 source_id의 녹음 안에서의 발화 위치입니다. '
    '사건의 시간을 뜻하지 않습니다. 사건 순서는 그 대목의 시간 연결 표현과 이어지는 발화로 판단하세요. '
    '앞에서 활동을 미리 언급한 대목과 뒤에서 그 순서를 구체적으로 말하는 대목을 구분하세요. '
    '시간구와 수단은 원문이 연결한 행위에만 붙이세요. 앞뒤의 다른 행위, 인물, 장소에 옮겨 붙이지 마세요. '
    '순서나 관계를 말하려면 그 연결을 뒷받침하는 인용도 선택하고, 원문에서 순서가 불분명하면 확정하지 마세요.'
)

RELATION_SUPPORT_RULE = (
    ' 인용에 단어가 함께 나오더라도 연결된 사실인지 확인하세요. 발화에서 여러 이름을 열거하거나 '
    '장소를 가리킨 뒤 말을 바꿨다면, 열거한 대상을 모두 그 장소에 두지 마세요. '
    '한 문단에 여러 난방 방식이 나오면 각각의 연료·설비·효과를 근거가 연결한 그대로 구분하세요. '
    '예를 들어 “숯을 조금 썼고, 다른 방은 화로라 장작을 땠다”는 숯을 화로에 넣었다는 근거가 아닙니다. '
    '검토 메모가 장소나 관계를 미확인으로 두면 사실로 확정하지 마세요. '
    '말이 중간에 끊겼다면 등장하는 물건만으로 실제 사용이나 이어진 행동을 단정하지 마세요.'
)

EXCERPT_SCOPE_RULE = (
    ' 확인한 범위는 검색된 발췌입니다. 값이나 이름을 찾지 못했으면 “지금 확인한 발췌로는 알 수 없어요”라고 말하세요. '
    '“책에 적혀 있지 않아요”, “인터뷰 어디에도 안 나와요”, “전체를 확인했어요”처럼 범위를 넓히지 마세요. '
    '자료 자체가 명시한 부재는 원래 화자에게 귀속해 그 범위만 전달하세요.'
)

CONTRAST_COVERAGE_RULE = (
    '질문이 이유나 차이를 묻고 관련 원문에 대조가 있으면, 대조 표지 앞과 뒤가 각각 어떤 관점을 말하는지 확인하세요. '
    '부탁의 내용이나 한쪽의 사정만 답하면 대비가 빠집니다. “누구에게는 무엇이었지만, 다른 쪽에게는 무엇이었다”처럼 '
    '질문에 필요한 양쪽 내용을 본문에 담고 각각의 원문을 인용하세요. 질문과 무관한 대조는 생략하세요. '
    '주체가 다르거나 이어지는지 불분명한 발화를 하나로 합치지 마세요.'
)

_EXPLANATION_REQUEST = re.compile(r'왜|이유|까닭|어째서|어쩌다가|어떻게\s*달랐|차이|대조|비교')
_CONTRAST_MARKER = re.compile(r'(?:[가-힣]+지만|[가-힣]+(?:인데도|었는데도|면서도)|반면(?:에)?|반대로)(?=$|[\s,.!?。！？])')
_TRAILING_CONTRAST = re.compile(r'(?:지만|인데도|었는데도|면서도)[\s,.!?。！？]*$')
_PROCESS_REQUEST = re.compile(r'어떻게|어떤\s*방식|무슨\s*방법|무얼\s*해서')
_FREQUENCY = re.compile(r'(?<![가-힣])(?:자주|곧잘|잦[았은]|빈번(?:히|하게))(?=$|[^가-힣])')
_FREQUENCY_EQUIVALENT = re.compile(r'(?<![가-힣])(?:자주|곧잘|잦[았은][가-힣]*|빈번[가-힣]*|반복해서|여러\s*번|종종)(?=$|[^가-힣])')
_LIFE_STAGE = (
    re.compile(r'젊(?:을|었을|은|었던|던)\s*(?:때|시절|적)|청년\s*(?:때|시절)'),
    re.compile(r'어(?:릴|렸을|린|렸던)\s*(?:때|시절|적)|어린\s*시절|어릴\s*적|유년\s*(?:때|시절)'),
)


def process_request(question):
    return bool(_PROCESS_REQUEST.search(question))


def missing_frequency(answer, quotes):
    """Detect an omitted frequent action when the answer shares its clause's wording."""
    if _FREQUENCY_EQUIVALENT.search(answer):
        return False
    answer_terms = {t for t in terms(answer) if len(t) >= 2}
    for quote in quotes:
        for clause in re.split(r'[.!?。！？\n]+', quote):
            if _FREQUENCY.search(clause) and answer_terms.intersection(terms(clause)):
                return True
    return False


def missing_life_stage(question, answer, quotes):
    if re.search(r'알\s*수\s*없|확인(?:할\s*수\s*없|되지\s*않|하기\s*어렵)', answer):
        return False
    return any(stage.search(question) and not any(stage.search(quote) for quote in quotes)
               for stage in _LIFE_STAGE)


def contrast_request(question):
    return bool(_EXPLANATION_REQUEST.search(question))


def contrast_windows(sources):
    """Yield a marked excerpt and its nearest adjacent excerpts from the same origin."""
    for index, source in enumerate(sources):
        if not _CONTRAST_MARKER.search(source['quote']) or not source.get('source_id'):
            continue
        origin = tuple(source.get(key) for key in ('kind', 'source_id', 'narrator_id'))
        nearby = sources[max(0, index-1):index+2]
        yield source, [item for item in nearby
                       if tuple(item.get(key) for key in ('kind', 'source_id', 'narrator_id')) == origin]


def missing_contrast_bridge(marked, nearby, cited):
    """Reject a skipped clause inside a tightly connected recording span."""
    if len(nearby)!=3 or nearby[1]!=marked or not _TRAILING_CONTRAST.search(marked['quote']):
        return False
    left,_,right=nearby
    starts=[recording_start_seconds(source) for source in nearby]
    return (None not in starts and 0<starts[2]-starts[0]<=12 and
            left in cited and right in cited and marked not in cited)


_DOCUMENT = r'(?:책|자서전|소책자|문헌|자료|기록|원문|인터뷰|녹음|영상|전사|문서|본문|글)'
_DOCUMENT_FRAME = re.compile(
    rf'(?<![가-힣])(?:(?:이|그|해당|원본)\s+)?{_DOCUMENT}'
    r'\s*(?:전체(?:에는|에서는|에|에서|엔|는)?|어디에도|(?:에는|에서는|에서|에|엔|에선))'
)
_ABSENCE = re.compile(
    r'(?:나오|나와\s*있|적혀\s*있|쓰여\s*있|기록돼\s*있|기록되어\s*있|적|쓰|기록하|언급하|싣|담)'
    r'\s*(?:지|진)\s*않|(?:언급|기록|표기|기재|수록|포함)\s*(?:되|돼)\s*(?:지|진)\s*않|'
    r'(?:언급|기록|대목|내용|표기|기재)(?:이|가|은|는|도)?\s*없|'
    r'(?<![가-힣])(?<!수\s)(?:없어요|없습니다|없네요|없다고|없다는)(?=$|[\s.!?。！？])'
)
_ABSENCE_CAUSE = re.compile(
    r'(?:구체적으로\s+|별도로\s+|정확히\s+|따로\s+)?'
    r'(?:적(?:혀\s*있)?|쓰(?:여\s*있)?|기록(?:하|되어\s*있|돼\s*있)|언급하|나오|나와\s*있)'
    r'\s*(?:지|진)\s*않(?:아(?:서)?|기\s*때문에)\s*'
    r'(?:확인하기\s*(?:어려워요|어렵습니다)|알\s*수\s*없(?:어요|습니다))[.!。]?\s*$'
)
_WHOLE_REVIEW = re.compile(
    rf'(?:{_DOCUMENT}\s*(?:전체|전부|모두)|(?:전체|전부)\s*{_DOCUMENT})'
    r'(?:를|을|은|는|도)?\s*(?:다\s*)?'
    r'(?:(?:확인|검토|검증|조사|살펴)(?:해\s*(?:봤|보았)|했|하였|보니|봤|보았|본\s*결과)|'
    r'(?:읽어|찾아|들어)\s*(?:봤|보았|보니|본\s*결과)|읽었|들었)'
)
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?。！？])(\s+)')
_ATTRIBUTED_REPORT = re.compile(
    r'(?<![가-힣])(?:저자|글쓴이|화자|주민)(?:는|은|이|가)(?=\s)|'
    r'(?:다고|라고)\s*(?:회고|밝혔|말했|썼|적었|설명했)'
)


def _absence_frame(sentence):
    for frame in _DOCUMENT_FRAME.finditer(sentence):
        remainder=sentence[frame.end():]
        if re.search(r'(?:발췌|이\s*구절|이\s*대목)(?:로는|에서는|에선|에서|에는)',remainder):
            continue
        if _ABSENCE.search(remainder) and not _ATTRIBUTED_REPORT.search(sentence):
            return frame
    return None


def bound_excerpt_absence(text):
    """Narrow stock absence language before semantic verification."""
    parts=_SENTENCE_BOUNDARY.split(text)
    for i in range(0,len(parts),2):
        sentence=parts[i]
        frame=_absence_frame(sentence)
        if frame is None or _WHOLE_REVIEW.search(sentence):
            continue
        tail=sentence[frame.end():].lstrip()
        if _ABSENCE_CAUSE.fullmatch(tail):
            parts[i]=sentence[:frame.start()]+'지금 확인한 발췌로는 알 수 없어요.'
        else:
            parts[i]=sentence[:frame.start()]+'지금 확인한 발췌에서는 '+tail
    return ''.join(parts)


def has_unverified_document_scope(text):
    """Detect unsupported document-wide absence and claims of full inspection."""
    return any(_WHOLE_REVIEW.search(sentence) or _absence_frame(sentence)
               for sentence in _SENTENCE_BOUNDARY.split(text)[::2])


_ERA_BOUNDARY=re.compile(
    r'(?P<era>일제\s*강점기|해방|광복|한국\s*전쟁|6[·.]\s*25(?:\s*전쟁)?|조선\s*시대|대한\s*제국)'
    r'\s*(?P<direction>이전|이후|전|후)(?P<particle>에는|에|엔|는)?(?=\s|[,.!?]|$)'
)
_TIME_REQUEST=re.compile(r'언제|시기|시점|년도|연도|몇\s*년|어느\s*때|어느\s*시대|어느\s*해|전후|전과\s*후')


def bound_inferred_era(text, question, sources):
    """Avoid turning relative speech into an unsolicited named-era boundary."""
    if _TIME_REQUEST.search(question) or _ERA_BOUNDARY.search(question):
        return text
    explicit=set()
    for source in sources:
        for match in _ERA_BOUNDARY.finditer(source['quote']):
            explicit.add((re.sub(r'\s+','',match['era']),match['direction'][-1]))

    def replace(match):
        key=(re.sub(r'\s+','',match['era']),match['direction'][-1])
        if key in explicit:
            return match[0]
        if key[1]=='전':
            return '예전에는' if match['particle'] in ('에는','엔','는') else '예전에'
        return '그 뒤에는' if match['particle'] in ('에는','엔','는') else '그 뒤에'

    return _ERA_BOUNDARY.sub(replace,text)


def recording_start_seconds(source):
    locator=source.get('locator')
    if source.get('kind')!='audio' or not source.get('source_id') or not isinstance(locator,dict):
        return None
    start,end,rate=(locator.get(key) for key in ('start_sample','end_sample','sample_rate'))
    if any(type(value) is not int for value in (start,end,rate)) or not (0<=start<end and rate>0):
        return None
    return start/rate


def in_recording_order(items, source_of):
    """Reorder only the slots occupied by excerpts from the same recording."""
    ordered=list(items)
    groups=defaultdict(list)
    for index,item in enumerate(ordered):
        source=source_of(item)
        start=recording_start_seconds(source)
        if start is not None:groups[source['source_id']].append((start,index))
    for positions in groups.values():
        for (_,target),(_,original) in zip(positions,sorted(positions)):
            ordered[target]=items[original]
    return ordered


def _text(value):
    return re.sub(r'(?<=\d),(?=\d)','',unicodedata.normalize('NFKC',str(value)))


def unsupported_years(text, sources):
    text=_text(text)
    allowed=set()
    publication={'published_at':set(),'modified_at':set()}
    for source in sources:
        allowed.update(str(int(v)) for v in re.findall(r'(?<!\d)(\d{3,4})(?!\d)',_text(source.get('quote',''))))
        # Never scan IDs, URLs or review notes for supporting years.
        locator=source.get('locator',{})
        if isinstance(locator,dict):
            for key in publication:
                match=re.match(r'^(\d{4})-',_text(locator.get(key,'')))
                if match:publication[key].add(str(int(match[1])))
    missing=set()
    matches=list(re.finditer(r'(?<!\d)(\d{3,4})\s*년',text))
    role=r'(게시|발행|등록|수정|출판)'
    for i,match in enumerate(matches):
        year=str(int(match[1]))
        if year in allowed:continue
        # Check occurrences, not just distinct numbers: a later publication
        # phrase must not license an earlier event using the same year.
        head=text[:match.start()]
        tail=text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)]
        clause=re.split(r'[.!?。;；\n]',tail,maxsplit=1)[0]
        before=re.split(r'[.!?。;；\n]',head)[-1]
        bounded=bool(re.search(r'발췌|(?:이|해당|제공된|지금\s*찾은|현재\s*찾은|검색된)\s*(?:인용|자료|기록|원문)',before+clause))
        unknown=bool(re.search(r'(?:는지|인지|여부|설[은을]|대목[은을]|기록[은을]).*?(?:확인하기\s*(?:어려|어렵)|확인할\s*수\s*없|확인되지|확실하지|확실치|알\s*수\s*없)',clause))
        asserted=bool(re.search(r'(?:었다|았다|했다|였다)고\s*(?:해요|전해|알려)|(?:었|았|했|였)(?:고|으며)',clause))
        if bounded and unknown and not asserted:continue
        # Only an immediate date-role predicate/noun can use its own metadata.
        # The other text still goes through the independent semantic checker.
        after=re.match(r'^\s*(?:\d{1,2}\s*월\s*)?(?:\d{1,2}\s*일\s*)?(?:에\s*)?'+role,clause)
        prior=re.search(role+r'(?:일|연도|시점)(?:은|는|이|가|:)?\s*$',before)
        label=(prior[1] if prior else after[1] if after else None)
        key='modified_at' if label=='수정' else 'published_at'
        if label and year in publication[key]:continue
        missing.add(year)
    return sorted(missing)
