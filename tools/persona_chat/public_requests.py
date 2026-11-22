"""Keep independent public requests distinct through retrieval and verification."""

import re
from decimal import Decimal

from .search import terms

from .public_scope import request_parts


_FACETS = {
    'location': re.compile(r'주소|소재지|지번|위치|찾아가|가는\s*길|어디에\s*있|어디로\s*가|어디\s*찍'),
    'count': re.compile(r'몇\s*(?:기|개|채|층|칸)(?=$|[\s.,!?]|예요|에요|인가요|죠|인지|가|를|씩|나)|'
                        r'(?:수량|개수)|(?:유물|비석|건물|기둥|시설|학급|가구|인원)\s*수(?=$|\s|[.,!?]|랑|는|를|가|도)'),
    'designation': re.compile(r'지정|등록일|문화유산\s*번호|(?:기념물|문화재|유산)(?:으?로)\s*정한'),
    'history': re.compile(r'연혁|유래|이전|옮긴|세운|세웠|지은|지었|건축|건립|목적|쓰임|용도|역할|쓰였|드나들|어떤\s*곳|무슨\s*일|하던\s*곳'),
    'plan': re.compile(r'계획|공고|예산|공사|사업비|시설의\s*종류|설치할|설치하려'),
    'population': re.compile(r'인구|몇\s*명|몇\s*세대|세대\s*수|가구\s*수|주민등록'),
    'visit': re.compile(r'입장료|관람료|개방|운영시간|문\s*열|열었|열려|화장실|주차|버스|정류장'),
    'community': re.compile(r'부르는\s*이름|모임|농사|장날|채록|구연|노래'),
    'burial': re.compile(r'무엇을?\s*묻|뭘\s*묻|매장|부장품|묘에.{0,15}(?:무엇|뭐|묻었|묻[은는])'),
}
_SUBJECT = re.compile(r'아산\s*[0-9]*리|영인면|(?:19|20)\d{2}\s*년|조례|시보|공고')
_JOIN = re.compile(
    r'(?P<head>도로명\s*주소|주소|소재지|지번|지정일|등록일|연혁|유래|용도|역할|계획|공고|예산|공사|'
    r'사업비|세대\s*수|인구|정류장\s*번호|노래|구연|채록|곳|는지|인지|'
    r'(?:유물|비석|건물|기둥|시설|학급|가구|인원)\s*수)(?:하고|이랑|랑|와|과|\s+및)\s+'
)
_TOPIC_SHIFT = re.compile(r'(?P<predicate>드나들었|쓰였|지었|세웠)고\s+(?=지금|현재)')
_MEDIA_SHIFT = re.compile(
    r'(?P<media>사진|이미지|지도|약도|안내도)(?P<tail>[^.?!\n]{0,35}?'
    r'(?:보고\s*싶은데|보고\s*싶고|보여\s*주고|띄워\s*주고|붙여\s*주고))\s+'
)
_FACT_MEDIA_SHIFT = re.compile(
    r'“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|'
    r'(?:(?<![가-힣])(?P<fact>설명|소개|정리|요약)하고\s+(?!나서|보니|싶|있)|'
    r'(?P<topic>(?:곳|데|장소|시설|건물)(?:인지|이었는지|였는지)|어디인지)'
    r'(?:이랑|랑|하고|\s+및)\s+(?=사진|이미지|지도|약도|안내도))'
    r'(?=[^,.?!;，。！？\n]{0,30}?(?<![가-힣])(?:사진|이미지|지도|약도|안내도)'
    r'(?:이랑|랑|와|과|을|를|은|는|이|가|도|만|에|로)?(?=$|[\s,.?!;，。！？]))'
)
_COMPARE = re.compile(r'비교|공통점|차이|똑같|어느\s*쪽|더\s*(?:옛|먼|가까)|같은\s*곳')
_SUMMARY = re.compile(r'^(?:이|그|위)\s*(?:두|세|네)\s*(?:가지|개|항목)|^두\s*가지를?\s*(?:구분|각각|함께)')
_SOURCE_MENTION = re.compile(
    r'“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"|'
    r'(?P<official>(?:공식|행정)\s*(?:기록|문서|자료|안내(?:문)?|사료)|'
    r'(?:아산시|국가유산청|시청)\s*(?:기록|자료|안내(?:문)?))|'
    r'(?P<interview>(?:(?:동네|마을)\s*)?(?:(?:주민(?:들)?(?:의)?\s*)?(?:구술|인터뷰|증언)(?:\s*기록)?|'
    r'주민(?:들)?(?:의)?\s*(?:회상|기억|이야기)|주민(?:들)?(?:은|는|이|이랑|과|와)(?![가-힣])))'
)
_SOURCE_EXCLUDED = re.compile(
    r'^\s*(?:은|는|을|를|이|가)?\s*(?:말고|빼고|제외|대신|필요\s*없|만(?=\s|[.,?!]|$))'
)
_SOURCE_LINK = re.compile(r'\s*(?:이랑|랑|하고|와|과|및|대비|대)\s*')
_SOURCE_CASE = re.compile(r'^\s*(?:에서는|에선|에서|에는|에|으로는|으론|으로|을|를|은|는)\s*')
_SOURCE_EXISTS = re.compile(r'^\s*(?:도|이|가)?\s*있(?:어|나요|는지|는가)')
_SOURCE_CONDITIONAL = re.compile(r'^\s*(?:에서|에|으로)?만\s*있(?:으면|다면|을 때)')
_SOURCE_FOOTER = re.compile(
    r'(?:[.?!]\s*|[,，]\s*)(?:두\s*(?:자료|기록|출처|가지를?)|둘\s*다|양쪽(?:을|의)?).*$'
)
_SOURCE_DIVISION = re.compile(r'따로|구분해|나눠서|각각')
_FACT_REQUEST = re.compile(r'무슨|어떤|어떻|어디|언제|몇|얼마|인지|였는지|되는지')
_SOURCE_QUALIFIER = re.compile(r'(?:[,.，]\s*)(?P<qualifier>[^,.，]{2,75}(?:떠올린|기억한|회상한|설명한|이야기한|말한))\s*$')
_CITATION_COUNT = re.compile(
    r'(?:출처|근거(?:\s*링크)?|인용(?:\s*자료|\s*링크)?)(?:는|은|을|를|도)?\s*'
    r'(?:최대\s*)?(?P<count>하나|한|두|둘|세|셋|네|넷|[1-9]\d?)\s*(?:개|건|곳|편|가지)?'
    r'\s*(?:까지만|만|(?:으로|로)(?:만)?(?=\s|$|[.,!?]))'
)
_NUMERIC_COUNTS = dict(zip(('하나', '한', '두', '둘', '세', '셋', '네', '넷'), (1, 1, 2, 2, 3, 3, 4, 4), strict=True))
_PARALLEL = re.compile(r'각각|서로\s*(?:다른|같은)|두\s*(?:곳|탑|건물|불상)|둘\s*다')
_PARALLEL_DETAIL = re.compile(r'위치|어디|층수|몇\s*층|높이|모습|용도|역할|재료|언제|연도|이름|지정')
_ARTIFACT_TYPES = {
    '불상': r'돌\s*부처|석불|불상|입상|좌상',
    '탑': r'돌\s*탑|석탑|탑',
    '비석': r'비석',
    '문루': r'문루|누각',
}
_ARTIFACT = '(?:' + '|'.join(_ARTIFACT_TYPES.values()) + ')'
_ARTIFACT_TYPE = re.compile(rf'(?<![가-힣]){_ARTIFACT}(?![가-힣])')
_NAME_REQUEST = (
    r'(?:(?:뭐|무엇)(?:라고)?\s*(?:불러요|부르나요|부르면\s*돼요|적어요|인지|예요|이에요|인가요)|'
    r'뭔가요|뭐고|무엇이고|(?:알려|말해|써|적어|기록해)\s*(?:줘요?|주(?:세요|실래요|시겠어요|실\s*수\s*있나요))|'
    r'궁금(?:해요|합니다)|알고\s*싶어요|요)\s*[.?!。？]*$'
)
_NAME_FIELD = r'(?:이름|명칭)(?:이|가|은|는|을|도)?'
_IDENTIFY_ONE = re.compile(
    rf'(?P<subject>{_ARTIFACT})(?:에\s*붙은|의|은|는|이|가|을|를)?\s*'
    rf'(?:(?:공개\s*)?(?:기록|자료|문서)(?:에서는|에선|에는|에서|에)\s*)?'
    rf'(?:(?:(?:정확한|공식|정식|등록된)\s*)?{_NAME_FIELD}\s*(?:(?:각각|따로)\s*)?{_NAME_REQUEST}|'
    rf'(?=(?:뭐|무엇)\s*라고){_NAME_REQUEST}|'
    r'(?:무슨|어떤)\s*(?:이름|명칭)(?:으로|로)\s*(?:부르나요|불러요|적혀\s*있나요)\s*[.?!。？]*$)'
)
_IDENTIFY_EACH = re.compile(
    rf'(?:{_NAME_FIELD}\s*각각|각각(?:의)?\s*{_NAME_FIELD}|'
    rf'(?:두|둘(?:의)?|두\s*(?:유물|불상|탑)의)\s*{_NAME_FIELD})\s*(?:따로\s*)?{_NAME_REQUEST}'
)
_NAME_CONTINUATION = re.compile(rf'(?P<ask>{_NAME_FIELD}\s*(?:뭐고|무엇이고))\s+(?=[^\s,，])')
_NAME_SUMMARY = re.compile(rf'^(?:둘\s*다|두\s*(?:개|가지|유물)(?:의)?)\s*{_NAME_FIELD}\s*{_NAME_REQUEST}')
_ARTIFACT_COORDINATION = re.compile(
    rf'(?P<subject>{_ARTIFACT})(?:하고|이랑|랑|과|와|\s+및)\s*(?=\S)'
)
_LENGTH = re.compile(
    r'(?<![\d.])(?P<amount>\d+(?:\.\d+)?)\s*(?:(?P<cm>cm|센티미터|센티)|(?:m|미터)(?![a-z])'
    r'(?:\s*(?P<remainder>\d{1,2})(?:\s*(?:cm|센티미터|센티))?(?!\d))?)(?![a-z\d])',
    re.IGNORECASE,
)
_NEGATED_CLUE = re.compile(r'말고|제외|빼고|아닌|아니라|없(?:는|이)|안\s*(?:새긴|만든|깎은)')
_GENERIC_MAKING = re.compile(r'(?:만들|만든|새기|새긴|새겼|깎|조각(?:하|한|했))')
_STONE_COUNT = re.compile(r'(?<![가-힣\d])(?P<count>한|두|세|네|\d+)\s*(?:개의?\s*)?(?:돌|덩어리)(?![가-힣]*부처)')
_KOREAN_DIGITS = {'한': '1', '두': '2', '세': '3', '네': '4'}
_ARTIFACT_TERM_EQUIVALENTS = {'대좌': '받침'}
_PER_PLACE_SUMMARY = re.compile(
    r'^(?:(?:출처|근거)(?:는|은|를|도)?\s*)?'
    r'(?:각\s*(?:장소|시설|곳)|(?:장소|시설|곳)마다|두\s*(?:장소|시설|곳))\s*(?:별로|따로|각각|나눠서)?\s*'
    r'(?:(?:출처|근거)(?:를|도)?\s*)?(?:알려|정리|적어|답해|설명해|보여|구분해|달아|붙여)'
)
_DIRECT_ASK = re.compile(
    r'\?|(?:알려|설명해|말해|정리해|적어|답해|보여)\s*(?:줘|주세요|주실|주시)|'
    r'(?:무슨|어떤|어떻|어디|언제|몇|얼마|뭐|무엇|있는지|인지)'
)
_VISIT_PREFACE = re.compile(r'보고\s*있어요|갈(?:게요|래요)|가(?:보)?려고(?:요|\s*해요)|가\s*볼까\s*해요|가\s*볼\s*생각이에요')
_TRANSIT_JOIN = re.compile(
    r'(?P<field>번호|코드|이름)(?:랑|이랑|하고|와|과|(?:\s+및))\s*'
    r'(?=(?:지금|방금|오늘|내일|현재|실시간)\s*(?:버스|정류장|도착|운행|첫차|막차)|'
    r'(?:버스(?:가|는)?\s*)?(?:몇\s*분|언제\s*도착))'
)


def public_request_parts(question, *, limit=None):
    """Scope each requested name and separate reference fields from live bus timing."""
    if (limit is None or limit >= 2) and (identity := split_identification_requests(question)):
        return list(identity)
    if re.search(r'정류장|환승센터', question):
        question = _TRANSIT_JOIN.sub(r'\g<field>, ', question)
    return request_parts(question, limit=limit)


def requested_source_limit(question):
    """Read an explicit overall citation limit from the visitor's own request."""
    for part in request_parts(question, limit=8):
        if re.search(r'각각|각\s*(?:항목|장소|질문|자료)마다|항목별|자료별|장소별', part):
            continue
        if match := _CITATION_COUNT.search(part):
            if not re.search(r'라는\s*(?:말|문구|문장)|라고\s*(?:적|써|쓰)', part[match.end():]):
                return _NUMERIC_COUNTS.get(match['count']) or int(match['count'])
    return None


def split_named_place_requests(question, find_places, *, max_parts=4):
    """Bind each independently requested fact to its one named subject."""
    parts = public_request_parts(question, limit=max_parts + 1)
    if len(parts) > 2 and (_SUMMARY.search(parts[-1]) or _PER_PLACE_SUMMARY.search(parts[-1])):
        parts.pop()
    if not 2 <= len(parts) <= max_parts:
        return ()
    result = []
    for part in parts:
        places = find_places(part)
        if len(places) != 1 or not _DIRECT_ASK.search(part):
            return ()
        result.append((places[0], part))
    if len({place for place, _ in result}) != len(result):
        return ()
    return tuple(result)


def split_evidence_requests(question):
    """Recover a distinct query for each explicitly requested provenance."""
    mentions = [match for match in _SOURCE_MENTION.finditer(question) if match.lastgroup]
    if not mentions or any(_SOURCE_EXCLUDED.match(question[match.end():]) for match in mentions):
        return ()
    if len(mentions) == 1 and mentions[0].lastgroup == 'interview':
        marker = mentions[0]
        official = question[:marker.start()].rstrip(' ,，.')
        oral = _SOURCE_CASE.sub('', question[marker.end():]).strip()
        if _SOURCE_DIVISION.search(oral) and (_FACT_REQUEST.search(official) or _DIRECT_ASK.search(official)):
            return (('official', official), ('interview', oral))
        return ()
    if len(mentions) != 2 or {match.lastgroup for match in mentions} != {'official', 'interview'}:
        return ()
    first, second = mentions
    prefix = question[:first.start()].strip()
    between, ending = question[first.end():second.start()], question[second.end():]
    if prefix and _SOURCE_EXISTS.match(between) and _SOURCE_CONDITIONAL.match(ending):
        topic = f'{prefix} 내용이 있는지 알려주세요.'
        topics = (topic, topic)
    elif _SOURCE_LINK.fullmatch(between):
        shared = f'{prefix} {_SOURCE_CASE.sub("", ending)}'.strip(' ,，.')
        if not shared:
            return ()
        topics = (shared, shared)
    else:
        qualifier = ''
        if second.lastgroup == 'interview' and (modifier := _SOURCE_QUALIFIER.search(between)):
            qualifier = modifier['qualifier'] + ' 구술에서는 '
            between = between[:modifier.start()]
        first_topic = _SOURCE_CASE.sub('', between).strip(' ,，.')
        last_topic = _SOURCE_FOOTER.sub('', _SOURCE_CASE.sub('', ending)).strip()
        if not first_topic or not last_topic:
            return ()
        topics = (f'{prefix} {first_topic}'.strip(), f'{prefix} {qualifier}{last_topic}'.strip())
    return tuple((match.lastgroup, topic) for match, topic in zip(mentions, topics, strict=True))


def requests_parallel_details(question):
    return bool(_PARALLEL.search(question) and _PARALLEL_DETAIL.search(question))


def split_identification_requests(question):
    """Keep independent name asks intact and distribute a shared name ask to each clue."""
    punctuated = _NAME_CONTINUATION.sub(r'\g<ask>, ', question)
    independent = request_parts(punctuated, limit=4)
    if len(independent) == 3 and _NAME_SUMMARY.fullmatch(independent[-1]):
        independent.pop()
    if len(independent) == 2 and all(_IDENTIFY_ONE.search(part) for part in independent):
        return tuple(independent)
    ask = _IDENTIFY_EACH.search(question)
    if not ask:
        return ()
    clues = question[:ask.start()].strip(' ,，')
    parts = request_parts(clues, limit=3)
    if len(parts) == 1:
        parts = request_parts(_ARTIFACT_COORDINATION.sub(r'\g<subject>, ', clues, count=1), limit=3)
    if len(parts) != 2:
        return ()
    parts = tuple(re.sub(r'(?:하고|이랑|랑|및|과|와|의)\s*$', '', part).strip() for part in parts)
    if not all(_ARTIFACT_TYPE.search(part) for part in parts):
        return ()
    return tuple(f'{part} 이름은 무엇인가요?' for part in parts)


def _lengths(text):
    """Represent a complete measurement in centimeters, including colloquial 2미터 65."""
    return {Decimal(match['amount']) if match['cm'] else
            Decimal(match['amount']) * 100 + int(match['remainder'] or 0)
            for match in _LENGTH.finditer(text)}


def _stone_counts(text):
    return {_KOREAN_DIGITS.get(count, count) for count in _STONE_COUNT.findall(text)}


def artifact_identification(question, records):
    """Find a unique catalog subject whose own text supports the identifying clues."""
    ask = _IDENTIFY_ONE.search(question)
    if not ask:
        return None
    kind = next(pattern for pattern in _ARTIFACT_TYPES.values() if re.fullmatch(pattern, ask['subject']))
    candidates = [row for row in records if row.get('place') and
                  re.search(kind, ' '.join([row['place'], *row['topics']]))]
    if not candidates:
        return None
    clue = question[:ask.start('subject')].strip()
    if _NEGATED_CLUE.search(clue):
        return []
    subject = re.sub(r'\s+', '', question[:ask.end('subject')])
    named = {row['place'] for row in candidates if re.sub(r'\s+', '', row['place']) in subject}
    lengths = _lengths(clue)
    stone_counts = _stone_counts(clue)
    clue_terms = set(terms(re.sub(r'(?:이랑|랑)(?=\s|$)', ' ', _LENGTH.sub('', clue))))
    vocabulary = {_ARTIFACT_TERM_EQUIVALENTS.get(word, word) for word in clue_terms
                  if len(word) >= 2 and re.search(r'[가-힣]', word)
                  and not _GENERIC_MAKING.match(word)}
    evidence = [(row, vocabulary.intersection(_ARTIFACT_TERM_EQUIVALENTS.get(word, word)
                                               for word in terms(row['text']))) for row in candidates]
    attested_terms = set().union(*(words for _, words in evidence))
    eligible = {row['place']: row for row, words in evidence if
                (not named or row['place'] in named) and lengths <= _lengths(row['text']) and
                stone_counts <= _stone_counts(row['text']) and
                words == attested_terms and (named or lengths or len(words) >= 2 or (stone_counts and words))}
    return list(eligible.values()) if len(eligible) == 1 else []


def split_public_requests(question, mentioned_places):
    """Split requests with their own anchors, keeping comparisons together."""
    if _COMPARE.search(question):
        return ()
    punctuated = _TOPIC_SHIFT.sub(r'\g<predicate>는지, ', _JOIN.sub(r'\g<head>, ', question))
    parts = request_parts(punctuated, limit=5)
    if parts and _SUMMARY.search(parts[-1]):
        parts.pop()
    places = mentioned_places(question)
    if (len(parts) >= 3 and len(places) == 1 and mentioned_places(parts[0]) == places
            and not _DIRECT_ASK.search(parts[0]) and _VISIT_PREFACE.search(parts[0])):
        parts.pop(0)
    if not 2 <= len(parts) <= 4:
        return ()
    facets = [{name for name, pattern in _FACETS.items() if pattern.search(part)} for part in parts]
    if not all(facets) or not any(fields != facets[0] for fields in facets[1:]):
        return ()
    missing = [index for index, part in enumerate(parts) if not (_SUBJECT.search(part) or mentioned_places(part))]
    if missing and len(places) != 1:
        return ()
    for index in missing:
        parts[index] = f'{next(iter(places))} {parts[index]}'
    return tuple(parts)


def media_request_parts(question):
    """Split coordinated media and text, including conversational wish forms."""
    question = _FACT_MEDIA_SHIFT.sub(
        lambda match: (f"{match['fact']}해 주세요. " if match['fact'] else
                       f"{match['topic']} 알려 주세요. " if match['topic'] else match[0]),
        question,
    )
    return request_parts(_MEDIA_SHIFT.sub(r'\g<media>\g<tail>. ', question), limit=6)
