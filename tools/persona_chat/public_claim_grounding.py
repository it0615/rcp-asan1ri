"""Check relations whose direction, scope or modality must match cited text."""

import re
import unicodedata


_NAME = r'[가-힣]{2,10}?'
_QUOTE = r"""['"‘’“”「」]?"""
_BYNAME_KIND = r'필명|예명|가명|별명|아호|호'
_NAME_USED = re.compile(
    rf'(?<![가-힣]){_QUOTE}(?P<person>{_NAME}){_QUOTE}(?:은|는|이|가)\s+'
    rf'{_QUOTE}(?P<alias>{_NAME}){_QUOTE}(?:이?라는)\s*'
    rf'(?:다른\s*)?(?P<kind>이름|{_BYNAME_KIND})(?:으?로(?:도)?|[을를])\s*'
    r'(?P<action>활동|사용|썼|쓰|불렸|불리)'
)
_REAL_NAME = re.compile(
    rf'(?<![가-힣]){_QUOTE}(?P<alias>{_NAME}){_QUOTE}(?:의|은|는)?\s+'
    rf'본명(?:은|이|으로)\s*{_QUOTE}(?P<person>{_NAME}){_QUOTE}'
    r'(?=이에요|예요|이었|였다|이다|이라고|이래|라고|[ .!?]|$)'
)
_NAME_REQUEST = re.compile(
    r'본명|필명|예명|가명|별명|아호|같은\s*(?:사람|인물)|동일\s*인물|다른\s*이름|'
    r'어떤\s*이름으로|무슨\s*이름으로'
)
_OTHER_NAME_FACET = re.compile(r'어디|언제|몇\s*(?:살|년)|전공|학업|학교|작품|노랫말|어떤\s*일')
_PARTS = {
    '몸': re.compile(r'(?<![가-힣])(?:몸(?:체|통|돌)?|불신)(?=[ ,·과와을이랑랑은는]|$)'),
    '광배': re.compile(r'광\s*배'),
    '받침': re.compile(r'받침(?:대|돌)?|대좌'),
}
_MONOLITH = re.compile(r'한\s*(?:돌|바위|덩어리)|하나의\s*(?:돌|바위)|단일\s*(?:석재|돌)')
_SEPARATE = re.compile(r'별개|별도로|따로|각각')
_FABRICATED = re.compile(r'새[기긴겼겨]|조각|만들|만든|제작')
_NEGATED = re.compile(r'새기지\s*않|조각하지\s*않|만들지\s*않|만든\s*게\s*아니|제작하지\s*않')
_TOWER_BODY = r'(?:탑신|몸돌)'
_TOWER_BASE = r'(?:받침(?:대|돌)?|기단)'
_TOWER_NUMBER = r'(?:[1-9]\d?|다섯|여섯|일곱|여덟|아홉|열|한|두|세|네|일|이|삼|사|오|육|칠|팔|구|십)'
_ORIGINAL_STRUCTURE = r'(?:본래|원래|당초|처음에(?:는)?)'
_TOWER_AFTER = re.compile(
    rf'{_TOWER_BODY}(?:의?\s*층수)?(?:은|는|이|가|으로)?\s*'
    rf'(?:(?:현재|지금|현존하는)\s*)?(?P<count>{_TOWER_NUMBER})\s*(?:층|단)(?!수|계|층)'
)
_TOWER_BEFORE = re.compile(rf'(?P<count>{_TOWER_NUMBER})\s*(?:층|단)(?:의)?\s*{_TOWER_BODY}')
_TOWER_ORIGINAL = re.compile(
    rf'{_ORIGINAL_STRUCTURE}\s*(?:{_TOWER_BODY}(?:은|는|이|가)?\s*)?'
    rf'(?P<count>{_TOWER_NUMBER})\s*(?:층|단)'
    rf'(?!\s*(?:으로\s*쌓은|짜리|의)?\s*{_TOWER_BASE})'
)
_TOWER_WORDS = dict(zip(
    ('한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉', '열',
     '일', '이', '삼', '사', '오', '육', '칠', '팔', '구', '십'),
    (*range(1, 11), *range(1, 11)), strict=True,
))
_TOWER_UNKNOWN = re.compile(r'(?:탑신|몸돌)[^.!?]{0,28}층수|층수\s*(?:가진|있는|이다)')
_UNCERTAIN = re.compile(r'추정|가능성|가능했|것으로\s*(?:봤|보았|본다)|였을\s*수')
_REMAINING = re.compile(r'남(?:아|은|았)|현존|유존')
_TOWER_BASE_ASK = re.compile(rf'{_TOWER_BASE}|(?:아래에서|밑에서)\s*받치|받쳐\s*주는\s*부분')
_TOWER_BODY_ASK = re.compile(_TOWER_BODY)
_TOWER_COUNT_ASK = re.compile(rf'층(?:수)?|단수|(?:몇|{_TOWER_NUMBER})\s*(?:단|겹)(?!계)|남아')
_BASE_STRUCTURE_ASK = re.compile(r'어떻게\s*(?:쌓|만들|구성)|형태|모양|구조')
_OTHER_STRUCTURE_FACET = re.compile(r'재료|석재|무게|높이|넓이|너비|주소|위치|연도|건립|제작\s*시기|'
                                   r'지정|장식|문양|조각|용도|역할|사진|지도|어디|언제')
_OTHER_COMPONENT = re.compile(r'^\s*(?:은|는|이|가|을|를|도)?\s*(?:말고|빼고|제외)|^\s*위(?:에|의)')
_BASE_NEGATED = re.compile(r'^\s*(?:이|은|는)?\s*아니')
_BASE_PATTERNS = (
    re.compile(rf'(?P<original>{_ORIGINAL_STRUCTURE}\s*)?{_TOWER_BASE}(?:은|는|이|가|의\s*층수는)?\s*'
               rf'(?:현재\s*|지금\s*)?(?P<count>{_TOWER_NUMBER})\s*(?:층|단)(?!수|계|층)'),
    re.compile(rf'(?P<original>{_ORIGINAL_STRUCTURE}\s*)?(?P<count>{_TOWER_NUMBER})\s*(?:층|단)'
               rf'(?:으로\s*쌓은|짜리|의)?\s*{_TOWER_BASE}'),
)
_RECORDING_REQUEST = re.compile(
    r'(?:조사자|조사원|연구자)(?:가|이|의)?\s*(?:요청|부탁|권유)'
)
_PERFORMANCE = re.compile(r'불렀|부르|불러|가창|부른|구연|노래를?\s*했')
_MISASSIGNED_RECORDING = re.compile(
    r'(?:요청|부탁|권유)(?:을|를)?\s*(?:받[아은았]|에\s*따라|에\s*응해)'
    r'[^.!?]{0,44}(?:채록|기록|녹음|수집)'
)
_CLAUSES = re.compile(r'[.!?。！？]+\s*|[\n]+')
_RECORDING = r'채록|녹음|구연을?\s*기록'
_RECORDING_DATE_ASK = re.compile(
    rf'(?:{_RECORDING})[^.!?]{{0,24}}(?:날짜|일자|언제|며칠|몇\s*(?:년|월|일))|'
    rf'(?:날짜|일자|언제|며칠|몇\s*(?:년|월|일))[^.!?]{{0,24}}(?:{_RECORDING})'
)
_DATED_RECORDING = re.compile(rf'(?P<date>[12]\d{{3}}\s*년\s*\d{{1,2}}\s*월\s*\d{{1,2}}\s*일)'
                              rf'[^.!?]{{0,48}}(?:{_RECORDING})')
_RECORDING_ROLE_ASK = re.compile(
    r'(?:누구(?:의)?|누가|어느\s*(?:사람|쪽))(?:[^.!?]{0,10})(?:요청|부탁|권유)'
)
_RECORDED_PERFORMANCE = re.compile(
    r'(?P<statement>(?:조사자|조사원|연구자)(?:가|이)\s*(?:요청|부탁|권유)하자'
    r'[^.!?]{1,95}?(?:불렀|구연했|노래했))다'
)
_NARRATOR_HANDOFF_ASK = re.compile(
    r'(?:한|같은)\s*사람(?:이|만|이\s*계속)?[^.!?]{0,25}(?:들려|이야기|구연|말했)|'
    r'누가[^.!?]{0,20}(?:이어\s*말|이어\s*들려|마무리)|(?:구연자|화자)가\s*바뀌')
_NARRATOR_HANDOFF = re.compile(
    r'(?:한|먼저\s*말한)\s*사람이\s*시작한\s*이야기를\s*(?:다른|또\s*한)\s*사람이\s*이어(?:서|받아)\s*마무리')
_REAL_PERFORMANCE_ASK = re.compile(r'(?:실제|진짜)[^.!?]{0,45}(?:공연|불렀|부른|부르|노래|구연|녹음|기록)')
_REAL_PERFORMANCE_LIMIT = re.compile(
    r'(?P<content>실제[^.!?]{1,55}?(?:공연|가창|구연|녹음))\s*여부(?:는|가)?\s*확인되지\s*않는다'
)


def _key(text):
    return re.sub(r'[^\w]', '', unicodedata.normalize('NFKC', text.lower()))


def _alias_relations(text):
    return {(match['person'], match['alias'])
            for pattern in (_NAME_USED, _REAL_NAME) for match in pattern.finditer(text)}


def catalog_name_lead(question, record):
    """Give the proven name direction without discarding other requested facets."""
    if not _NAME_REQUEST.search(question):
        return None
    relations = _alias_relations(record['text'])
    if len(relations) != 1:
        return None
    (name, alias), = relations
    if not any(_key(label) in _key(question) for label in (name, alias)):
        return None
    byname = re.search(rf'{re.escape(name)}(?:의)?\s+(?P<kind>{_BYNAME_KIND})\s+{re.escape(alias)}',
                       record.get('title', ''))
    usage = next((match for match in _NAME_USED.finditer(record['text'])
                  if (match['person'], match['alias']) == (name, alias)), None)
    if usage:
        kind = byname['kind'] if byname else usage['kind']
        ending = ' 불렸어요.' if usage['action'].startswith('불') else '도 활동했어요.'
    else:
        kind, ending = byname['kind'] if byname else '이름', '도 알려져 있어요.'
    quote = '이라는' if (ord(alias[-1]) - ord('가')) % 28 else '라는'
    particle = '으로' if (ord(kind[-1]) - ord('가')) % 28 else '로'
    topic = '은' if (ord(name[-1]) - ord('가')) % 28 else '는'
    return f'{name}{topic} ‘{alias}’{quote} {kind}{particle}{ending}'


def catalog_recording_details(question, record):
    """Return a date or participant action only when that relation is explicit in the source."""
    text = record['text']
    details = []
    if _NARRATOR_HANDOFF_ASK.search(question) and _NARRATOR_HANDOFF.search(text):
        details.append('채록 기록에는 한 사람이 이야기를 시작하고 다른 사람이 이어서 마무리했다고 나와요.')
    if _RECORDING_DATE_ASK.search(question):
        dates = {match['date'] for match in _DATED_RECORDING.finditer(text)}
        if len(dates) == 1:
            date, = dates
            details.append(f'채록 날짜는 {date}이에요.')
    if _RECORDING_ROLE_ASK.search(question) and (role := _RECORDED_PERFORMANCE.search(text)):
        details.append(f'{role["statement"]}어요.')
    if _REAL_PERFORMANCE_ASK.search(question) and (limit := _REAL_PERFORMANCE_LIMIT.search(text)):
        details.append(f'이 기록만으로는 {limit["content"]} 여부를 확인할 수 없어요.')
    return tuple(details)


def _composition(text):
    parts = {name for name, pattern in _PARTS.items() if pattern.search(text)}
    if len(parts) < 2 or not _FABRICATED.search(text):
        return None
    if _MONOLITH.search(text):
        return parts, 'not_one_stone' if _NEGATED.search(text) else 'one_stone'
    if _SEPARATE.search(text):
        return parts, 'not_one_stone'
    return None


def _tower_facts(text, *, tower_subject=False):
    clauses = _CLAUSES.split(text)
    tower_subject = tower_subject or any(_TOWER_AFTER.search(item) or _TOWER_BEFORE.search(item) for item in clauses)
    result = {}
    for clause in clauses:
        original = _TOWER_ORIGINAL.search(clause) if tower_subject else None
        match = original or _TOWER_AFTER.search(clause) or _TOWER_BEFORE.search(clause)
        if not match:
            continue
        word = match['count']
        count = int(word) if word.isdecimal() else _TOWER_WORDS[word]
        predicate = 'original' if original else 'current'
        result[predicate] = count, bool(_UNCERTAIN.search(clause)), bool(_REMAINING.search(clause))
    return result


def _tower_base_facts(text):
    facts = set()
    for clause in re.split(r'[.!?。！？,，\n]+', text):
        for pattern in _BASE_PATTERNS:
            for match in pattern.finditer(clause):
                if _BASE_NEGATED.match(clause[match.end():]):
                    continue
                word = match['count']
                count = int(word) if word.isdecimal() else _TOWER_WORDS[word]
                facts.add((count, bool(match['original']), bool(_UNCERTAIN.search(clause))))
    return facts


def _relevant_rows(claim, rows, places):
    named = {row['place'] for row in rows if row.get('place') and
             any(_key(label) in _key(claim) for label in (row['place'], *row.get('place_aliases', ())))}
    permitted = named or set(places)
    return [row for row in rows if not permitted or row.get('place') is None or row['place'] in permitted]


def catalog_relation_supported(claim, sources, *, places=()):
    """Reject identifiable unsupported relations before the semantic verifier runs."""
    sources = list(sources)
    names = _alias_relations(claim)
    if names and not names <= {fact for row in sources for fact in _alias_relations(row['text'])}:
        return False
    scoped = _relevant_rows(claim, sources, places)
    composition = _composition(claim)
    if composition:
        parts, predicate = composition
        supported = (_composition(row['text']) for row in scoped)
        if not any(fact and parts.issubset(fact[0]) and predicate == fact[1] for fact in supported):
            return False
    tower_facts = [_tower_facts(row['text']) for row in scoped]
    allegations = _tower_facts(claim, tower_subject=any(tower_facts) or bool(re.search(_TOWER_BODY, claim)))
    if _TOWER_UNKNOWN.search(claim) and not allegations and any(tower_facts):
        return False
    for kind, (count, uncertain, _) in allegations.items():
        if not any(kind in facts and facts[kind][0] == count and (uncertain or not facts[kind][1])
                   for facts in tower_facts):
            return False
    if any(tower_facts) or any('탑' in (row.get('place') or '') for row in scoped):
        if bases := _tower_base_facts(claim):
            observed = set().union(*(_tower_base_facts(row['text']) for row in scoped))
            if not all((count, original, uncertain) in observed or (count, original, False) in observed
                       for count, original, uncertain in bases):
                return False
    if _RECORDING_REQUEST.search(claim) and _MISASSIGNED_RECORDING.search(claim):
        for row in scoped:
            relevant = [part for part in _CLAUSES.split(row['text']) if _RECORDING_REQUEST.search(part)]
            if any(_PERFORMANCE.search(part) for part in relevant) and not any(
                _MISASSIGNED_RECORDING.search(part) for part in relevant
            ):
                return False
    return True


def _requested_component(pattern, question):
    return next((match for match in pattern.finditer(question)
                 if not _OTHER_COMPONENT.match(question[match.end():])), None)


def _tower_details(question, text, place):
    body = _requested_component(_TOWER_BODY_ASK, question) if _TOWER_COUNT_ASK.search(question) else None
    base = (_requested_component(_TOWER_BASE_ASK, question) if '탑' in place
            and (_TOWER_COUNT_ASK.search(question) or _BASE_STRUCTURE_ASK.search(question)) else None)
    if not (base or body):
        return None
    original = re.search(_ORIGINAL_STRUCTURE, question)
    if _OTHER_STRUCTURE_FACET.search(question) or base and original:
        return ()
    details = []
    if base:
        facts = {(count, uncertain) for count, original, uncertain in _tower_base_facts(text) if not original}
        if len(facts) != 1:
            return ()
        (count, uncertain), = facts
        if uncertain:
            return ()
        details.append((base.start(), f'{place}의 아래 받침은 {count}층이에요.'))
    if body:
        facts = _tower_facts(text)
        predicate = 'original' if original else 'current'
        if predicate not in facts:
            return ()
        count, uncertain, remaining = facts[predicate]
        if original:
            ending = '이었을 가능성이 있어요.' if uncertain else '이었어요.'
            line = f'{place}의 탑신은 본래 {count}층{ending}'
        else:
            ending = '이 남아 있어요.' if remaining else '이에요.'
            line = f'{place}의 탑신은 현재 {count}층{ending}'
        details.append((body.start(), line))
    return tuple(line for _, line in sorted(details))


def catalog_fact_details(question, record):
    """Render exact physical structure details when the requested facet is directly stated."""
    text, place = record['text'], record.get('place')
    if not _OTHER_NAME_FACET.search(question) and (name := catalog_name_lead(question, record)):
        return (name,)
    if not place:
        return ()
    if (details := _tower_details(question, text, place)) is not None:
        return details
    if (re.search(r'구성|새기|새겼|조각|각각|따로|한\s*(?:돌|덩어리)', question)
            and any(pattern.search(question) for pattern in _PARTS.values())):
        if composition := _composition(text):
            parts, predicate = composition
            labels = [label for label in _PARTS if label in parts]
            written_parts = '과 '.join(labels[:2])
            if len(labels) > 2:
                written_parts += ', ' + labels[-1]
            ending = '한 돌에 새겼어요.' if predicate == 'one_stone' else '한 돌에 함께 새기지 않았어요.'
            topic = '는' if (ord(labels[-1][-1]) - ord('가')) % 28 == 0 else '은'
            return (f'{place}의 {written_parts}{topic} {ending}',)
    return ()
