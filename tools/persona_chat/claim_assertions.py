"""Check explicit dates, parking charges, and narrowly identifiable superlatives."""
from datetime import date, timedelta
import re
import unicodedata

from .source_metadata import web_source_metadata
from .source_support import unsupported_years


_DATE = re.compile(
    r'(?<![\d./-])(?:'
    r'(?:(?P<year>\d{4})\s*년\s*)?(?P<month>0?[1-9]|1[0-2])\s*월\s*(?P<day>0?[1-9]|[12]\d|3[01])\s*일'
    r'|(?P<sep_year>\d{4})[ \t]*(?P<sep>[./-])[ \t]*(?P<sep_month>0?[1-9]|1[0-2])'
    r'[ \t]*(?P=sep)[ \t]*(?P<sep_day>0?[1-9]|[12]\d|3[01])(?!\d|[./-]\d)'
    r'|(?P<relative>지난|오는|이달)\s*(?P<relative_day>0?[1-9]|[12]\d|3[01])\s*일'
    r')(?![가-힣\d]*(?:째|간))'
)
_BEFORE_ROLE = re.compile(
    r'(?:최초\s*)?(게시|발행|등록|수정|출판)(?:한\s*(?:날짜|날)|\s*(?:일자|일|날짜|시점))'
    r'(?:은|는|이|가|로|[:：])?\s*$'
)
_AFTER_ROLE = re.compile(
    r'^\s*(?:에|로)?\s*(게시|발행|등록|수정|출판)'
    r'(?:되|돼|됐|한|하였|했|된|으로|일로)'
)
_LINE_ROLE = re.compile(r'(?m)^(게시|발행|등록|수정|출판)\s*(?:일자|일|날짜|시점)[ \t]*[:：]?[ \t]*\n[ \t]*$')
_EVENT_PLANNED = re.compile(r'예정(?:이|으|인|됐|되)|계획(?:이|인|했|하|으)|(?:열|개최할|진행할)\s*예정|예정일')
_EVENT_HELD = re.compile(r'(?:열렸|개최됐|개최되었|개최했|진행됐|진행했|개최한|열린)')
_DATE_SUPPORT = '날짜가 적힌 같은 출처의 발췌를 찾아 게시일·예정일·실제 일정을 구분하세요.'
_DEGREE_SUPPORT = '같은 대상에 최상급을 붙인 원문이 없습니다. 해당 대목의 정도를 그대로 옮기세요.'
_PARKING_FEE_SUPPORT = '주차 가능 여부와 주차 요금은 다릅니다. 주차 요금을 직접 밝힌 같은 근거를 확인하세요.'
_PARKING = r'주차(?:장)?(?:[ \t]*이용)?'
_FEE = r'(?:요금|비용|비|료)'
_FEE_WORD = r'(?:무료|무상|공짜|유료)'
_FEE_AMOUNT = r'(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d{1,9})(?:[ \t]*[천만])?[ \t]*원'
_OTHER_FEE_ITEM = r'(?:입장(?:료)?|관람(?:료)?|해설(?:료)?|체험(?:비)?)'
_SHARED_FEE = rf'(?:[ \t]*(?:와|과|랑|이랑|및|[·ㆍ])[ \t]*{_OTHER_FEE_ITEM}){{0,3}}'
_FEE_LINK = r'[ \t]*(?:은|는|이|가|을|를|도|또한|역시|[:：])?[ \t]*'
_FEE_BEFORE_PARKING = re.compile(rf'(?P<fee>{_FEE_WORD})(?:로|인)?[ \t]*주차(?:장)?')
_NEARBY_OTHER_FEE = re.compile(rf'{_OTHER_FEE_ITEM}{_FEE_LINK}$')
_PARKING_FEE = (
    re.compile(rf'{_PARKING}(?:[ \t]*{_FEE})?{_SHARED_FEE}{_FEE_LINK}(?P<fee>{_FEE_WORD}|{_FEE_AMOUNT})'),
    _FEE_BEFORE_PARKING,
    re.compile(rf'{_PARKING}[ \t]*{_FEE}{_FEE_LINK}(?P<fee>없|있|부과|발생|받|내야)'),
)
_FEE_UNSTATED = re.compile(
    r'^\s*(?:인지|일지|여부|인가요|입니까|추정|가능성|'
    r'(?:라고|이라는|라는)\s*(?:'
    r'(?:확인|단정|판단|말)(?:할|하기)\s*(?:수\s*없|어렵)|확인되지\s*않|'
    r'(?:기록|정보|안내)(?:이|가|은|는)?\s*(?:없|확인되지\s*않)))'
)
_FEE_NOT_OFFERED = re.compile(
    r'^\s*(?:은|는|이|가|을|를)?\s*(?:제공|적용|지원|가능)(?:하|되)?지\s*않'
)
_FEE_NEGATED = re.compile(r'^\s*(?:은|는|이|가)?\s*(?:아니|아닙|(?:하|되)지\s*않)')
_END = re.compile(r'[!?。！？;；\n]|(?<!\d)\.(?!\d)|(?<=다)\.')
_SHORT_DAY = re.compile(
    r'(?<![\d./-])(?P<month>0?[1-9]|1[0-2])(?P<sep>[./])(?P<day>0?[1-9]|[12]\d|3[01])'
    r'\.?\s*\([월화수목금토일](?:요일)?\)'
)
_UNCERTAIN = re.compile(
    r'(?:알\s*수\s*없|모르겠|불분명|확실하지|확인(?:할\s*수\s*없|되(?:지|진)\s*않|하기\s*어려|하기\s*어렵))'
)
_REPORTED_AS_FACT = re.compile(r'(?:었|았|했|였)(?:고|다고\s*(?:해|전해|알려)|으며)')
_QUESTIONED = re.compile(r'(?:는지|인지|는지는|인지는|여부|설[은을]|대목[은을])')
_STRONG = r'(?:가장|제일|누구보다|어느\s*때보다)\s+'
_DIMENSIONS = (
    r'아쉽|아쉬[우웠운워]|아쉬움',
    r'기쁘|기뻤|기쁜|기뻐|기쁨',
    r'슬프|슬펐|슬픈|슬퍼|슬픔',
    r'힘들|힘든|힘듦|힘들었',
    r'무섭|무서[웠운워]|두렵|두려[웠운워]|두려움',
    r'놀랍|놀라[운웠]|놀랐|놀라움',
    r'부끄럽|부끄러[운웠워]|부끄러움',
    r'뿌듯|뿌듯함',
)
_DEGREES = tuple(
    (re.compile(r'(?<![가-힣])' + _STRONG + '(?:' + words + ')'),
     re.compile('(?:' + words + ')'),
     re.compile(r'(?<![가-힣])(?:' + words + r')[운은]?(?:\s+마음)?[이가은는]?\s+'
                + _STRONG + r'(?:컸|심했|강했|많았)'))
    for words in _DIMENSIONS
)


def _normalize(text):
    return unicodedata.normalize('NFKC', text)


def _clause(text, start, end):
    """Find the closest sentence boundaries without splitting punctuation in dates."""
    left = _END.split(text[:start])[-1]
    right = _END.split(text[end:], maxsplit=1)[0]
    return left, right


def _is_uncertain(left, right):
    return bool(_QUESTIONED.search(right) and _UNCERTAIN.search(right)
                and not _REPORTED_AS_FACT.search(right)
                and re.search(r'발췌|인용|기록|원문|자료', left + right))


def _role(left, right):
    match = _BEFORE_ROLE.search(left) or _AFTER_ROLE.match(right)
    if match:
        return 'modified_at' if match[1] == '수정' else 'published_at'
    return 'event'


def _quote_role(quote, literal):
    if match := _LINE_ROLE.search(quote[:literal.start()]):
        return 'modified_at' if match[1] == '수정' else 'published_at'
    return _role(*_clause(quote, *literal.span()))


def _iso_date(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:[T ].*)?', value):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _value(match, anchor=None):
    if relative := match['relative']:
        day = int(match['relative_day'])
        if anchor and relative != '오는':
            month = anchor
            if relative == '지난' and day >= anchor.day:
                month = anchor.replace(day=1) - timedelta(days=1)
            try:
                resolved = month.replace(day=day)
                return (resolved.year, resolved.month, resolved.day, relative)
            except ValueError:
                pass
        return (None, None, day, relative)
    year = match['year'] or match['sep_year']
    month, day = int(match['month'] or match['sep_month']), int(match['day'] or match['sep_day'])
    try:
        date(int(year) if year else 2000, month, day)
    except ValueError:
        return None
    return (int(year) if year else None, month, day, None)


def _matches(requested, observed):
    if requested is None or observed is None:
        return False
    year, month, day, relative = requested
    actual_year, actual_month, actual_day, actual_relative = observed
    return (
        day == actual_day and
        (relative == actual_relative if relative else month == actual_month) and
        (year is None or actual_year == year)
    )


def _named_metadata(sources, wording):
    metadata = [web_source_metadata(source) for source in sources]
    compact = lambda value: re.sub(r'\s+', '', _normalize(value)).casefold()
    wording = compact(wording)
    named = [item for item in metadata if any(
        len(label := compact(item.get(key, ''))) >= 3 and label in wording
        for key in ('title', 'publisher', 'url')
    )]
    if named:
        return named
    # An implicit source is unambiguous when the supplied evidence is from a single document.
    origins = {item.get('url') or item.get('title') or item.get('publisher') for item in metadata}
    return metadata if len(origins) == 1 else []


def _date_is_supported(match, left, right, sources):
    requested = _value(match)
    role = _role(left, right)
    occurred = role == 'event' and _EVENT_HELD.search(left + right) and not _EVENT_PLANNED.search(left + right)
    for source in sources:
        quote = _normalize(source['quote'])
        published = _iso_date(web_source_metadata(source).get('published_at'))
        for literal in _DATE.finditer(quote):
            if _quote_role(quote, literal) != role or not _matches(requested, _value(literal, published)):
                continue
            cited_context = ' '.join(_clause(quote, *literal.span()))
            if not occurred or not _EVENT_PLANNED.search(cited_context):
                return True
        if role == 'event' and not occurred and _same_schedule_day(requested, quote):
            return True
    if role == 'event':
        return False
    for item in _named_metadata(sources, left):
        if linked := _iso_date(item.get(role)):
            if _matches(requested, (linked.year, linked.month, linked.day, None)):
                return True
    return False


def expand_web_event_dates(text, sources):
    """Resolve an unambiguous quoted event date without moving date roles."""
    if not sources or any(source['kind'] != 'web' for source in sources):
        return text
    occurrences = list(_DATE.finditer(_normalize(text)))
    if len(occurrences) != 1 or any(mark in text for mark in ('“', '”', '"', '「', '」', "'")):
        return text
    normalized = _normalize(text)
    occurrence, = occurrences
    if occurrence['year'] or occurrence['sep_year']:
        return text
    left, right = _clause(normalized, *occurrence.span())
    if _role(left, right) != 'event' or _is_uncertain(left, right):
        return text
    requested = _value(occurrence)
    dates = set()
    for source in sources:
        quote = _normalize(source['quote'])
        for literal in _DATE.finditer(quote):
            if _role(*_clause(quote, *literal.span())) != 'event':
                continue
            observed = _value(literal, _iso_date(web_source_metadata(source).get('published_at')))
            if _matches(requested, observed):
                dates.add(observed[:3])
    if len(dates) != 1:
        return text
    (year, month, day), = dates
    if year is None or month is None:
        return text
    return normalized[:occurrence.start()] + f'{year}년 {month}월 {day}일' + normalized[occurrence.end():]


def _same_schedule_day(requested, quote):
    """Accept a short month.day(weekday) only in the line with its explicit year."""
    if requested is None or requested[3] is not None:
        return False
    year, month, day, _ = requested
    for line in quote.splitlines():
        anchored = {value[0] for match in _DATE.finditer(line)
                    if _role(*_clause(line, *match.span())) == 'event'
                    and (value := _value(match)) and value[0] is not None}
        if len(anchored) != 1:
            continue
        anchor, = anchored
        if year is not None and anchor != year:
            continue
        if any((int(match['month']), int(match['day'])) == (month, day) for match in _SHORT_DAY.finditer(line)):
            return True
    return False


def _parking_fees(text):
    values = set()
    for pattern in _PARKING_FEE:
        for match in pattern.finditer(text):
            left, right = _clause(text, *match.span())
            if (_FEE_UNSTATED.match(right) or _FEE_NOT_OFFERED.match(right)
                    or (pattern is _FEE_BEFORE_PARKING and _NEARBY_OTHER_FEE.search(left))):
                continue
            fee = match['fee']
            negated = bool(_FEE_NEGATED.match(right))
            if fee.endswith('원'):
                if negated:
                    continue
                amount = re.sub(r'[\s,원]', '', fee)
                unit = {'천': 1_000, '만': 10_000}.get(amount[-1])
                amount = int(amount[:-1]) * unit if unit else int(amount)
                values.add(amount if amount else 'free')
            else:
                free = fee in {'무료', '무상', '공짜', '없'}
                values.add('free' if free != negated else 'paid')
    return values


def has_parking_fee_evidence(text: str) -> bool:
    """Recognize a directly stated parking charge in one public passage."""
    return bool(_parking_fees(_normalize(text)))


def local_assertion_issue(text, sources):
    """Return the first claim-local failure, leaving unparsed semantics to the verifier."""
    text = _normalize(text)
    year_text = list(text)
    for match in _DATE.finditer(text):
        left, right = _clause(text, *match.span())
        if not _is_uncertain(left, right) and not _date_is_supported(match, left, right, sources):
            return 'missing_evidence', _DATE_SUPPORT
        year_text[match.start():match.end()] = ' ' * (match.end() - match.start())
    if unsupported_years(''.join(year_text), sources):
        return 'unsupported', '이 진술의 연도가 이 진술에 연결된 원문에 없습니다.'

    quotes = [_normalize(source['quote']) for source in sources]
    if requested_fees := _parking_fees(text):
        supported_fees = set().union(*(_parking_fees(quote) for quote in quotes))
        if any(isinstance(fee, int) for fee in supported_fees):
            supported_fees.add('paid')
        if not requested_fees <= supported_fees:
            return 'unsupported', _PARKING_FEE_SUPPORT
    for direct, dimension, reversed_order in _DEGREES:
        for match in direct.finditer(text):
            left, right = _clause(text, *match.span())
            if _is_uncertain(left, right):
                continue
            if any(dimension.search(quote) for quote in quotes) and not any(
                direct.search(quote) or reversed_order.search(quote) for quote in quotes
            ):
                return 'unsupported', _DEGREE_SUPPORT
    return None
