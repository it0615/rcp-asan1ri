"""Bounded Korean query expansion over the caller's public evidence records."""

import re
from collections import defaultdict
from dataclasses import dataclass
from urllib.parse import urldefrag

from .search import rank, terms


_HISTORICAL_ACCESS = re.compile(r'(?:예전|옛날|과거|당시|옛|시대).{0,55}(?:드나들|오가던|지나던|들어가던)')
_CURRENT_LOCATION = re.compile(r'현재|지금|도로명|지번|주소|찾아가|가는길')
_GROUPS = (
    (
        _HISTORICAL_ACCESS,
        ('문루', '출입문', '정문', '대문', '출입구'),
    ),
    (
        re.compile(r'무슨(?:일|용도)|(?:어떤|무슨)역할|어디에쓰|어떻게쓰|쓰였|쓰이던|사용되던'),
        ('용도', '역할', '기능', '사용', '쓰였다'),
    ),
    (
        re.compile(r'옛(?:날)?이야기|뒷이야기|옛날.{0,25}이야기|'
                   r'(?:오래전|오래된|입에서|입으로|입과입).{0,45}(?:전해|전하)'),
        ('옛이야기', '설화', '구연', '구전', '전설', '민담'),
    ),
    (
        re.compile(r'빗물.{0,14}(?:빼|빠지|흘려|흘러|고이지)|'
                   r'(?:포장|도로|마을길|공사).{0,32}물을(?:빼|흘려|흘러)'),
        ('배수', '수로', '배수로', '배수관'),
    ),
    (
        re.compile(r'(?:현재|지금).{0,22}(?:찾아가|어디로가|어디에있|가는길)'),
        ('도로명', '소재지', '주소'),
    ),
)
_CONTRAST = re.compile(r'말고|제외|빼고|다른것|아닌|아니라|대신')
_QUERY_YEAR = re.compile(r'(?<![0-9])([12][0-9]{3})\s*년')
_BARE_YEAR = re.compile(r'(?<![0-9])[12][0-9]{3}(?![0-9])')
_ROLE_WORDS = {
    'education': re.compile(r'공부|수업|강학|강의|교육|가르치|가르쳐|배우(?:던|는|려고)|배웠|'
                            r'학문을?\s*(?:익히|닦)|학교\s*(?:처럼|역할|용도)'),
    'ritual': re.compile(r'제례|제사|제향|향사|석전|제(?:를|향을)\s*올리'),
    'access': re.compile(r'드나들|출입|정문|문루|대문|입구'),
    'lodging': re.compile(r'숙박|숙소|묵던|묵었|잠(?:을|자|잔)|지내던\s*방'),
    'storage': re.compile(r'보관|저장|수장고|창고|쌓아\s*두'),
    'administration': re.compile(r'집무|행정\s*업무|업무를?\s*(?:보|봤)|일을\s*보던'),
    'exhibition': re.compile(r'전시|진열'),
}
_STRUCTURE = r'(?:건물|공간|시설|장소|곳|강당|교실|사당|숙소|수장고|창고|집무실|관청|문루|출입구|대문|정문|전시실|전시관|방|전각)'
_ROLE_IDENTITY = re.compile(rf'(?:어느|어떤|무슨)\s*{_STRUCTURE}|'
                            rf'{_STRUCTURE}\s*(?:의\s*)?(?:(?:정확한|정식)\s*)?(?:이름|명칭)|'
                            r'(?:곳|곳이|장소|장소가)\s*어디|어디(?:였|에서\s*(?:하|했))')
_ROLE_ASK = re.compile(r'역할|쓰임|용도|무슨\s*일|뭐\s*하|뭘\s*하|어디에\s*쓰|'
                       r'어떻게\s*쓰|쓰였|쓰이던|사용되던|(?:맞|아닌)\s*(?:나요|가요|건가요|거예요)')
_ROLE_OTHER_FACET = re.compile(r'주소|지번|소재지|찾아가|가는\s*길|사진|지도|수리|보수|기단|지붕|'
                               r'언제|몇\s*(?:년|층|칸|채|개)|[12][0-9]{3}\s*년|높이|크기|입장료|개방')
_CLAUSE_BREAK = re.compile(r'[.!?。！？;；,，\n]+')
_ROLE_PREDICATE = re.compile(rf'{_STRUCTURE}\s*(?:이(?:고|다|었(?:고|다)|에요|였(?:고|다))|'
                             r'였(?:고|다|어요)|예요|입니다)$|'
                             r'(?:쓰였|사용됐|사용되었|사용했|공부했|가르쳤|치렀|보관했|'
                             r'지냈|맡았|출입했|묵었|드나들었)(?:고|다|어요|습니다)$')
_UNATTESTED = re.compile(r'않|아니|못\s*(?:하|했)|없|추정|가능성|전해진|전해지|전해\s*오|'
                         r'(?:안|못)\s+(?:쓰|하|공부|배우|가르치|지내|보관|전시)')
_INCIDENTAL = re.compile(r'(?:앞|뒤|옆|근처|주변|부근|맞은편)\s*(?:에|쪽|으로)|가까운|위치한|'
                         r'마주\s*보는|나란히|인접한|예정|계획')
_EXCLUDED_BUILDING = re.compile(r'^\s*(?:은|는|이|가|을|를)?\s*(?:말고|빼고|제외|아닌)')
_PUBLICATION_TYPES = {
    'yearbook': r'(?:통계\s*)?연보|통계\s*책(?:자)?',
    'chronicle': r'(?:[가-힣]{2,6}시|시청|시)\s*(?:의\s*)?연혁',
    'pledge': r'공약\s*(?:사업\s*)?(?:추진\s*(?:현황|기록|보고서)?|자료|보고서|현황)',
    'annual_plan': r'(?:(?:주요\s*)?업무\s*(?:추진\s*)?|추진\s*)계획서?',
    'development_plan': r'(?:중\s*장기\s*)?발전\s*계획서?|계획\s*보고서',
    'report': r'(?:최종|계획|결과|정비|사업|연구|용역|성과|실적)?\s*보고서',
    'gazette': r'(?:시|도|군)보\s*(?:제\s*)?\d*\s*호?',
    'notice': r'(?:공사\s*)?공고',
    'encyclopedia': r'(?:한국\s*민족\s*문화\s*대)?백과\s*사전',
    'ordinance': r'조례',
}
_PUBLICATION = re.compile('|'.join(f'(?P<{kind}>{form})' for kind, form in _PUBLICATION_TYPES.items()))
_ISSUE_YEAR = re.compile(r'(?<!\d)([12]\d{3})(?:\s*년)?(?:\s*도|\s*판)?\s*(?:(?:[가-힣]{2,8}시|시청|시)\s*)?$')
_STATED_YEAR = re.compile(r'(?<!\d)([12]\d{3})(?:\s*년|\s*판)')
_COORDINATED_ISSUES = re.compile(
    r'(?<!\d)([12]\d{3}\s*(?:년|판)?(?:\s*(?:과|와|랑|하고|및|,|·)\s*[12]\d{3}\s*(?:년|판)?){1,2})\s*$'
)
_QUOTED_PUBLICATION = re.compile(r'“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"')
_PUBLICATION_USE = re.compile(
    r'^\s*(?:(?:은|는|이|가|을|를|만|의|로는|에는|에서만|에선|에서는|에서|와|과|랑|하고)'
    r'(?=\s|$|[,.。!！?？]|(?:만|각각|전부|둘|두|그|이|어떻게|무슨))|'
    r'에\s*(?:실린|적힌|나오는|나온|올라온|기록된|따르면)|'
    r'(?:으로|로)\s*(?:갈|가볼|바꿔|바꿀|돌아|넘어)|기준|인용|출처)'
)
_PUBLICATION_NEGATED = re.compile(r'^\s*(?:은|는|이|가|을|를|도)?\s*(?:말고|빼(?:고|서|면|\s*주)|뺀|제외|제하고|아닌|아니라)')
_OTHER_PUBLICATION = re.compile(r'(?:다른|나머지|그\s*밖의|기타)\s*$')
_EDITION_TOPIC = re.compile(
    r'^(?:제\s*)?\d+\s*(?:대|회|호|권|집|판)$'
)
_SOURCE_GENERIC_TERMS = frozenset((
    '보고서', '연보', '통계연보', '연혁', '공약자료', '공고', '조례', '백과사전', '기록', '정비사업',
    '방법', '대상', '누구', '무엇인', '각각', '관련', '해당', '현황', '자료', '출처', '알려',
    '위치', '대상지', '예정지', '지번', '산번지', '신설', '사업', '신축',
))
_PUBLISHER_LABEL = (
    r'^(?:의)?\s*(?:(?:공식|행사|현장)\s*)?'
    r'(?:안내|설명|홈페이지|자료|기록|정보|보도\s*자료|보도|기사|발표|소식)?\s*'
)
_PUBLISHER_ATTRIBUTION = re.compile(_PUBLISHER_LABEL + r'(?:에서\s*만|만|에만|에서|에\s*(?:따르면|기록된))')
_PUBLISHER_EXCLUSIVE = re.compile(_PUBLISHER_LABEL + r'(?:에서\s*만|만|에만|(?:으)?로\s*만|에\s*한정)')
_LEADING_SCOPE = re.compile(
    _PUBLISHER_EXCLUSIVE.pattern + r'\s*(?:(?:보고|읽고|볼게요|볼래요|기준으로)|'
    r'(?:확인|참고|인용|사용)(?:해서|하고|해\s*주(?:세요|실래요)|해\s*줘요?))?\s*$'
)
_SIGNED_EXCLUSIVE_SOURCE = re.compile(
    r'^\s*(?P<label>[가-힣A-Za-z0-9 ·-]{2,60}?)\s+'
    r'(?:근거|출처|자료|기록|링크)(?:는|은|을|를)?\s*'
    r'(?:(?:하나|한\s*(?:건|개|편))\s*)?만\s*(?:붙여|달아|인용|첨부|보여|주시|주세요|줘|제공|확인해)'
)
_SIGNED_SOURCE_CONTRAST = re.compile(
    r'^\s*(?P<exclude>[가-힣0-9 ]{2,24}?)\s*(?:말고|빼고|제외하고)\s*'
    r'(?P<include>[가-힣0-9 ]{2,26}?)(?:만|으로)\s*(?:볼|보겠|찾|갈|가겠|확인할|살펴볼)')
_CONTRAST_WORDS = frozenset(('자료', '장소', '쪽', '다른', '먼저', '두번째', '그', '보기'))
_EVENT_QUERY = re.compile(r'회의|간담회|주민\s*건의|(?:시|담당자)(?:에|한테|에게)\s*(?:말|얘기|이야기|건의|부탁)|'
                          r'(?:해|해\s*달라|해\s*달라고)\s*(?:달랬|달라고\s*(?:했|건의|요청|부탁))|'
                          r'건의|제안|요청\s*했|모(?:였|인)\s*(?:자리|날)')
_VENUE_TRAILER = re.compile(r'^(?:\s*(?:강당|회관|회의실|광장|학교|교실|마당|운동장|체육관|홀))?\s*에서')
_OCCURRENCE = re.compile(r'회의|간담회|대화|모임|행사|대회|제례|축제|설명회')
_OCCURRED = re.compile(r'열렸|열었다|개최(?:됐|되었|했다|한)|진행(?:됐|되었|했다)|모였다|진행했|가졌다')


@dataclass(frozen=True)
class BuildingRole:
    name: str
    roles: frozenset[str]
    statement: str
    source_id: str


@dataclass(frozen=True)
class PublicationMatch:
    label: str
    source_ids: tuple[str, ...]


def _publication_year(text, match):
    before = text[:match.start()]
    if issue := _ISSUE_YEAR.search(before):
        return issue[1]
    if match.lastgroup in ('report', 'pledge'):
        # Report labels may put the issue year before a qualified title or month.
        lead = _CLAUSE_BREAK.split(before)[-1][-42:]
        years = set(_STATED_YEAR.findall(lead))
        if len(years) == 1:
            return years.pop()
    return None


def _publication_keys(row):
    """Read edition names from the catalog's attribution and title, ahead of cited facts."""
    keys = set()
    title = row['title']
    # The initial sentence attributes the excerpt to its own source. Later comparisons
    # and bibliographical references are not authorities for the excerpt itself.
    lead = row['text'].split('. ', 1)[0]
    for context in (title, lead):
        for match in _PUBLICATION.finditer(context):
            if match.start() > 72:
                continue
            keys.add((match.lastgroup, _publication_year(context, match)))
    return keys


def _publication_mentions(question):
    quoted = tuple(_QUOTED_PUBLICATION.finditer(question))
    for match in _PUBLICATION.finditer(question):
        tail = question[match.end():]
        quote = next((span for span in quoted if span.start() < match.start() < span.end()), None)
        if quote:
            if question[match.end():quote.end() - 1].strip():
                continue
            tail = question[quote.end():]
        issue_series = _COORDINATED_ISSUES.search(question[:match.start()])
        years = _BARE_YEAR.findall(issue_series[1]) if issue_series else (_publication_year(question, match),)
        yield match, tail, years


class PublicSourceIndex:
    """Select exact publication or venue-event excerpts before broad place retrieval."""

    def __init__(self, documents):
        self.records = {row['id']: row for row in documents}
        self._publications = defaultdict(list)
        self._publishers = defaultdict(list)
        self._venue_records = []
        for row in self.records.values():
            if row.get('publisher'):
                self._publishers[row['publisher']].append(row)
            locator = urldefrag(row['url'])[0] if row.get('url') else row['id']
            for kind, year in _publication_keys(row):
                self._publications[kind].append((year, locator, row))
            opening = row['text'].split('. ', 1)[0]
            if _OCCURRENCE.search(opening) and _OCCURRED.search(opening):
                self._venue_records.append((opening, frozenset(_STATED_YEAR.findall(opening)), row))

    def _named_publishers(self, question, attribution):
        quoted = tuple(_QUOTED_PUBLICATION.finditer(question))
        publishers = []
        for name in self._publishers:
            for match in re.finditer(r'(?<![가-힣A-Za-z0-9])' + re.escape(name), question):
                quote = next((span for span in quoted if span.start() <= match.start() < span.end()), None)
                if quote and (match.start() != quote.start() + 1 or match.end() != quote.end() - 1):
                    continue
                if attribution.match(question[quote.end() if quote else match.end():]):
                    publishers.append(name)
                    break
        return publishers

    def publisher_rows(self, question, place):
        """Resolve an attributed request using the public catalog's publisher and place fields."""
        publishers = self._named_publishers(question, _PUBLISHER_ATTRIBUTION) if place else ()
        if len(publishers) != 1:
            return ()
        excluded = self.excluded_source_ids(question)
        rows = [row for row in self._publishers[publishers[0]] if row.get('place') == place and row['id'] not in excluded]
        ordered = rank(rows, question, 4)
        return tuple(ordered[:1] if re.search(r'에서만|에만|설명만|안내만|하나만|한\s*(?:개|건|편)만', question)
                     else ordered)

    def excluded_source_ids(self, question):
        """Identify catalog editions explicitly excluded by the current request."""
        mentions = tuple(_publication_mentions(question))
        excluded = set()
        for match, tail, years in mentions:
            if not _PUBLICATION_NEGATED.match(tail):
                continue
            matching = {row['id'] for edition, _, row in self._publications[match.lastgroup]
                        if None in years or edition in years}
            if _OTHER_PUBLICATION.search(question[:match.start()]):
                for include, after, included_years in mentions:
                    if include.lastgroup == match.lastgroup and not _PUBLICATION_NEGATED.match(after) and _PUBLICATION_USE.match(after):
                        for year in included_years:
                            matching.difference_update(self._rank_publication(question, include, year))
            excluded.update(matching)
        return frozenset(excluded)

    def leading_scope(self, question, *, place=None):
        """Recognize a source-only preamble before separately phrased factual requests."""
        parts = _CLAUSE_BREAK.split(question, maxsplit=1)
        if len(parts) != 2 or not parts[1].strip():
            return None
        lead, remainder = (part.strip() for part in parts)

        def declares(label):
            spellings = (label, f'“{label}”', f'‘{label}’', f'「{label}」', f'『{label}』', f'"{label}"')
            return any(lead.startswith(spelling) and _LEADING_SCOPE.fullmatch(lead[len(spelling):])
                       for spelling in spellings)

        exact = [row for row in self.records.values() if row.get('publisher') and declares(row['title'])]
        publishers = {row['publisher'] for row in exact} if exact else {
            name for name in self._publishers if declares(name)
        }
        if len(publishers) != 1:
            return None
        publisher, = publishers
        # An explicit different authority or publication in a later clause keeps
        # its own provenance rather than inheriting the preamble.
        if set(self._named_publishers(remainder, _PUBLISHER_ATTRIBUTION)) - {publisher} or self.requested(remainder):
            return None
        excluded = self.excluded_source_ids(question)
        if exact:
            label = exact[0]['title']
            rows = [row for row in exact if row['id'] not in excluded]
            if len({urldefrag(row.get('url') or row['id'])[0] for row in rows}) != 1:
                return PublicationMatch(label, ())
            return PublicationMatch(label, tuple(row['id'] for row in rows[:6]))
        else:
            label = publisher
            rows = [row for row in self._publishers[publisher] if row['id'] not in excluded
                    and (not place or row.get('place') == place or not row.get('place')
                         and _compact(place) in _compact(row['text']))]
        return PublicationMatch(label, tuple(row['id'] for row in rank(rows, remainder, 6)))

    def required_scope(self, question, *, place=None, prior_ids=()):
        """Return an explicit source-only scope. An empty scope never permits fallback."""
        excluded = self.excluded_source_ids(question)
        publishers = self._named_publishers(question, _PUBLISHER_EXCLUSIVE)
        if not publishers and excluded:
            publishers = self._named_publishers(question, _PUBLISHER_ATTRIBUTION)
        if len(publishers) == 1:
            publisher, = publishers
            rows = [row for row in self._publishers[publisher] if row['id'] not in excluded
                    and (not place or row.get('place') == place or not row.get('place') and
                         _compact(place) in _compact(row['text']))]
            return PublicationMatch(publisher, tuple(row['id'] for row in rank(rows, question, 6)))
        if publishers or not prior_ids:
            return None
        previous = [row for ident in dict.fromkeys(prior_ids) if ident not in excluded
                    and (row := self.records.get(ident))]
        if (len(previous) == 2 and all(row.get('place') for row in previous)
                and previous[0]['place'] != previous[1]['place']
                and (contrast := _SIGNED_SOURCE_CONTRAST.match(question))):
            removed = [row for row in previous if _compact(contrast['exclude']) in _compact(row['text'])]
            if len(removed) == 1:
                other, = (row for row in previous if row is not removed[0])
                distinctive = set(terms(contrast['include'])) - _CONTRAST_WORDS
                labels = [word for word in distinctive if len(word) >= 2 and _compact(word) in _compact(other['text'])
                          and _compact(word) not in _compact(removed[0]['text'])]
                if labels:
                    return PublicationMatch(other['title'], (other['id'],))
        selectors = [match['label'] for part in _CLAUSE_BREAK.split(question)
                     if (match := _SIGNED_EXCLUSIVE_SOURCE.match(part)) and len(_compact(match['label'])) >= 4]
        if len(selectors) != 1:
            return None
        label, = selectors
        matches = tuple(row['id'] for row in previous
                        if any(_compact(label) in _compact(text) for text in (row['title'], row['text'], *row['topics'])))
        if matches:
            return PublicationMatch(label, matches)
        return PublicationMatch(label, ()) if len(terms(label)) >= 2 else None

    def requested(self, question):
        """Return ordered, disjoint candidates for unambiguous named publication mentions."""
        excluded = self.excluded_source_ids(question)
        scopes = []
        for match, tail, years in _publication_mentions(question):
            if _PUBLICATION_NEGATED.match(tail) or not _PUBLICATION_USE.match(tail):
                continue
            for year in years:
                source_ids = tuple(ident for ident in self._rank_publication(question, match, year)
                                   if ident not in excluded)
                if source_ids and not any(set(source_ids).intersection(scope.source_ids) for scope in scopes):
                    label = f'{year}년 {match[0].strip()}' if year else match[0].strip()
                    scopes.append(PublicationMatch(label, source_ids))
        return tuple(scopes)

    def _rank_publication(self, question, match, year):
        family = self._publications[match.lastgroup]
        allowed = {row['id']: (locator, row) for edition, locator, row in family
                   if year is None or year == edition}
        source_terms = set(terms(match[0])) | _SOURCE_GENERIC_TERMS
        topical = [word for word in terms(question)
                   if word not in source_terms and not re.fullmatch(r'\d+(?:년|판)?', word)]
        hits = []
        for ident, (locator, row) in allowed.items():
            title = _compact(row['title'])
            topics = {_compact(topic) for topic in row['topics']}
            quote = _compact(row['text'])
            anchors = {word for word in topical if len(word) >= 2 and _compact(word) in quote}
            title_hits = {word for word in anchors if _compact(word) in title or _compact(word) in topics}
            if anchors:
                hits.append((len(title_hits) * 2 + len(anchors), ident, locator))
        if not hits:
            return ()
        best = max(score for score, _, _ in hits)
        locators = {locator for score, _, locator in hits if score == best}
        if len(locators) != 1:
            return ()
        locator = locators.pop()
        matched = sorted((score, ident) for score, ident, key in hits if key == locator)
        if editions := {_compact(word) for word in terms(question) if _EDITION_TOPIC.fullmatch(word)}:
            exact = [(score, ident) for score, ident in matched
                     if any(label in _compact(self.records[ident]['title']) for label in editions)]
            if exact:
                matched = exact
        strong_entries = []
        for word in topical:
            matches = [ident for _, ident in matched if (
                _compact(word) in _compact(self.records[ident]['title']) if len(word) >= 4
                else word in terms(self.records[ident]['title'])
            )]
            if len(matches) == 1:
                strong_entries.extend(matches)
        ranked = [ident for score, ident in reversed(matched) if score >= max(1, best - 2)]
        return tuple(dict.fromkeys((*strong_entries, *ranked)))[:6]

    def event_rows(self, question, place, *, aliases=()):
        """Keep occurrences recorded at a venue distinct from evidence about the venue."""
        years = set(_STATED_YEAR.findall(question))
        if len(years) != 1 or not _EVENT_QUERY.search(question):
            return ()
        names = {name for name in (place, *aliases) if name}
        names.update(name.removesuffix('등학교') for name in tuple(names) if name.endswith('초등학교'))
        if not any(re.search(re.escape(name) + _VENUE_TRAILER.pattern.removeprefix('^'), question)
                   for name in names):
            return ()
        matched = [row for opening, stated, row in self._venue_records
                   if years <= stated and any(re.search(
                       re.escape(name) + _VENUE_TRAILER.pattern.removeprefix('^'), opening) for name in names)]
        return tuple(matched) if len(matched) == 1 else ()

    def is_event_reference(self, question, source_ids):
        return bool(_EVENT_QUERY.search(question) and any(row['id'] in source_ids
                                                           for _, _, row in self._venue_records))


def _compact(text):
    return re.sub(r'[^a-z0-9가-힣]', '', text.lower())


def asks_historical_access(question):
    compact = _compact(question)
    return bool(_HISTORICAL_ACCESS.search(compact) and not _CURRENT_LOCATION.search(compact))


def _building_names(text, names, *, particles=''):
    if not names:
        return ()
    alternatives = '|'.join(re.escape(name) for name in sorted(names, key=lambda name: (-len(name), name)))
    tail = particles or (r'(?:에서는|에는|에서|으로|이(?:라는|라고|에요|고|다|었[가-힣]*)|였[가-힣]*|'
                         r'예요|입니다|이랑|하고|'
                         r'은|는|이|가|을|를|의|에|와|과|랑|도|만|로)?')
    return tuple(re.finditer(rf'(?<![0-9A-Za-z가-힣])(?P<name>{alternatives}){tail}(?![0-9A-Za-z가-힣])', text))


def _role_labels(text):
    return frozenset(label for label, cue in _ROLE_WORDS.items() if cue.search(text))


def building_roles(documents):
    """Index the predicates explicitly attached to named structures in catalog text."""
    result = defaultdict(list)
    for row in documents:
        place = row.get('place')
        if not place:
            continue
        names = {topic for topic in row['topics'] if len(topic) >= 2 and topic != place}
        names.difference_update(row.get('place_aliases', ()))
        for sentence in _CLAUSE_BREAK.split(row['text']):
            subjects = _building_names(sentence, names, particles=r'(?:에서는|에는|에서|은|는|이|가)')
            if not subjects:
                continue
            lead = sentence[:subjects[0].start()].strip()
            if lead not in {'', place, place + '의', place + '에서', place + '에는'}:
                continue
            for index, subject in enumerate(subjects):
                stop = subjects[index + 1].start() if index + 1 < len(subjects) else len(sentence)
                predicate = sentence[subject.end():stop].strip()
                if (index and not sentence[:subject.start()].rstrip().endswith('고')
                        or not _ROLE_PREDICATE.search(predicate) or _UNATTESTED.search(predicate)
                        or _INCIDENTAL.search(predicate)):
                    continue
                if labels := _role_labels(predicate):
                    statement = sentence[subject.start():stop].strip()
                    statement = re.sub(r'고$', '다', statement)
                    result[place].append(BuildingRole(subject['name'], labels, statement, row['id']))
    return dict(result)


def named_role_places(question, roles_by_place):
    return {place for place, bindings in roles_by_place.items()
            if _building_names(question, {binding.name for binding in bindings})}


def named_building_clauses(text, building_names, place_names):
    """Keep consecutive clauses about the enclosing place and its buildings distinct."""
    if not building_names:
        return
    for sentence in _CLAUSE_BREAK.split(text):
        boundaries = [0]
        for subject in _building_names(sentence, building_names | set(place_names), particles=r'(?:은|는|이|가)'):
            if re.search(r'[고며]\s+$', sentence[:subject.start()]):
                boundaries.append(subject.start())
        for start, stop in zip(boundaries, [*boundaries[1:], len(sentence)], strict=True):
            clause = sentence[start:stop]
            for building in _building_names(clause, building_names):
                yield building['name'], clause


def requests_building_role(question, *, allow_other_facets=False):
    return bool((_ROLE_ASK.search(question) or _ROLE_IDENTITY.search(question))
                and (allow_other_facets or not _ROLE_OTHER_FACET.search(question)))


def role_selection(question, bindings):
    """Return subject-matched role evidence, an empty tuple for uncertainty, or None."""
    if not bindings:
        return None
    mentions = _building_names(question, {binding.name for binding in bindings})
    excluded = {match['name'] for match in mentions if _EXCLUDED_BUILDING.match(question[match.end():])}
    named = list(dict.fromkeys(match['name'] for match in mentions if match['name'] not in excluded))
    labels = _role_labels(question)
    by_name = defaultdict(dict)
    for binding in bindings:
        if binding.name not in excluded:
            by_name[binding.name].setdefault(binding.roles, binding)
    if labels:
        eligible = {label: [name for name, options in by_name.items() if any(label in roles for roles in options)]
                    for label in labels}
        if any(len(names) != 1 for names in eligible.values()):
            return ()
        selected = list(dict.fromkeys(eligible[label][0] for label in _ROLE_WORDS if label in eligible))
    elif named:
        selected = named
    elif _ROLE_ASK.search(question) and re.search(r'각각|차이|달랐|다른|두\s*건물|둘\s*다', question):
        selected = list(by_name)
    else:
        return None
    if len(by_name) == 2:
        selected.extend(name for name in by_name if name not in selected)
    return tuple(binding for name in selected for binding in by_name[name].values())


def supports_building_roles(claim, sources, roles_by_place, places=()):
    cited = {row['id'] for row in sources}
    names = {binding.name for roles in roles_by_place.values() for binding in roles}
    bindings = [binding for place, roles in roles_by_place.items()
                if not places or place in places for binding in roles]
    for part in _CLAUSE_BREAK.split(claim):
        mentions = _building_names(part, names)
        for index, name in enumerate(mentions):
            # A relative clause may put the function before the structure's name.
            start = name.end() if len(mentions) > 1 else 0
            stop = mentions[index + 1].start() if index + 1 < len(mentions) else len(part)
            span = part[start:stop]
            if (labels := _role_labels(span)) and not _INCIDENTAL.search(span):
                if (_UNATTESTED.search(span) or not any(binding.name == name['name'] and labels <= binding.roles
                                                       and binding.source_id in cited for binding in bindings)):
                    return False
    return True


def rank_public_evidence(documents, query, limit, *, df=None, named_places=(), expand=True):
    """Preserve ordinary lexical ranking and recover an evidence row per requested topic.

    The caller supplies only admissible records and binds/excludes named places
    before ranking. A verified prior-source restriction can disable expansion.
    """
    primary = rank(documents, query, limit, df=df)
    if not expand or limit <= 0:
        return primary

    compact = _compact(query)
    if _CONTRAST.search(compact):
        return primary
    groups = [words for trigger, words in _GROUPS if trigger.search(compact)]
    if not groups:
        return primary

    years = set(_QUERY_YEAR.findall(query))
    places = {_compact(place) for place in named_places}
    eligible = []
    for row in documents:
        content = ' '.join([row.get('title', ''), row['text'], *row.get('topics', [])])
        if years and not years.intersection(_BARE_YEAR.findall(content)):
            continue
        place = row.get('place')
        if places and (not place or _compact(place) not in places):
            continue
        eligible.append((row, _compact(content)))

    supplemental = []
    for words in groups:
        relevant = [row for row, text in eligible if any(word in text for word in words)]
        expanded_query = ' '.join((query, *words))
        supplemental.extend(rank(relevant, expanded_query, 1, df=df))

    return list({row['id']: row for row in supplemental + primary}.values())[:limit]
