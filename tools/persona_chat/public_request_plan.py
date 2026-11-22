"""Plan Korean public-guide media requests using only caller-approved place aliases."""

from dataclasses import dataclass
import re
import unicodedata

from .public_formats import _FORMATS, requested_format
from .public_personas import PERSONA_ADDRESS


@dataclass(frozen=True)
class MediaBinding:
    kind: str
    place_id: str
    quantity: int = 1
    another: bool = False


@dataclass(frozen=True)
class PublicRequestPlan:
    places: tuple[str, ...]
    media: tuple[MediaBinding, ...]
    format: str | None
    explanation: bool
    query: str
    needs_clarification: bool
    unresolved_media: tuple[str, ...]


@dataclass(frozen=True)
class _Place:
    start: int
    end: int
    ids: tuple[str, ...]


_PARTICLE = r'(?:쪽에는|쪽은|으로는|에서는|에는|에선|에서|으로|이랑|하고|까지|부터|이거나|이라는|라는|이나|은|는|을|를|이|가|도|만|에|의|과|와|랑|로)'
_MAP = (r'(?:지도\s*핀|(?:위치|장소)\s*(?:가\s*)?'
        r'(?:(?:찍힌|표시된|표기된|나온)\s*(?:그림|이미지)|핀)|'
        r'(?:(?:(?:위치|장소)(?:가\s*(?:나오는|표시된))?|어디(?:에)?\s*있는지|(?:찾아\s*)?가는|가리키는)\s*)?'
        r'(?:지도|약도|안내도|맵))')
_CURRENT_APPEARANCE = r'(?:지금|현재)\s*모습'
_PHOTO = (rf'(?:(?:실물|실제|건물|외관|전경)\s*사진|실사진|사진|이미지|'
          rf'(?:건물|시설|현장)\s*(?:의\s*)?모습|{_CURRENT_APPEARANCE})')
_MEDIA_WORD = rf'{_MAP}|{_PHOTO}'
_BREAK = r'$|[\s.,/;:!?，。！？]'
_CONTINUATION = rf'말고|빼고|보여|부탁|표시|주세요|줘|{_MEDIA_WORD}'
_ENDING = rf'(?={_BREAK}|도요(?={_BREAK})|{_PARTICLE}(?={_BREAK})|(?:{_PARTICLE})?(?:{_CONTINUATION}))'
_MEDIA = re.compile(rf'(?P<map>{_MAP})|(?P<photo>{_PHOTO})')
_IMPLICIT_MEDIA = re.compile(r'핀|그림|모습|(?:찍힌|표시된|표기된|나온)\s*이미지')
_SUFFIX = re.compile(_ENDING)
_WORD_CHAR = re.compile(r'[0-9a-z가-힣]')
_CLAUSE = re.compile(r'[,;.!?，。！？/\n]|(?:그리고|그다음|다음으로|별개로)(?=\s)')
_FACT_CONNECTOR = re.compile(r'(?:알려|설명해|소개해|말해|정리해)\s*주고(?=\s)')
_VISUAL_JOIN = r'(?:와|과|랑|이랑|하고|및)'
_NAVIGATION_DESTINATION = (
    r'(?:(?:내비(?:게이션)?|네비(?:게이션)?|지도\s*앱|길\s*찾기)에\s*(?:넣을|찍을|입력할|검색할)\s*)?'
    r'(?:도로명\s*)?(?:주소|소재지)'
)
_VISUAL_DETAIL = (r'(?:모습|외관|입구|정문|전경|단청|현판|(?:목재\s*)?창호|'
                  r'(?:(?:숲길|등산로|산책로|탐방로)\s*)?(?:안내판|표지판|이정표)|(?:길가\s*)?꽃)')
_VISUAL_SUBJECT = re.compile(
    rf'(?<![가-힣])\s*(?:{_PARTICLE})?\s*{_VISUAL_DETAIL}(?:이나|이랑|과|와|하고)?'
    rf'(?:\s*{_VISUAL_DETAIL})?(?:은|는|을|를|이|가|도|만)?(?=\s|$)\s*'
)
_QUOTED = re.compile(r'“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|"[^"\n]*"')
_EXCLUSION = re.compile(
    rf'^\s*(?:{_PARTICLE})?\s*(?:말고|빼고|제외(?:하고|해|한)|아닌|대신|필요\s*없|'
    r'(?:보여\s*주|보내|띄우|올리|붙이|넣|열|표시하)지\s*말)'
)
_COMPLETED_VISIT = re.compile(
    rf'^\s*(?:(?:방문|답사|구경)\s*)?(?:{_PARTICLE})?\s*(?:일단\s*)?'
    r'(?:됐(?:고|어요|습니다)|봤(?:으니(?:까)?|는데요|어요|습니다)|'
    r'(?:다\s*)?(?:(?:알아|살펴|둘러)\s*봤|확인했)(?:으니(?:까)?|고|어요|습니다)|'
    r'다\s*봤(?:으니(?:까)?|어요|습니다)|'
    r'그만\s*보고(?!\s*(?:싶|있|계시)))'
    rf'(?={_BREAK}|이제|이번엔)'
)
_PLACE_SWITCH = re.compile(rf'^\s*(?:{_PARTICLE})?\s*(?:말고|빼고|제외하고)(?={_BREAK}|이제|이번엔)')
_TRANSITION_LEAD = re.compile(
    r'\s*(?:(?:근데|그런데|그럼|그러면|아까|방금|일단|이제|이젠|이번엔|이번에는|대신)\s+)*'
)
_SEQUENCED_VISIT = re.compile(r'\s*(?:그\s*)?다음(?:에는|엔|으로(?:는)?|은)?\s+')
_VISIT_ACTION = re.compile(
    r'\s*(?:에|으?로)\s*(?:갈(?:게|래|\s*거예)|가\s*볼(?:게|래)|가\s*보려고|옮길(?:게|래))'
    r'요?\s*[.!。！,，]\s*(?=\S)'
)
_PHOTO_COUNT = r'[1-9][0-9]{0,2}|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열'
_JOIN_PREFIX = rf'^\s*(?:{_PARTICLE})?\s*(?:(?:{_PHOTO_COUNT})\s*장|하나)?\s*(?:와|과|및|이랑|랑|하고)\s*'
_JOIN = re.compile(_JOIN_PREFIX + r'$')
_MEDIA_VERB_JOIN = re.compile(r'^\s*(?:을|를)?\s*(?:붙이|첨부하|보여\s*주|띄우)고\s*$')
_BEFORE_TARGET = re.compile(r'^\s*(?:(?:에는|에선|에서|에|으로는|으로|로는|로|은|는)\s*|[:：]\s*)?$')
_LEADS_TARGET = re.compile(r'^\s*(?:에는|에선|에서|에|으로는|로는|은|는|[:：])(?=\s|$)\s*')
_WHAT_PLACE = (r'(?:어떤|무슨|뭐\s*하는|뭘\s*하는)\s*(?:곳|장소|건물|시설)인지|'
               r'(?:어떤|무슨)\s*(?:곳|장소|건물|시설)이었는지|'
               r'(?:뭐|뭘|무슨\s*일)\s*하(?:는|던)\s*(?:데|곳)(?:야|예요|였어|였나요|인지)')
_SHARED_FACT = re.compile(
    rf'^\s*(?:{_NAVIGATION_DESTINATION}|(?:(?:옛날|예전)(?:에|에는)?|원래|한때)?\s*(?:{_WHAT_PLACE}))'
    rf'\s*{_VISUAL_JOIN}\s*$'
)
_WHERE = r'(?:(?:정확히|대략|대충)\s*)?어디(?:에\s*있는지|인지|쯤인지|에)?'
_FACT_TERM = r'연혁|역사|유래|(?:도로명\s*)?주소|소재지|지번|건축|용도|쓰임|역할|위치'
_PHOTO_PROVIDER = (
    r'(?:(?:우리\s*)?(?:기록팀|기억이음(?:\s*기록팀)?)|우리\s*(?:아카이브|기록집))'
    r'(?:(?:에서|이|가|의)?\s*(?:현장에서\s*)?(?:직접\s*)?'
    r'(?:찍은|촬영한|찍어\s*둔|촬영해\s*둔|남긴|남겨\s*둔|보관한|공개한))?'
)
_CREDITED_PHOTO_JOIN = re.compile(rf'{_JOIN_PREFIX}{_PHOTO_PROVIDER}\s*$')
_PHOTO_SOURCE_REPHRASE = re.compile(rf'^\s*(?:을|를)?\s*{_PHOTO_PROVIDER}\s*$')
_PHOTO_DEPICTION = re.compile(r'^\s*(?:보이는|찍힌|담긴)\s*')
_AFTER_TARGET = re.compile(
    rf'^\s*(?:{_PARTICLE})?\s*(?:(?:의|대해서|주변|부근|인근|근처|장소|일대|쪽|모습|'
    rf'(?:찾아\s*)?갈\s*때\s*(?:쓸|볼|필요한)|방문할\s*때\s*(?:쓸|볼|필요한)|'
    rf'도착\s*지점|옛날에|예전에|원래|(?:설명|소개)하고|알려\s*주고|'
    rf'본\s*적\s*없는데|한눈에\s*볼\s*수\s*있게|(?:가\s*볼|갈)\s*건데|'
    rf'각각|갔을\s*때|{_PHOTO_PROVIDER}|표시(?:한|된|해둔)|표기(?:한|된)|찍(?:은|힌)|{_FACT_TERM}|{_WHAT_PLACE}|{_WHERE})'
    rf'(?:\s*{_PARTICLE})?\s*)*$'
)
_PLACE_RELATIVE = re.compile(r'^\s*(?:의\s*)?(?:앞|뒤|옆|맞은편|건너편)(?:\s*(?:에|에\s*있는))?')
_REFERENCE_NOUN = r'(?:곳|장소|시설|건물|위치|자리|쪽|누각|전각)'
_REFERENCE_DETERMINER = (
    r'(?:그|같은|해당|(?:방금|앞에서)\s*(?:말한|본)|'
    r'(?:아까|방금|지금)\s*(?:옮겨서\s*)?(?:둘러\s*)?보(?:던|고\s*있던))'
)
_UNFINISHED_REFERENCE = re.compile(rf'(?:^|\s){_REFERENCE_DETERMINER}\s*$')
_REFERENCE = re.compile(
    rf'거기(?:에서|에선|서)?|거긴|거길|{_REFERENCE_DETERMINER}\s*{_REFERENCE_NOUN}'
)
_DIFFERENT_MEDIA = re.compile(r'(?<![가-힣])(?:다른|새로운|새)\s*$')
_ALTERNATE_VIEW = re.compile(
    r'(?:(?:그럼|그러면)\s+)?(?:다른|또\s*다른)\s*(?:각도|구도|방향)'
    r'(?:에서|로)?\s*(?:(?:찍은|보이는)\s*(?:것|거))?(?:도|요)?'
    r'(?:\s*(?:한\s*장\s*더\s*)?(?:보여\s*(?:줘(?:요)?|주세요|줄래요?)?|'
    r'볼\s*수\s*있(?:어(?:요)?|나요)|볼(?:래요|까요)|부탁(?:해요)?))?\s*[.!?。！？]*'
)
_PHOTO_QUANTITY = re.compile(
    rf'^\s*(?:{_PARTICLE})?\s*(?:(?:있으면|있다면|있을\s*경우(?:에는|엔)?)\s*)?'
    rf'(?P<count>{_PHOTO_COUNT})\s*장'
)
_KOREAN_QUANTITIES = {word: n for n, word in enumerate(
    ('한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉', '열'), 1)}
_MEDIA_USE = re.compile(
    r'보여|띄워|열어|올려|보내|첨부|가져와|내놔|보고\s*싶|볼\s*수\s*있|볼래|볼까요|'
    r'있나(?:요)?(?=$|[\s.!?。！？])|있어(?:요)?(?=$|[\s.!?。！？])|있을까요|없나요|'
    r'부탁|표시해|표시하[고기]|표기해|짚어|짚고|찾게\s*해|'
    r'찍어|그려|나타내|만들어|설명해|붙여|붙이고|꺼내|눌러|같이\s*봐요|봤으면|주세요|줘|알려\s*(?:줘|주)'
)
_MEDIA_COORDINATED_REQUEST = re.compile(r'^\s*도\s*보고(?=$|[\s.,!?。！？])')
_DIRECT_MEDIA_USE = re.compile(r'보여|띄워|열어|올려|첨부|붙여|가져와|보고\s*싶|볼\s*수\s*있|표시해|표기해|찍어|그려')
_DISCUSSION = re.compile(
    rf'^\s*(?:{_PARTICLE})?\s*(?:속|안에\s*나온|자료|에서\s*보이|나온|나오는|보이는|찍힌|'
    r'실린|별개로|보고\s*(?:나서|그)|찍었는지|표기했는지|표시했는지|첨부했는지|보여\s*줬는지|나왔는지|무슨\s*차이)'
)
_DISCUSSION_ONLY = re.compile(r'무슨\s*차이|어떤\s*차이|어떻게\s*다른지|표기했는지|표시했는지|첨부했는지|보여\s*줬는지')
_BARE = re.compile(rf'^\s*(?:{_PARTICLE})?\s*(?:(?:며|좀)\s*요?|(?:같이|함께)\s*요|요)?\s*[.!?。！？]*\s*$')
_FORM_CONTEXT = re.compile(rf'^{PERSONA_ADDRESS}[!,，\s]+')
_NEUTRAL = re.compile(
    rf'^\s*(?:(?:{_WHERE}|우리\s*(?:동네|마을)|이\s*(?:동네|마을|근처)|동네|마을|이곳|여기|주변|근처|일대|장소|위치|'
    rf'{_PHOTO_PROVIDER}|지도|약도|안내도|맵|실물|실사진|사진|이미지|보여\s*주지\s*말고|말고|빼고|그리고|'
    r'어느\s*지점인지|좌표|그\s*다음|마지막으로|(?:헷갈릴까|길\s*잃을까)\s*봐|'
    r'다시|한\s*번(?:만)?\s*더|같이|함께|'
    r'우선|그냥|그럼|그러면|또|하나|한\s*장|한번|한\s*번|좀|과|와|이랑|하고|랑|도|은|는|을|를|만|의|에|으로|로|[,])\s*)*$'
)
_EXPLANATION = re.compile(
    rf'{_WHAT_PLACE}|설명|소개|이야기|연혁|유래|역사|건축|주소|소재지|지번|쓰임|용도|역할|입장료|주차|화장실|'
    r'개방\s*시간|운영\s*시간|인구|연도|왜|언제|무엇|몇\s*(?:년|명|시|개|기|층|칸|채)|경로|가는\s*길|비교|차이|'
    r'무료|유료|공짜|(?:돈|요금|비용)\s*(?:을|를|이)?\s*(?:내|드|들)|'
    r'걸어\s*(?:가|오).{0,22}걸리|걸어\s*(?:가|오).{0,22}걸려|(?:몇|얼마나)\s*(?:분\s*)?걸[리려]|'
    r'어디\s*(?:야|예요|인가요|(?:에|쯤에)?\s*있(?:어|나요|는지|고|으며|었고))'
)
_FORMAT_CONNECTOR = re.compile(r'\s*(?:정리|요약|작성|변환|제공|저장)\s*하(?:고|면서|여)|\s*(?:정리|요약|작성|변환|제공|저장)해서')


def _normal(text):
    return unicodedata.normalize('NFKC', text).casefold()


def _compact(text):
    return re.sub(r'\s+', '', _normal(text))


def _word_start(text, start):
    return start == 0 or not _WORD_CHAR.fullmatch(text[start - 1])


def _places(text, aliases):
    normalized = {}
    for alias, ids in aliases.items():
        if not (key := _compact(alias)):
            continue
        normalized.setdefault(key, set()).update((ids,) if isinstance(ids, str) else ids)
    if not normalized:
        return []
    pattern = '|'.join(r'\s*'.join(map(re.escape, alias)) for alias in sorted(normalized, key=lambda key: (-len(key), key)))
    mentions = []
    for match in re.finditer(pattern, text):
        if _word_start(text, match.start()) and _SUFFIX.match(text, match.end()):
            mentions.append(_Place(match.start(), match.end(), tuple(sorted(normalized[_compact(match[0])]))))
    return mentions


def is_completed_place_transition(clause, aliases):
    """Identify a clause that only acknowledges the already visited place."""
    text = _normal(clause.strip())
    for place in _places(text, aliases):
        suffix = text[place.end:]
        if (completed := _COMPLETED_VISIT.match(suffix)) and not suffix[completed.end():].strip(' .!。！'):
            return True
    return False


def active_place_query(question, aliases):
    """Keep the current destination and its request when a visit advances."""
    original = question.strip()
    normalized = _normal(original)
    if len(normalized) != len(original):
        return question
    # Preserve the original wording while matching aliases case-insensitively.
    masked = _QUOTED.sub(lambda match: ' ' * len(match[0]), normalized)
    places = _places(masked, aliases)
    if not places or len(places[0].ids) != 1:
        return question
    old = places[0]
    lead = _FORM_CONTEXT.sub('', normalized[:old.start])
    if len(places) == 1 and _SEQUENCED_VISIT.fullmatch(lead):
        if visit := _VISIT_ACTION.match(masked, old.end):
            return f'{original[old.start:old.end]} {original[visit.end():]}'
    if not _TRANSITION_LEAD.fullmatch(lead):
        return question
    suffix = masked[old.end:]
    if not (switch := _COMPLETED_VISIT.match(suffix) or _PLACE_SWITCH.match(suffix)):
        return question
    start = old.end + switch.end()
    while start < len(original) and original[start] in ' \t\r\n.,;:!?，。！？':
        start += 1
    new = next((place for place in places if place.start >= start), None)
    if (new and len(new.ids) == 1 and new.ids != old.ids
            and _TRANSITION_LEAD.fullmatch(normalized[start:new.start])):
        return original[start:]
    return question


def _media(text, places):
    place_ends = {place.end for place in places}
    return [match for match in _MEDIA.finditer(text)
            if (_word_start(text, match.start()) or match.start() in place_ends)
            and _SUFFIX.match(text, match.end())]


def refers_to_visit(question):
    """Require evidence of a prior destination before accepting a model visit binding."""
    text = _QUOTED.sub(' ', _normal(question))
    suffixes = (text[match.end():] for match in _REFERENCE.finditer(text))
    return any(not (_EXCLUSION.match(suffix) or _PLACE_RELATIVE.match(suffix)) for suffix in suffixes)


def _joined(text, matches, index, *, verbs=False):
    if not index:
        return False
    gap = text[matches[index - 1].end():matches[index].start()]
    return bool(_JOIN.fullmatch(gap) or verbs and _MEDIA_VERB_JOIN.fullmatch(gap)
                or matches[index].lastgroup == 'photo' and _CREDITED_PHOTO_JOIN.fullmatch(gap))


def _negative_media(text, matches):
    negative = set()
    for index, match in enumerate(matches):
        if not _EXCLUSION.match(text[match.end():]):
            continue
        negative.add(index)
        while _joined(text, matches, index):
            index -= 1
            negative.add(index)
    return negative


def _clause_span(text, match):
    separators = list(_CLAUSE.finditer(text))
    start = max((separator.end() for separator in separators if separator.end() <= match.start()), default=0)
    end = min((separator.start() for separator in separators if separator.start() >= match.end()), default=len(text))
    return start, end


def _targets(text, candidates):
    if not candidates:
        return ()
    if len(candidates) > 1 and not all(_JOIN.fullmatch(text[left.end:right.start])
                                      for left, right in zip(candidates, candidates[1:])):
        return ()
    if any(len(place.ids) != 1 for place in candidates):
        return ()
    return tuple(dict.fromkeys(place.ids[0] for place in candidates))


def _format_chain(text):
    """Recognize a format instruction coordinated with a following medium."""
    for marker in _FORMATS.finditer(text):
        if _FORMAT_CONNECTOR.fullmatch(text[marker.end():].rstrip()):
            return marker.start(), marker.lastgroup
    return None


def _local_targets(text, match, places, start, end):
    tail = text[match.end():end]
    right = [place for place in places if match.end() <= place.start and place.end <= end]
    if lead := _LEADS_TARGET.match(tail):
        if right and _BEFORE_TARGET.fullmatch(text[match.end():right[0].start]):
            return _targets(text, right), True
        possible_subject = _MEDIA_USE.split(tail[lead.end():], maxsplit=1)[0]
        if not _NEUTRAL.fullmatch(possible_subject):
            return (), True
    left = [place for place in places if start <= place.start and place.end <= match.start()]
    if left:
        gap = text[left[-1].end:match.start()]
        if format_chain := _format_chain(gap):
            gap = gap[:format_chain[0]]
        gap = _DIFFERENT_MEDIA.sub('', gap)
        if _AFTER_TARGET.fullmatch(gap) or (
                match.lastgroup == 'photo' and _AFTER_TARGET.fullmatch(_VISUAL_SUBJECT.sub('', gap, count=1))):
            return _targets(text, left), True
        if _PLACE_RELATIVE.match(gap):
            return (), True
    if right and _BEFORE_TARGET.fullmatch(text[match.end():right[0].start]):
        return _targets(text, right), True
    return (), False


def plan_request(message, aliases, *, previous_places=(), previous_photo=False, default_map_place=None):
    """Resolve only explicit public targets or a confirmed deictic reference.

    ``aliases`` maps spellings to canonical place IDs or to ambiguous ID lists.
    The caller applies the public scope policy before acting on a plan.
    """
    text = _FORM_CONTEXT.sub('', _normal(message.strip()))
    text = _QUOTED.sub(lambda match: ' ' * len(match[0]), text)
    signed = tuple(dict.fromkeys(previous_places))
    if previous_photo and _ALTERNATE_VIEW.fullmatch(text.strip()):
        if len(signed) == 1:
            photo = MediaBinding('photo', signed[0], another=True)
            return PublicRequestPlan((), (photo,), None, False, message, False, ())
        return PublicRequestPlan((), (), None, False, message, True, ('photo',))
    all_places = _places(text, aliases)
    places = [place for place in all_places if not (_EXCLUSION.match(text[place.end:])
                                                    or _COMPLETED_VISIT.match(text[place.end:]))]
    known = tuple(dict.fromkeys(place.ids[0] for place in places if len(place.ids) == 1))
    matches = _media(text, all_places)
    negative = _negative_media(text, matches)
    fmt = requested_format(message)
    bindings, unresolved, earlier = [], [], ()
    earlier_index = -2
    earlier_unbound = False
    active = False

    for index, match in enumerate(matches):
        tail = text[match.end():]
        if index in negative or _DISCUSSION.match(tail):
            continue
        start, end = _clause_span(text, match)
        clause_end = end
        if _IMPLICIT_MEDIA.search(match[0]) and not _DIRECT_MEDIA_USE.search(text[start:end]):
            if not (re.fullmatch(_CURRENT_APPEARANCE, match[0]) and any(
                0 <= adjacent < len(matches) and adjacent not in negative
                and matches[adjacent].lastgroup == 'map'
                and start <= matches[adjacent].start() and matches[adjacent].end() <= end
                and _joined(text, matches, max(index, adjacent))
                and _MEDIA_USE.search(text[max(match.end(), matches[adjacent].end()):end])
                for adjacent in (index - 1, index + 1)
            )):
                continue
        discussion = _DISCUSSION_ONLY.search(text[start:end])
        if index:
            start = max(start, matches[index - 1].end())
        if index + 1 < len(matches):
            end = min(end, matches[index + 1].start())
        kind = match.lastgroup
        request_tail = text[match.end():end]
        if (kind == 'photo' and index and earlier_index == index - 1 and matches[index - 1].lastgroup == 'photo'
                and _PHOTO_SOURCE_REPHRASE.fullmatch(text[matches[index - 1].end():match.start()])
                and re.match(r'\s*(?:으로|로)(?=\s|$)', request_tail)):
            continue
        count = _PHOTO_QUANTITY.match(request_tail) if kind == 'photo' else None
        following_request = False
        if index + 1 < len(matches) and index + 1 not in negative and _joined(text, matches, index + 1):
            following = matches[index + 1]
            following_tail = text[following.end():clause_end]
            following_request = (following.end() <= clause_end and not _DISCUSSION.match(following_tail)
                                 and (_BARE.fullmatch(following_tail)
                                      or following.lastgroup == 'photo' and _PHOTO_QUANTITY.match(following_tail)))
        if ((discussion and not _DIRECT_MEDIA_USE.search(request_tail))
                or not (_MEDIA_USE.search(text) or _BARE.fullmatch(request_tail) or count
                        or _MEDIA_COORDINATED_REQUEST.match(request_tail) or following_request)):
            continue
        active = True
        ids, explicit = _local_targets(text, match, places, start, end)
        prefix = text[start:match.start()]
        if not explicit:
            prefix = _FACT_CONNECTOR.split(prefix)[-1]
            if len(known) == 1 and _SHARED_FACT.fullmatch(prefix):
                prefix = ''
        another = bool(_DIFFERENT_MEDIA.search(prefix) or
                       (count and re.match(r'^\s*더', request_tail[count.end():])))
        prefix = _DIFFERENT_MEDIA.sub('', prefix)
        if not fmt and (format_chain := _format_chain(prefix)):
            fmt = format_chain[1]
        joined = earlier_index == index - 1 and _joined(text, matches, index, verbs=True)
        if not explicit and joined:
            ids = earlier
        if kind == 'photo' and match[0].startswith('건물') and _UNFINISHED_REFERENCE.search(prefix):
            # The media synonym consumes this noun in "그 건물 사진".
            prefix += '건물'
        reference = _REFERENCE.search(prefix)
        ref_remainder = _REFERENCE.sub('', prefix) if reference else ''
        if reference and kind == 'photo':
            stripped = _VISUAL_SUBJECT.sub('', ref_remainder, count=1)
            if stripped != ref_remainder:
                ref_remainder = _PHOTO_DEPICTION.sub('', stripped, count=1)
        if reference and _SHARED_FACT.fullmatch(ref_remainder):
            ref_remainder = ''
        if (not explicit and not ids and reference
                and not _EXCLUSION.match(prefix[reference.end():])
                and _NEUTRAL.fullmatch(ref_remainder)):
            antecedents = [place for place in places if place.end <= start + reference.start()]
            if antecedents:
                current = {ident for place in antecedents for ident in place.ids}
                if len(current) == 1:
                    ids = tuple(current)
            elif len(signed) == 1:
                ids = signed
        unbound = bool(not explicit and not reference and _NEUTRAL.fullmatch(prefix)
                       and (not joined or earlier_unbound))
        if not explicit and not ids and _NEUTRAL.fullmatch(prefix) and (not joined or earlier_unbound):
            if len(known) == 1 and all(len(place.ids) == 1 for place in places):
                ids = known
            elif not all_places and not reference:
                if len(signed) == 1:
                    ids = signed
                elif not signed and kind == 'map' and default_map_place:
                    ids = (default_map_place,)
        if not ids:
            unresolved.append(kind)
        earlier, earlier_index, earlier_unbound = ids, index, unbound
        quantity = 1
        if count:
            word = count['count']
            quantity = int(word) if word.isascii() else _KOREAN_QUANTITIES[word]
        bindings.extend(MediaBinding(kind, ident, quantity, another and kind == 'photo') for ident in ids)

    explanation = not active or bool(fmt or _EXPLANATION.search(text))
    return PublicRequestPlan(known, tuple(dict.fromkeys(bindings)), fmt, explanation, message,
                             bool(unresolved), tuple(dict.fromkeys(unresolved)))
