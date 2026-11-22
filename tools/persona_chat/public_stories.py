"""Recognize a story invitation and focus it on one admitted public source."""

from dataclasses import dataclass
import re

from .public_personas import PERSONA_ADDRESS
from .search import terms


@dataclass(frozen=True)
class StoryIntent:
    another: bool = False
    theme: str | None = None
    scope: str | None = None


_THEMES = {
    'life': r'옛(?:날)?(?:마을)?생활|옛날살림|마을살이|주민들의?(?:일상|생활)|생활|일상',
    'heritage': r'문화유산|문화재|문화유적|옛건물',
    'folklore': r'설화|전설|민담',
    'history': r'역사|연혁',
    'old_tale': r'옛날|옛이야기|예전|오래전|오래된',
    'nearby': r'볼거리|둘러볼곳',
}
_THEME = '|'.join(_THEMES.values())
_AREAS = {
    '아산1리': 'asan1ri',
    '영인면아산1리': 'asan1ri',
    '아산리': 'asanri',
    '영인면아산리': 'asanri',
    '영인면': 'youngin',
}
_AREA = r'(?:아산시)?영인면(?:아산1리|아산리)?|아산1리|아산리|(?:이|우리)?(?:마을|동네)|이곳|여기'
_AREA_PREFIX = (rf'(?:(?P<area>{_AREA})(?:의|은|는|에|에서|에있는)?'
                r'(?P<nearby>주변|근처|인근|둘레)?(?:의|에|에서|에있는)?|(?P<only_nearby>이?주변|이?근처|인근))?')
_STORY = r'(?:이야기|얘기|옛이야기|설화|전설|민담|일화|기억)'
_ASK = (r'(?:(?:들려|말해|얘기해|이야기해|설명해|알려|소개해|꺼내|해)'
        r'(?:줘(?:요)?|주(?:세요|시겠어요|실래요|시겠습니까|실수있(?:나요|어요)|면좋겠어요))|'
        r'듣고싶(?:어요|습니다|어)|궁금(?:해요|합니다|해)|부탁(?:해요|합니다|해))')
_STYLE = r'(?:재미있는|재밌는|짧은|흥미로운|특별한|남은|남아있는|한가지|하나)'
_DIFFERENT = r'또?다른|또새로운|또새'
_FRESH = r'새로운|새'
_INVITATION = re.compile(
    _AREA_PREFIX + rf'(?:어떤|무슨|뭐)?(?:(?P<initial_another>{_DIFFERENT})|{_FRESH})?{_STYLE}?'
    rf'(?:{_THEME}(?:의|에관한|에대한)?)?'
    rf'(?:어떤|무슨)?(?:(?P<another>{_DIFFERENT})|{_FRESH})?{_STYLE}?(?P<story>{_STORY})'
    rf'(?:를|을|가|은|는|도)?(?:한가지|하나|한편)?(?P<more>더)?(?:좀|조금)?'
    rf'(?P<ending>{_ASK}|(?:남아)?있(?:나요|어(?:요)?|을까(?:요)?)|없을까(?:요)?|요)?'
)
_ANOTHER = re.compile(rf'(?:그|방금|아까)(?:들려준|한)?{_STORY}(?:는|은|를)?(?:말고|대신)')
_ANOTHER_SHORT = re.compile(rf'(?:(?:한가지|하나|한편)더|또하나)(?:{_ASK}|요)?')
_ADDRESSEE = re.compile(rf'^{PERSONA_ADDRESS}[.,，!\s]+')
_FIRST_VISIT = re.compile(
    rf'^(?:(?:{_AREA})(?:에(?:서)?|은|는)?)?(?:오늘)?처음(?:으로)?'
    r'(?:왔어요|왔는데요?|와봤어요|와봤는데요?|와서|이에요|이라서)(?:그런데)?[.,，!?。！？\n]*'
)
_OLD_LIFE_QUESTION = re.compile(
    _AREA_PREFIX + r'(?:예전|옛날)(?:에는|에|은|엔)?(?:(?:여기|이마을|이동네)(?:에서|에|는)?)?'
    r'(?:사람들은|주민들은|어르신들은)?(?:어떻게살았(?:어요|나요)|어떻게지냈(?:어요|나요)|어땠(?:어요|나요))'
)


def _area(match):
    if match['nearby'] or match['only_nearby']:
        return 'surroundings'
    return _AREAS.get((match['area'] or '').removeprefix('아산시'))


def story_intent(question):
    """Match complete invitations while leaving named and multi-part questions to retrieval."""
    question = _ADDRESSEE.sub('', question.strip())
    question = re.sub(r'[^\S\n]+', '', question).rstrip('.!?。！？')
    question = _FIRST_VISIT.sub('', question)
    if question.startswith(('그리고', '그럼', '그러면')):
        question = re.sub(r'^(?:그리고|그럼|그러면)[,，]?', '', question)
    replaced = _ANOTHER.match(question)
    if replaced:
        question = question[replaced.end():].lstrip(',，')
    if _ANOTHER_SHORT.fullmatch(question):
        return StoryIntent(another=True)
    if living := _OLD_LIFE_QUESTION.fullmatch(question):
        return StoryIntent(another=bool(replaced), theme='life', scope=_area(living))
    if match := _INVITATION.fullmatch(question):
        another = bool(replaced or match['initial_another'] or match['another'] or match['more'])
        if not another and not match['ending']:
            return None
        # Only the frame and story word can supply a theme, never the request ending.
        topic = question[:match.end('story')]
        theme = next((key for key, pattern in _THEMES.items() if re.search(pattern, topic)), None)
        return StoryIntent(another, theme, _area(match))
    return None


_HEARD_OBJECT = r'(?:뭘|뭐(?:를|라고)?|무엇(?:을|이라고)?|(?:어떤|무슨)\s*(?:소리|말|경고)(?:를|이|가)?)'
_HEARD_QUESTION = re.compile(
    rf'{_HEARD_OBJECT}[^.!?。！？]{{0,24}}?\s*들(?:었|려|렸|린|은)|'
    rf'들(?:은|었던|린|렸던)[^.!?。！？]{{0,16}}?{_HEARD_OBJECT}'
)
_HEARD_EVIDENCE = re.compile(r'(?:소리|말|경고)(?:가|를|을)?\s*들(?:었|렸|려|어)')
_APPEARANCE_QUESTION = re.compile(r'(?:어떤|무슨)\s*(?:모양|모습)(?:으로|이|을)?\s*보(?:였|이|인)')
_APPEARANCE_EVIDENCE = re.compile(r'(?:처럼|같이)\s*보(?:였|이|인)|보(?:였|이|인)[^.!?。！？]{0,16}(?:모양|모습)')
_ARRIVAL_QUESTION = re.compile(r'(?:뭐가|무엇이)\s*(?P<returning>돌아\s*)?(?:왔|오[는고]|온)')
_ARRIVAL_EVIDENCE = re.compile(r'[가-힣]+[이가]\s+(?P<returning>돌아\s*)?(?:왔|오[는고]|온)')
_EVENT_TIME = re.compile(
    r'(?:\d+\s*(?:일|시간|분)|하루|이틀|사흘|나흘|닷새|엿새|이레|여드레|아흐레|열흘)'
    r'\s*(?:안에|이내(?:에)?|만에|뒤(?:에)?|후(?:에)?)'
)
_PLACE_NAME_QUESTION = re.compile(r'(?:곳|장소)(?:의)?\s*(?:이름|명칭)|(?P<where>어디(?:에서|서|에))\s+')
_SCENE_PLACE = re.compile(r'(?<![가-힣])([가-힣0-9]+?)(?:에서|에선)(?=\s|[,.!?。！？]|$)')
_SCENE_ACTION = re.compile(
    r'(?<![가-힣])([가-힣]+?)(?:어\s*갔던|어\s*갔|었던|았던|던|다가|었|았)'
    r'(?=[가-힣]{0,5}(?:\s|[,.!?。！？]|$))'
)
_STORY_FRAMING_WORDS = {'설화', '민담', '이야기', '얘기', '대목', '자료', '기록', '거기', '그곳'}


def _place_question_action(question):
    if match := _PLACE_NAME_QUESTION.search(question):
        if match['where']:
            return next(iter(_SCENE_ACTION.findall(question[match.end():])), None)
        actions = _SCENE_ACTION.findall(question[:match.start()])
        return actions[-1] if actions else None
    return None


def oral_detail_kind(question):
    """Identify a request for a scene detail that a reviewed synopsis may contain."""
    if _HEARD_QUESTION.search(question):
        return 'heard'
    if _APPEARANCE_QUESTION.search(question):
        return 'appearance'
    if _ARRIVAL_QUESTION.search(question):
        return 'arrival'
    if _place_question_action(question):
        return 'place'
    return None


def oral_detail_excerpt(question, synopsis, kind):
    """Find a unique source sentence containing the requested scene fact."""
    sentences = re.split(r'(?<=[.!?。！？])\s+', synopsis)
    if kind == 'place':
        action = _place_question_action(question)
        matching = []
        for sentence in sentences:
            for site in _SCENE_PLACE.finditer(sentence):
                scene = _SCENE_ACTION.search(sentence, site.end())
                if scene and scene[1] == action and scene.start() - site.end() <= 8:
                    matching.append(sentence)
                    break
    elif kind == 'heard':
        scene = next(part for part in re.split(r'[.!?。！？]', question) if _HEARD_QUESTION.search(part))
        question_places = set(_SCENE_PLACE.findall(scene)) - _STORY_FRAMING_WORDS
        matching = [sentence for sentence in sentences if _HEARD_EVIDENCE.search(sentence)
                    and question_places <= set(_SCENE_PLACE.findall(sentence))]
    elif kind == 'appearance':
        matching = [sentence for sentence in sentences if _APPEARANCE_EVIDENCE.search(sentence)]
    else:
        scene = next(part for part in re.split(r'[.!?。！？]', question) if _ARRIVAL_QUESTION.search(part))
        timing = {re.sub(r'\s+', '', match[0]) for match in _EVENT_TIME.finditer(scene)}
        returning = _ARRIVAL_QUESTION.search(scene)['returning']
        matching = [sentence for sentence in sentences if any(
            not returning or match['returning'] for match in _ARRIVAL_EVIDENCE.finditer(sentence))
            and timing <= {re.sub(r'\s+', '', match[0]) for match in _EVENT_TIME.finditer(sentence)}]
    if len(matching) == 1:
        return matching[0]
    query = set(terms(question)) - _STORY_FRAMING_WORDS
    scores = [(len(query.intersection(terms(sentence))), sentence) for sentence in matching]
    scores.sort(reverse=True)
    if scores and scores[0][0] > scores[1][0]:
        return scores[0][1]
    return None


_LIFE = {'옛생활', '생활기반', '공동체', '주민자치', '농업', '농사'}
_FOLKLORE = {'옛이야기', '설화', '전설', '민담'}
_ORAL = _FOLKLORE | {'구연'}
_HISTORY = {'지역역사', '근현대', '옛관아', '조선', '고려', '일제강점기', '지역문화', '과거활동'}
_HERITAGE = {'문화유산', '문화재', '문화유적', '향토문화유산'}
_VISIT_DETAILS = {'주소', '위치', '소재지', '관람', '운영시간'}
_NEARBY = {'주변볼거리', '산책', '등산', '나들이'}
_SCOPES = ('asan1ri', 'asanri', 'youngin', 'historical_asan')


def select_story_source(documents, request, *, previous_ids=()):
    """Return one record from a validated PublicCatalog and keep its scope and citation intact.

    For an explicit request for another story, previous_ids must come from the
    server's signed dialogue. The selector doesn't accept conversation text.
    """
    records = {row['id']: row for row in documents}
    previous = records.keys() & set(previous_ids) if request.another else set()
    if request.another and not previous:
        return None
    prior_places = {records[ident]['place'] for ident in previous if records[ident].get('place')}
    if request.scope == 'surroundings':
        scopes = _SCOPES[1:]
    elif request.scope:
        scopes = (request.scope,)
    else:
        scopes = _SCOPES

    candidates = []
    for row in records.values():
        if (row['scope'] not in scopes or row['id'] in previous or row.get('place') in prior_places
                or 'visit_facts' in row or 'population_snapshot' in row):
            continue
        topics = {re.sub(r'\s+', '', topic) for topic in row['topics']}
        sentences = len(re.split(r'[.!?。！？]\s+', row['text']))
        if sentences < 2 or (topics & _VISIT_DETAILS and not topics & (_ORAL | _HISTORY | _LIFE | _NEARBY)):
            continue
        affinity = {
            'life': 2 * ('옛생활' in topics) + len(topics & _LIFE),
            'heritage': len(topics & _HERITAGE),
            'folklore': len(topics & _FOLKLORE),
            'history': len(topics & _HISTORY),
            'old_tale': 2 * len(topics & _ORAL) + len(topics & _HISTORY),
            'nearby': len(topics & _NEARBY),
        }
        if request.theme:
            score = affinity[request.theme]
            if not score:
                continue
        else:
            score = len(topics & (_LIFE | _ORAL | _HISTORY | _HERITAGE | _NEARBY))
            if not score:
                continue
        scope_rank = scopes.index(row['scope'])
        detail = min(sentences, 3)
        # A specific theme can make one nearby record relevant to an otherwise broad invitation.
        priority = (-score, scope_rank, -detail) if request.theme else (scope_rank, -detail, -score)
        candidates.append((priority, row['id']))

    return records[min(candidates)[-1]] if candidates else None
