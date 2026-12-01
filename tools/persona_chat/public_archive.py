"""Consent-scoped interview evidence and project photography for the village guide."""

from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from html import escape
from itertools import zip_longest
import json
from pathlib import Path
import re
import unicodedata

from .openai_generation import _unique
from .public_question_model import PLANNED_SEARCH_TERMS, SEMANTIC_SEARCH_FALLBACK
from .search import rank, terms


APPROVAL = 'owner_attested_signed_resident_consent'
EVIDENCE_ID = re.compile(r'RCP-A-[a-f0-9]{16,32}')
PHOTO_ID = re.compile(r'RCP-P-[a-f0-9]{16}')
PHOTO_NAME = re.compile(r'rcp-[a-f0-9]{16}\.jpg')
SHA256 = re.compile(r'[a-f0-9]{64}')
TIME_SPAN = re.compile(r'\d{2}:[0-5]\d:[0-5]\d[–-]\d{2}:[0-5]\d:[0-5]\d')
DIRECT_IDENTIFIER = re.compile(
    r'(?<!\d)(?:01[016789]|0[2-6]\d?)\s*[-. ]\s*\d{3,4}\s*[-. ]\s*\d{4}(?!\d)|'
    r'(?<!\d)\d{6}\s*[- ]\s*[1-4]\d{6}(?!\d)|[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}'
)
INTERVIEW_REQUEST = re.compile(
    r'인터뷰|구술|증언|채록|육성|어르신(?:들)?(?:이|은|의|한테)|'
    r'주민(?:들)?(?:이|은|는|의|께서|한테)\s*[^.!?。！？]{0,48}(?:기억|말한|말했|말씀|전한|이야기|얘기|회상|추억|들려|들었|느낀|비유|빗대)|'
    r'(?:주민|어르신)(?:들)?(?:이|은|는|께서)[^.!?。！？]{0,55}다는\s*(?:대목|발췌)|'
    r'(?:주민|어르신)(?:들)?(?:이|은|는|께서)[^.!?。！？]{0,25}(?:뭐|무엇)라고\s*(?:불렀|불러|부르|칭했)|'
    r'주민\s*(?:기억|회상|추억|이야기|말로)|(?:마을|동네)의?\s*(?:옛\s*)?추억|'
    r'(?:동네|마을)\s*(?:어른|어르신)(?:들)?(?:이|은|는|의|한테(?:서)?)|'
    r'(?:어른|어르신|주민|분)(?:들)?(?:의|이|은|는)?\s*기억(?:에(?:는)?|으로는)|'
    r'(?:어르신|동네|마을|옛날|예전)[^.!?。！？]{0,65}기억하(?:세요|시나요|나요)|'
    r'(?:주민|어른|어르신)(?:들)?(?:의)?\s*(?:옛날|옛|예전)\s*'
    r'(?:이야기|얘기|말)(?:에서는|에선|에서|로는|속에서)|'
    r'(?:주민|어른|어르신)(?:들)?(?:이|은|는|께서)[^.!?。！？]{0,45}(?:라고|다고)\s*(?:한|말한)\s*(?:대목|발췌)|'
    r'(?:주민|어른|어르신|구술자)(?:들)?(?:이|은|는|께서)[^.!?。！？]{0,55}'
    r'(?:라고|다고)\s*(?:했|말했|하셨|말씀하셨)(?:죠|나요|어요|습니까|는지|대요)|'
    r'(?:동네|마을)(?:에서(?:는)?|에선)[^.!?。！？]{0,45}(?:기억|했대|였대|말했|들었|뭐라고|비유|빗대|이야기|얘기)|'
    r'(?:얘기|이야기)에\s*(?:나온|나오는)[^.!?。！？]{0,45}(?:했대|였대|었대|전해|기억)|'
    r'(?:얘기|이야기)를?\s*할\s*때[^.!?。！？]{0,35}(?:떠올렸다는|기억했다는|라고\s*했다는)|'
    r'(?:예전|옛날|그때)[^.!?。！？]{0,42}(?:모습|풍경)[^.!?。！？]{0,12}(?:이었다고|였다고|이었다고\s*해)|'
    r'(?:예전|옛날|한때)[^.!?。！？]{0,38}(?:곳|데)(?:이었다고|이었대|였다고|였대)|'
    r'(?:소풍|나들이|견학)[^.!?。！？]{0,30}(?:갔대|갔다고)|'
    r'(?:만들|지을|짓기)[^.!?。！？]{0,18}(?:자리|터|부지)[^.!?。！？]{0,22}(?:했다고|했대|됐대)|'
    r'(?:동네|마을|여기)\s*(?:분|사람)(?:들)?(?:이|은|의|한테)(?:서)?\s*.{0,18}'
    r'(?:한\s*말|한\s*일|했던\s*일|얘기|이야기|기억|뭐래|뭐라고|말씀|들었)|'
    r'(?:다닌|살던|살았던|일하던|일했던)\s*(?:분|사람)(?:들)?(?:이|은|의)?\s*(?:얘기|이야기|기억|추억)|'
    r'(?:다니던|다니셨던|겪은|겪으신)\s*(?:분|사람)(?:들)?(?:이|은|는|의|한테(?:서)?)?'
    r'[^.!?。！？]{0,18}(?:얘기|이야기|기억|추억|들었|들은)|'
    r'(?:다니던|다녔던|살던|일하던|놀던)\s*(?:때\s*)?(?:의\s*)?(?:기억|추억)|'
    r'(?:다니던|다녔던|살던|일하던|놀던)\s*(?:때|시절)'
    r'[^.!?。！？]{0,15}(?:떠올린|회상한|기억하는)\s*(?:일|일화|장면|이야기|얘기)|'
    r'기억(?:하는|하시는|해\s*주는|해\s*주시는)\s*(?:분|사람)(?:들)?(?:이|은)?\s*있|'
    r'(?:관련|얽힌|남은)\s*(?:주민\s*)?(?:일화|이야기|기억)|'
    r'(?:예전|옛날|그때)\s*.{0,22}(?:마을|동네)\s*.{0,14}(?:살|놀|지냈|살림)'
)
PROJECT_PHOTO = re.compile(r'우리\s*(?:아카이브|기록집|기록팀)|인터뷰\s*(?:현장|당시|때|사진)|기록팀|기억이음|직접\s*찍')
_INTERVIEW_EXCLUSION = re.compile(
    r'(?:인터뷰|구술|채록|증언)(?:\s*(?:자료|기록|내용|인용))?'
    r'\s*(?:은|는|을|를)?\s*(?:말고|빼고|제외|없이)'
)
_ATTENDANCE_MEMORY = re.compile(r'(?:다니던|다녔던|다닐\s*때)\s*(?:의\s*)?(?:기억|추억)')
_PLACE_LABEL = re.compile(r'(?<![가-힣])([가-힣]{2,14}(?:회관|관아|장터|청|소|당))'
                          r'(?=이(?:라고|에요|야)|이라|을|를|$|\s|[.!?])')
_PUBLIC_ROLE = re.compile(r'(?<![가-힣])([가-힣]{2,6})(?:이|가|은|는)\s+'
                          r'([가-힣]{2,8}\s+(?:현감|군수|면장|이장|수령)|현감|군수|면장|이장|총무|교장)'
                          r'(?=$|\s|[.,!?]|이었|이었다|으로)')
_PREP_MEETING = re.compile(r'회의(?:를?\s*)?(?:해\s*가면서|하면서)[^.!?]{0,25}준비')
_PREP_LAND = re.compile(r'(?:땅|부지)(?:도|을|를)?\s*사(?:고|서|들여|들였)')
_ACTUAL_ACTIVITY = re.compile(r'(?<![가-힣])(교육|훈련|공부|행사|모임)(?:도|을|를)?\s*(?:하고|했|열었|열고)')
_PAVED = re.compile(r'((?:보[도드]\s*)?블[럭록]|자갈|벽돌)(?:을|를)?\s*깔아\s*(?:놓|둔)')
_OUTING = re.compile(r'소풍|나들이|견학')
_OUTING_DESTINATION = re.compile(
    r'(?:소풍|나들이|견학)[^.!?。！？]{0,20}?'
    r'((?:[가-힣]{2,12}산\s+)?(?:비행기\s+)?(?:비행기?장)|'
    r'[가-힣]{2,14}\s*(?:공원|계곡|운동장|박물관|전망대|광장))'
)
_OUTING_DIRECTION = re.compile(r'(?:거기로|그리로|그쪽으로)[^.!?。！？]{0,16}(?:소풍|나들이|견학)[^.!?。！？]{0,12}가')
_OUTING_DESTINATION_ASK = re.compile(r'어디|(?:어떤|어느|무슨)\s*(?:산|곳|자리|장소|데)|어느\s*쪽|목적지')
_OUTING_TRANSPORT_ASK = re.compile(
    r'(?:뭘|뭐를|무엇을|어떤\s*(?:차|운반\s*수단)|무슨\s*(?:차|수레))\s*타|'
    r'(?:뭘|무엇|어떤\s*(?:차|수레|운반\s*수단))(?:에|으로|로)\s*(?:실|싣|나르)'
)
_DESTINATION_VERB = re.compile(r'\s*(?:으로|로|에)\s*(?:갔|가곤|다녔|찾아갔)')
_CARRY_TO_SELL = re.compile(r'(경운기|손수레|수레|달구지)(?:에다|에)\s*(물건|먹을\s*것|음식|과일)을?\s*'
                            r'(?:싣고|실어)[^.!?。！？]{0,12}(?:장사를?|팔러)')
_SELL_TO_CHILDREN = re.compile(r'(?:아이들|애들|학생들)(?:에게|한테)[^.!?。！？]{0,12}(?:장사를?|팔았)')
_FORMER_OFFICE = re.compile(r'((?:[가-힣]{2,8}현\s+)?(?:관아|군청|면사무소))(?:였|이었다|자리(?:야|였))')
_EDUCATION_ANALOGY = re.compile(r'(조선\s*시대)[^.!?。！？]{0,12}(초등\s*학교)(?:여|야|였)')
_EDUCATION_EVIDENCE = re.compile(r'초등\s*학교\s*교육을?\s*(?:받|했)')
_EDUCATION_ANALOGY_ASK = re.compile(r'비유|빗댔|빗대|견줬|(?:학교|학당|공부방)(?:와|과)\s*같')
_EDUCATION_COMPARISON = re.compile(
    r'(?:조선\s*시대|그\s*시절|옛날|예전|당시)[^.!?。！？]{0,12}'
    r'(초등\s*학교|국민\s*학교|중\s*학교|고등\s*학교|대학교|서당|공부방)(?:여|야|였|이었|라고|이라고)'
)
_EDUCATION_LIST_ASK = re.compile(
    r'(?:교육기관|향교|서원|서당|학교|학당)[^.!?。！？]{0,26}(?:이름|명칭|나열|어디|어디에)'
)
_NAMED_EDUCATION_VENUE = re.compile(r'(?<![가-힣])[가-힣]{2,12}(?:향교|서원|서당|학당|초등학교|중학교|고등학교)')
_NAMED_HYANGGYO = re.compile(r'(?<![가-힣])[가-힣]{2,10}향교')
_YEAR_QUESTION = re.compile(r'어느\s*해|몇\s*년|연도|지은\s*해|건립|해라고|언제')
_FOUNDING_TIME = re.compile(r'(?:맨\s*)?처음(?:에)?\s*(?:지은|지어진|세운|세워진|세웠던)\s*(?:시기|때|해|건)')
_EXCLUDED_DATE = re.compile(
    r'(?:이전|옮긴|건립|처음\s*지은|지정|완공|준비)\s*(?:날짜|연도|시기|해)?(?:은|는|를|도)?\s*'
    r'(?:말고|빼고|제외(?:하고)?)'
)
_MULTIPLE_YEARS = re.compile(r'어떤\s*연도들|연도들이|몇몇\s*연도')
_RECORDED_YEAR = re.compile(r'(?<!\d)[12]\d{3}\s*년')
_CONSTRUCTION = re.compile(r'건립|지었|지[어은](?:졌|진)?|세우|세워|세운|세웠|창건|설립|개교')
_PROJECT_TIMELINE = re.compile(r'(?:들어선|들어설)\s*터|(?:어떤|어느)\s*연도들|연도들이')
_FORMATION_STORY = re.compile(r'어떻게\s*.{0,8}(?:생기게|생겨난|만들)|어쩌다\s*.{0,8}(?:생겼|만들)|만들기까지')
_ORIGIN_STORY = re.compile(r'왜[^.!?。！？]{0,16}(?:만들|생기|생겼)')
_RELOCATION = re.compile(r'옮(?:겨|긴|겼|기|길)|이전\s*(?:하|했|한|되|된|연도|시기|날짜)')
_ENTRANCE_TERM = r'출입구|입구|정문|현관|대문|앞문|(?<![가-힣])문\s*앞'
_ENTRANCE = re.compile(_ENTRANCE_TERM)
_DEATH = re.compile(r'순직|전사|사망|별세|타계|암살|피살|목숨을\s*잃|세상을\s*떠|돌아가[셨시신]|돌아갔|죽[었은]')
_DEATH_CAUSE = re.compile(r'순직|전사|암살|피살')
_APPEARANCE = re.compile(
    rf'외관|겉모습|생김새|모양|(?:{_ENTRANCE_TERM}|지붕|벽|창문|계단|간판|기둥)'
    r'[^.!?。！？]{0,18}(?:어떻게\s*생|생겼|어떤\s*모습|(?:뭐|무엇|어떤\s*게)(?:가|이)?\s*있)'
)
_PREPARATION = re.compile(r'준비|추진')
_PREPARATION_START = re.compile(r'(?<!\d)([12]\d{3})\s*년(?:도)?\s*부터\s*(?:준비|추진)')
_COMPLETION = re.compile(r'완공|공사\s*(?:를\s*)?마무리|다\s*지(?:었|은|어진|어졌)')
_OPENING = re.compile(r'개관|개장|개소|문을\s*열')
_SELECTION = re.compile(r'사업\s*(?:에\s*)?(?:선정|뽑)')
_MEETING = re.compile(r'회의')
_REPAIR = re.compile(r'수리|보수|복원')
_YEAR_EVENTS = (
    ('relocation', _RELOCATION), ('selection', _SELECTION), ('completion', _COMPLETION), ('opening', _OPENING),
    ('repair', _REPAIR), ('preparation', _PREPARATION), ('meeting', _MEETING), ('founding', _CONSTRUCTION),
)
_SENTENCE_BOUNDARY = re.compile(r'[!?。！？;；\n]|(?<!\d)\.(?!\d)')
_DIGITS = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
_DIGIT_AMOUNT = re.compile(rf'(?<!\d){_DIGITS}')
_GROUPED_AMOUNT = re.compile(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?')
_TENS = {syllable: i * 10 for i, syllable in enumerate('영일이삼사오육칠팔구')}
_TENS['륙'] = _TENS['육']
_TENS_SYLLABLE = r'[일이삼사오육륙칠팔구]'
_QUANTITY_UNIT = (r'제곱\s*미터|킬로미터|센티미터|미터|km|cm|㎡|m²|m2|개월|학급|학년|가구|세대|개소|'
                  r'사람|시간|명|분|반|원|살|세|년|월|일|차례|번|개|층|채|동|평|m')
_QUANTITY = re.compile(
    rf'(?<![\d.])(?:(?:(?P<first>{_DIGITS})\s*(?P<separator>[,~∼–—-]|에서)\s*)?'
    rf'(?P<last>{_DIGITS})(?:\s*(?P<scale>[천만억])(?=\s*원))?|'
    rf'(?<![가-힣])(?P<tens_first>{_TENS_SYLLABLE})?(?P<tens_last>{_TENS_SYLLABLE})십)\s*'
    rf'(?P<unit>{_QUANTITY_UNIT})'
    r'(?![A-Za-z\d]|래|역|드시)'
)
_UNIT_NAMES = {'사람': '명', '학급': '반', '킬로미터': 'km', '센티미터': 'cm', '미터': 'm',
               '제곱미터': '㎡', 'm²': '㎡', 'm2': '㎡'}
_COUNT_QUESTION = re.compile(
    rf'몇\s*(?P<unit>{_QUANTITY_UNIT})(?=$|\s|[,.!?]|(?:이|에|를|을|까|인|으|쯤|가량|정도))'
)
_SCALE = {None: 1, '천': 1_000, '만': 10_000, '억': 100_000_000}
_PER_NOUN = r'학급|반|사람|인원|학생|가구|세대|집|팀|시간|일|년|명'
_PER_UNIT = re.compile(
    rf'(?:(?:한|1)\s*(?:개\s*)?(?P<single>{_PER_NOUN})\s*에|'
    rf'(?:각\s*)?(?P<each>{_PER_NOUN})\s*(?:당|마다|별로)|(?P<daily>하루)\s*에|'
    r'(?P<total>총|모두|통틀어|전체\s*인원(?:이|은)?)\s*$)'
)
_APPROX_BEFORE = re.compile(r'(?:약|대략|한|거의|대충)\s*$')
_APPROX_AFTER = re.compile(r'^\s*(?:정도|쯤|가량|남짓|여|안팎|내외|무렵)')
_BOUNDED_BEFORE = re.compile(r'(?:최대|최소|적어도|많아야)\s*$')
_BOUNDED_AFTER = re.compile(r'^\s*(?:이상|이하|미만|초과|넘게)')
_BOUNDS = {'최대': '이하', '많아야': '이하', '최소': '이상', '적어도': '이상', '넘게': '초과'}
_ASKS_QUANTITY_SCOPE = re.compile(
    rf'(?:(?:한|1)\s*(?:개\s*)?(?:{_PER_NOUN})\s*(?:의|에)?\s*'
    r'(?:인원|사람\s*수|학생\s*수|명수|기준|인가|이야|이었)|'
    rf'(?:{_PER_NOUN})\s*(?:당|마다|별로)|전교생|전체\s*인원|통틀어서|다\s*합쳐)'
)
_AREA_BASIS = re.compile(r'연면적|바닥\s*면적|건축\s*면적|대지\s*면적|전용\s*면적|실측')
_QUANTITY_REFERENCE = re.compile(
    r'단위|무엇을?\s*(?:뜻|가리|나타내)|뭘\s*(?:뜻|가리|나타내)|(?:어떤|무슨)\s*(?:수치|숫자|규모|넓이|면적)|'
    r'(?:뭐|무엇)(?:의|에\s*대한)\s*(?:수치|숫자|규모|넓이|면적|크기)|'
    r'(?:땅|부지|건물|시설)\s*(?:의\s*)?(?:넓이|면적|크기|규모)|'
    r'(?:넓이|면적|크기|규모)(?:였|이었|인가|이에|이야)|(?:공사|건축)\s*규모|'
    r'(?:숫자|수치)[^.!?。！？]{0,45}(?:뜻|가리|나타내|말한)|(?:넓이|면적|규모)(?:을|를)?\s*말한'
)
_AREA_VALUE_QUESTION = re.compile(
    r'몇\s*(?:평|제곱\s*미터|㎡|m²)(?=\s|[가-힣,.!?]|$)|'
    r'(?:평수|넓이|면적)(?:이|가|은|는)?\s*얼마'
)
_ACTUAL_AREA = re.compile(
    r'(?<![가-힣])[일이삼사오육칠팔구십백천만억\d,.]+\s*(?:평|제곱\s*미터|㎡|m²)'
)
_ASKS_ACTUAL_AMOUNT = re.compile(
    r'(?:실제(?:로)?|정확히|원래)\s*[^.!?。！？]{0,25}(?:수치|숫자|얼마|몇)'
    r'|(?:말한|기록한|나온)\s*(?:실제\s*)?(?:수치|숫자)'
)
_BUILDING_SCALE_QUESTION = re.compile(r'건물|시설|건축|지었|지은|짓|세운|세웠|올렸')
_LAND_SCALE_QUESTION = re.compile(r'(?:부지|대지|땅)(?:의|이|가|은|는)?\s*(?:(?:평수|넓이|면적)(?:이|가|은|는)?\s*)?(?:몇|얼마)')
_PRICE_VALUE_QUESTION = re.compile(
    r'얼마\s*짜리\s*(?P<suffix>[가-힣]{1,16}?)(?=(?:이었|였|이라|야|인지|인가)|\s|[,.!?]|$)|'
    r'(?<![가-힣])(?P<subject>[가-힣]{1,16}?)(?:의?\s+(?:가격|값))?(?:은|는|이|가)\s+'
    r'얼마(?:였|이었|래|라고|였더|였는|예)|'
    r'(?<![가-힣])(?P<reported_item>[가-힣]{1,16}?)(?:을|를|은|는|이|가)\s+'
    r'(?:(?:주민|어른|어르신|구술자)(?:들)?(?:은|는|이|께서)\s+)?얼마\s*짜리(?:였|이었|이?라고|랬|인가)'
)
_PRICE_FRAGMENT = re.compile(r'^(?:그런|그거|그게|그건|그것이)\s*$')
_PRICE_REFERENCE = re.compile(r'^(?:(?:그러면|그럼|그리고)\s+)?그(?:때|날)?\s+')
_REFERENCED_QUANTITY = re.compile(r'그\s*(?:수치|숫자|수는|규모|넓이|면적|평수|크기|단위)|그(?:게|건|건가)\s*')
_MEASURED_OBJECT = re.compile(r'(?<![가-힣])(?P<name>[가-힣A-Za-z0-9]{2,24}?)(?:을|를)\s+(?:(?:약|대략|한|거의|대충)\s*)?$')
_MEASURED_ACTION = re.compile(
    r'^\s*(?:(?:정도|쯤|가량|남짓|여|안팎|내외|이상|이하|미만|초과|넘게)\s*)?'
    r'(?:을|를|으로|로)?\s*(?:(?P<built>짓고|지었|지은|지어서)|(?P<erected>세웠|세운|세워서)|'
    r'(?P<made>만들었|만들고|만들어서)|(?P<extended>넓혔|늘렸))'
)
_PLANNED_MEASUREMENT = re.compile(r'지을\s*(?:계획|예정)|(?:짓고|만들고|세우고)\s*싶|(?:지으|만들|세우)려고')
_NAMING_QUESTION = re.compile(
    r'(?:이름|명칭|별명|호칭)(?:을|를|이|가|은|는)?\s*(?:뭐|무엇|뭔가|알려|듣고|아시|궁금)|'
    r'(?:뭐|무엇)라고\s*(?:불렀|불러|부르|칭했|칭해)|'
    r'(?:어떤|무슨)\s*(?:이름|명칭|별명|호칭)|(?:불리던|불렀던)\s*(?:이름|명칭|별명|호칭)'
)
_NAME_VALUE = r'[가-힣A-Za-z0-9]{2,16}?(?:[ \t]+[가-힣A-Za-z0-9]{2,16}?){0,3}?'
_EXPLICIT_NAME = re.compile(
    rf'(?:이름|명칭|별명|호칭)(?:은|는|이|가|을|를)\s+(?P<name>{_NAME_VALUE})\s*'
    r'(?:이라고|라고|이었|이야|였|이다|입니다|으로\s*불|로\s*불)(?=\s|[가-힣,.!?。！？]|$)'
)
_QUOTED_NAME = re.compile(
    r'[‘“\'\"](?P<name>[가-힣A-Za-z0-9][가-힣A-Za-z0-9 \t-]{0,40})[’”\'\"]\s*'
    r'(?:이라?고|라고|으로\s*불|로\s*불)(?=\s|[가-힣,.!?。！？]|$)'
)
_LABEL_NOUN = (r'캠프|야영회|축제|잔치|한마당|대회|행사|모임|장터|시장|학교|회관|공원|'
               r'박물관|도서관|향교|계곡|고개|골짜기|나루|포구|마을|동네')
_FRAGMENT_NAME = re.compile(
    rf'(?<![가-힣A-Za-z0-9])(?P<name>[가-힣A-Za-z0-9]{{2,16}}\s*(?:{_LABEL_NOUN}))\s*'
    r'(?:이라고|라고)(?=\s|[,.!?。！？]|$)'
)
_NAME_QUERY_NOISE = {'이름', '명칭', '별명', '호칭', '뭐였죠', '불렀대요', '불렀나요', '나온', '근처'}
_NAMED_VENUE = re.compile(
    r'(?<![가-힣])([가-힣]{2,}(?:종탑|향교|학교|교회|성당|박물관|도서관|경로당|회관|공원|방앗간))'
    r'(?=에서|으로|에는|은|는|의|가|를|에|\s|[,.?!]|$)'
)
_QUERY_NOISE = {
    '공개', '구술', '기록', '기억에', '기억에는', '기억으로는', '기억하세요', '기억하시나요',
    '동네', '들려주세요', '말했대요', '뭐라고', '분들', '어른들', '어르신들', '옛날',
    '인터뷰', '주민', '주민들', '출처', '했어요', '해요', '같이',
}
_QUERY_EXPANSIONS = (
    (re.compile(r'식사|밥\s*먹|먹고\s*나|상차림'), '식사 대접 밥'),
    (re.compile(r'가져(?:오|왔|가|갔)|운반|나르|나른|싣고|실어'), '싣고 실어 운반'),
    (re.compile(r'(?:둘러싸|둘러싼|빙\s*둘|두른|닮았|닮은)'), '둘러 빙 둘러싸인 모양 모냥 형태 지형'),
    (re.compile(r'팔(?:았|러|\s*물건)|장사|판매'), '장사 판매 팔'),
    (re.compile(r'장터|장날|오일장|시장'), '장터 시장 장날'),
    (re.compile(r'역할|기능|구실'), '역할 기능 구실'),
    (re.compile(r'야영|캠핑|캠프'), '야영 캠핑 캠프'),
    (re.compile(r'계곡|골짜기'), '계곡 골짜기'),
)
_SEQUENCE_QUERY = re.compile(
    r'(?:먹고|끝나고|마치고|하고\s*나|한\s*(?:뒤|다음)|후에|앞뒤|이어(?:서|지)|그때|그날)'
)
_MARKET = re.compile(r'장터|장날|오일장|시장|(?<![가-힣])([가-힣]{2,9}장)(?=이|은|가|의|에|을|\s|$)')
_MARKET_DAYS = re.compile(r'며칠|몇\s*일|장날|날짜|끝자리')
_MARKET_CONTEXT = re.compile(r'장터|오일장|시장')
_DISAPPEARED = r'(?:없어(?:졌|진|지던)|사라(?:졌|진|지던)|폐장(?:했|한|됐))'
_DISAPPEARANCE = re.compile(_DISAPPEARED)
_ESTIMATED_END = re.compile(
    rf'(?<!\d)(?P<start>[12]\d{{3}}|\d{{2}})\s*년\s*(?:부터|에서|[~–-])\s*'
    rf'(?P<end>[12]\d{{3}}|\d{{2}})\s*년\s*(?:그때\s*)?(?:쯤|무렵|경)\s*{_DISAPPEARED}'
)
_CALENDAR_DAY = re.compile(r'(?<!\d)\d{1,2}\s*일(?![가-힣0-9])')
_OTHER_VENUE_NAMES = re.compile(r'(?:다른|나머지|또\s*어느)[^.!?]{0,20}(향교|학교|박물관|도서관|회관)')
_GENERIC_VENUES = {'초등학교', '중학교', '고등학교', '대학교', '마을회관'}
_VILLAGE_RECORD = re.compile(r'^(?P<village>[가-힣]+\d*리)\s+구술\s+기록(?:\s*[·-]|\s*$)')
_LANDMARK_REFERENCE = r'(?:의|에\s*있는)?\s+(?P<landmark>[가-힣0-9]{2,16})\s+(?:옆|곁|근처|인근|부근|주변|앞|뒤|아래|위쪽|안쪽)'
_LOCAL_ACTIVITY_QUESTION = re.compile(
    r'(?:뭘|뭐를|무얼|무엇을|(?:무슨|어떤)\s*(?:일|활동)(?:을|를)?)\s*'
    r'(?:해\s*봤|해\s*본|했|하는|하고|하던|하곤)|(?:했던|해\s*본)\s*활동'
)
_OUTDOOR_NOUN = r'캠핑|캠프|야영|등산|산행|물놀이|낚시'
_OUTDOOR_TERM = re.compile(rf'(?:{_OUTDOOR_NOUN})')
_OUTDOOR_ACTION = re.compile(
    rf'(?P<activity>{_OUTDOOR_NOUN})(?:을|를|에|도)?\s*'
    r'(?:(?:몇|한|두|세|여러)\s*번\s*|자주\s*)?'
    r'(?:(?P<visit>왔었|왔|갔었|갔|다녔)|했|하고|하곤|해\s*봤)'
)
_YOUTH = re.compile(r'젊(?:었을\s*때|을\s*때|어서|은\s*시절)|어렸을\s*때|어릴\s*때')
_FIRST_PERSON = re.compile(r'(?<![가-힣])(?:나도|나는|내가|저도|저는|제가|난)(?=\s)')

_WAY = r'골목길|골목|도로|거리|통로|길'
_FUNCTION = r'역할|기능|구실|쓰임'
_WAY_QUESTION = re.compile(rf'(?<![가-힣])(?:{_WAY})(?:은|는|이|가|의|이었던|을|를)?(?=\s|[,.?!]|$)')
_FUNCTION_QUESTION = re.compile(rf'{_FUNCTION}|어떻게\s*쓰였|뭐(?:였|였던)|무슨\s*곳')
_WAY_SUBJECT = rf'(?<![가-힣])(?:[이그저]\s+)?(?P<way>{_WAY})(?:은|는|이|가)\s+(?:다\s+)?'
_WAY_FUNCTION = re.compile(
    rf'{_WAY_SUBJECT}(?P<use>[가-힣]{{2,12}})\s*(?:역할|기능|구실)(?:을|를|도)?\s*했'
)
_WAY_IDENTITY = re.compile(rf'{_WAY_SUBJECT}(?P<use>[가-힣]{{2,12}}?)(?:이다|이었다|이었|였다|였)')
_HISTORIC_TIME = re.compile(r'옛날|예전|전에는|당시|한때')
_TRANSPORT_QUESTION = re.compile(
    r'(?:뭘|뭐를|무얼|무엇을|어떤\s*(?:차|탈것|수단)|무슨\s*(?:차|탈것|수단))\s*'
    r'(?:타고|타서|타|써서|이용|에\s*(?:싣|실))|'
    r'(?:어떤|무슨)\s*(?:운반|이동|교통)\s*수단|'
    r'(?:짐|물건|음식|먹을거리)[^.!?。！？]{0,15}어떻게\s*(?:가져|옮기|옮겼|나르|날랐|싣|실어)'
)
_GAME_QUESTION = re.compile(
    r'(?:무슨|어떤|어느)\s*(?:놀이|게임)|(?:놀이|게임)(?:은|는|를|로)\s*(?:뭘|무얼|무엇을)'
)
_GAME = (r'윷놀이|고스톱|제기차기|팽이치기|널뛰기|씨름|줄다리기|투호|공기\s*놀이|'
         r'숨바꼭질|땅따먹기|카드\s*놀이|구슬치기|공놀이|연날리기')
_GAME_ACTION = re.compile(
    rf'(?P<game>{_GAME})(?:을|를|도)?\s*'
    r'(?:했|하곤|하고|하는|치고|쳤|치곤|던졌|뛰었|당겼)'
)
_PARTICIPATION = r'(?:참(?:가|여)(?:할\s*때|하려|하던)|할래면|하려면|할\s*때|할려면|했던\s*날)'
_GAME_ENTRY = re.compile(rf'(?<![가-힣])(?P<game>{_GAME})(?:에|을|를)?\s*{_PARTICIPATION}')
_GAME_TOPIC = re.compile(
    rf'(?<![가-힣])(?P<game>{_GAME})(?:(?:의|에\s*관한)?\s*(?:이야기|얘기)|'
    r'(?:이|가|은|는|도)?\s*(?:궁금|알고\s*싶|물어\s*볼))'
)
_PARTICIPATION_REQUEST = re.compile(r'참(?:가|여)(?:할\s*때|하려|하던)')
_PURCHASE_QUESTION = re.compile(
    r'(?:뭘|뭐를?|무얼|무엇을?|어떤\s*(?:것|물건)(?:을)?)\s*(?:미리\s*)?(?:사야|구입해야|구매해야)'
)
_CONTEST_GAME = re.compile(rf'(?<![가-힣])(?:{_GAME})')
_CONTEST_PRIZE = re.compile(r'경품|상품|시상품|상으로')
_ENTRY_COST = re.compile(r'(?:가격|값|비용|금액)(?:이|은|으로)?\s*얼마|(?:몇|얼마)\s*원')
_PRIZE_GRANT = re.compile(
    r'(?<![가-힣])(?P<organizer>[가-힣]{2,18}?)(?:에서|가)\s+'
    r'(?P<prize>[가-힣]{1,12}?)(?:을|를)\s*걸(?:었|어)'
)
_CONTINUE_ENTRY = re.compile(r'^(?:이게|그게|그\s*(?:때|놀이|경기))\s*')
_ENTRY_PRICE_SUFFIX = re.compile(r'\s*짜리')
_PAST_PURCHASE = re.compile(r'(?:사야|구입해야|구매해야)\s*(?:했|됐|되었|했었)')
_PURCHASE_REQUIREMENT = re.compile(
    r'(?<![가-힣])(?P<item>[가-힣]{1,12})(?:을|를)\s*'
    r'(?:미리\s*)?(?:사야|구입해야|구매해야)\s*(?:했|되|됐|만\s*했|돼|한다)'
)
_SEQUENCE_POSITION = re.compile(r'마지막|첫\s*번째|맨\s*처음|두\s*번째|이어서\s*뭐')
_LAST_WORD = r'(?:마지막|맨\s*끝|끝무렵)'
_LAST_QUESTION = re.compile(
    rf'{_LAST_WORD}[^.!?。！？]{{0,12}}(?:뭐|뭘|무엇|어떤)[^.!?。！？]{{0,15}}(?:했|하(?:며|고|는)|놀|썼|쓰)'
)
_LAST_MENTION = re.compile(
    rf'{_LAST_WORD}(?:에(?:는)?|엔|으로)?\s+(?P<topic>[가-힣]{{2,12}}(?:\s+[가-힣]{{2,12}}){{0,2}}?)'
    r'(?:에다가|에다|으로|에|로|을|를)(?=\s|[,.!?。！？]|$)'
)
_SITING_QUESTION = re.compile(
    r'(?:어디(?:에|에서)?|어느\s*(?:곳|자리|동네))[^.!?。！？]{0,12}(?:만들|지었|세웠|열었|조성)'
)
_LAND_PREPARATION_QUESTION = re.compile(
    r'(?:부지|대지|건물\s*터|지을\s*터|짓는\s*자리|땅)[^.!?。！？]{0,25}'
    r'(?:어떻게|마련|구했|확보|사들였|매입)'
)
_SITING_EVIDENCE = re.compile(
    r'(?P<site>새로운\s+[가-힣]{2,10}?|새\s+[가-힣]{2,10}?)(?:를|을)?\s*'
    r'(?:형성해서|조성해서|개발해서|만들어서|에다가|에)\s*'
    r'(?P<venue>[가-힣]{2,12}?)(?:를|을)?\s+(?:만들|만든|세웠|세운|지었|지은|열었|조성)'
)
_FOOD_QUESTION = re.compile(
    r'(?:뭘|뭐를|무얼|무엇을)\s*(?:먹|드[셨시])|(?:무슨|어떤)\s*(?:음식|곡식|먹을거리)'
)
_FOOD_SCOPE_QUESTION = re.compile(r'(?:음식|먹을거리|끼니|쌀|곡식|밥)[^.!?。！？]{0,10}만\s*(?:먹|드)')
_SEASON = re.compile(r'봄|여름|가을|겨울')
_SEASONAL_FOOD = re.compile(
    r'(?P<season>봄|여름|가을|겨울)(?:철)?(?:에는|엔|에|때는)\s*'
    r'(?P<food>보리\s*쌀|보리밥|메밀|밀가루|쑥|감자|고구마|조밥|옥수수|콩|쌀)'
    r'(?:[.!?。！？ ]*$|(?P<only>만)?(?:을|를)?\s*먹[었어곤고])'
)
_ONLY = re.compile(
    r'(?<![가-힣])(?:오직|오로지|유일하(?:게|고|나))|(?:(?:으?로|에|한테|에게|때)만|'
    r'밖에\s*(?:없|안|못)|뿐(?:이었|이야|이에요|이라고)|만\s*(?:먹|살|하|갔|했|있|열))'
)
_ALWAYS = re.compile(r'항상|언제나|늘')
_EVERY_DAY = re.compile(r'매일|날마다|하루도\s*빠짐없이')
_ALL_RESIDENTS = re.compile(r'(?:주민|사람|아이)(?:들)?(?:이|은|는)?\s*(?:모두|전부|예외\s*없이)')
_UNCERTAIN = re.compile(
    r'아마|확실하지\s*않|정확히[^.!?]{0,10}모르|기억이\s*(?:가물|안\s*나)|'
    r'(?:았|었|했|였|일|할|볼|됐)을?\s*(?:것\s*같|거\s*같|거(?:야|라고|였))|'
    r'(?:았|었|했|였|됐)나\s*봐|추정'
)
_SPOKEN_NOT_ACTUAL = re.compile(r'(?:하면|만들면|열면|세우면|하면은)\s*(?:좋겠|어떨|싶)|(?:했으면|였으면)\s*좋겠')
_PROPOSED_FACILITY = re.compile(
    r'(?<![가-힣])(?P<name>(?:[가-힣]{2,8}\s+)?[가-힣]{0,8}'
    r'(?:문학관|전시관|기념관|박물관|도서관|회관|공원|쉼터))'
    r'(?:(?:을|를|이?나)(?:\s+이런\s+걸)?\s*|\s+)'
    r'(?:만들어야|만들자(?:고)?|세워야|세우자(?:고)?|지어야|짓자(?:고)?|조성해야)'
)
_PROPOSAL_PARAPHRASE = re.compile(r'제안|계획|바랐|희망|자는|좋겠|싶었|보자')
_NEGATED_ACTION = re.compile(r'(?<![가-힣])(?:안|못)\s*(?:했|해|갔|가|먹|열|놀)|지\s*(?:않|못)')
_ATTRIBUTED_MENTION = re.compile(r'언급했|말이\s*나왔|나왔대요|이름이\s*나왔')


def resident_detail_kind(question):
    """Choose a factual relation before a broad oral scene."""
    if (_CONTEST_PRIZE.search(question) and _ENTRY_COST.search(question)
            and _PURCHASE_QUESTION.search(question) and _CONTEST_GAME.search(question)):
        return 'contest-entry'
    if (_AREA_VALUE_QUESTION.search(question) or _PRICE_VALUE_QUESTION.search(question) or resident_quantity_followup(question)
            or _ACTUAL_AREA.search(question) and _ASKS_ACTUAL_AMOUNT.search(question)
            or _DIGIT_AMOUNT.search(question) and (_QUANTITY_REFERENCE.search(question) or _AREA_BASIS.search(question))):
        return 'quantity-reference'
    if len(_requested_count_units(question)) > 1:
        return 'counts'
    if _NAMING_QUESTION.search(question):
        return 'name'
    if _WAY_QUESTION.search(question) and _FUNCTION_QUESTION.search(question):
        return 'way'
    if _TRANSPORT_QUESTION.search(question):
        return 'transport'
    if _LAST_QUESTION.search(question):
        return 'last-activity'
    if resident_game_purchase_topic(question):
        return 'purchase-requirement'
    if _GAME_QUESTION.search(question) and not _SEQUENCE_POSITION.search(question):
        return 'games'
    if _SEASON.search(question) and (_FOOD_QUESTION.search(question) or _FOOD_SCOPE_QUESTION.search(question)):
        return 'seasonal-food'
    if _SITING_QUESTION.search(question):
        return 'siting'
    if _LAND_PREPARATION_QUESTION.search(question):
        return 'land-preparation'
    return None


def resident_quantity_followup(question):
    return bool((_REFERENCED_QUANTITY.search(question) and (
        _QUANTITY_REFERENCE.search(question) or _AREA_BASIS.search(question)))
        or resident_price_reference(question))


def resident_price_reference(question):
    return bool(_PRICE_REFERENCE.match(question) and _PRICE_VALUE_QUESTION.search(question))


def resident_modality_supported(claim, passage):
    """Reject a stronger generalization or assertion than the primary excerpt permits."""
    quote = passage['text']
    quote_parts = [part for part in _SENTENCE_BOUNDARY.split(quote) if part.strip()]
    for claim_part in _SENTENCE_BOUNDARY.split(claim):
        for modifier in (_ONLY, _ALWAYS, _EVERY_DAY, _ALL_RESIDENTS, _NEGATED_ACTION):
            if not modifier.search(claim_part):
                continue
            supporting = [part for part in quote_parts if modifier.search(part)]
            if not supporting:
                return False
            if len(quote_parts) > 1:
                words = [word for word in terms(claim_part) if len(word) >= 3 and not modifier.search(word)]
                if not any(any(word in place_key(part) for word in words) for part in supporting):
                    return False
    if _ATTRIBUTED_MENTION.search(claim):
        return True
    for marker, accepted in ((_UNCERTAIN, _UNCERTAIN), (_SPOKEN_NOT_ACTUAL, _PROPOSAL_PARAPHRASE),
                             (_NEGATED_ACTION, _NEGATED_ACTION)):
        if not marker.search(quote) or accepted.search(claim):
            continue
        claim_terms = set(terms(claim))
        if any(marker.search(part) and len(claim_terms.intersection(terms(part))) >= 2
               for part in quote_parts):
            return False
    return True


def wants_interview(question):
    oral = _INTERVIEW_EXCLUSION.sub('', question)
    return bool(INTERVIEW_REQUEST.search(oral) or (
        oral == question and (_HISTORIC_TIME.search(oral) or _PAST_PURCHASE.search(oral))
        and resident_game_purchase_topic(oral)))


def resident_game_purchase_topic(question):
    """Bind a purchase question to a named game or the immediately preceding topic."""
    topics = set()
    prior = ''
    for clause in _SENTENCE_BOUNDARY.split(question):
        if not clause.strip():
            continue
        if _PURCHASE_QUESTION.search(clause):
            named = list(_GAME_ENTRY.finditer(clause))
            if not named and _PARTICIPATION_REQUEST.search(clause):
                named = list(_GAME_TOPIC.finditer(prior + ' ' + clause))
            topics.update(place_key(match['game']) for match in named)
        prior = clause
    return next(iter(topics)) if len(topics) == 1 else None


def resident_activity_supported(claim, passage, question):
    """The primary excerpt must say the outdoor action when that action is requested."""
    if not _LOCAL_ACTIVITY_QUESTION.search(question) or not (actions := set(_OUTDOOR_TERM.findall(claim))):
        return True
    return bool(_OUTDOOR_ACTION.search(passage['text']) and actions <= set(_OUTDOOR_TERM.findall(passage['text'])))


def resident_entrance_question(question):
    return bool(_ENTRANCE.search(question))


def resident_entrance_evidence(passage):
    """Check the cited excerpt itself for an explicit entrance reference."""
    return bool(_ENTRANCE.search(passage['text']))


def resident_person_event_supported(claim, passage):
    """Require direct evidence for a death, including its described circumstances."""
    text = passage['text']
    return (not _DEATH.search(claim) or bool(_DEATH.search(text))) and (
        set(_DEATH_CAUSE.findall(claim)) <= set(_DEATH_CAUSE.findall(text)))


def resident_event_question(question):
    """Identify the event a date question asks about across common Korean wordings."""
    question = _EXCLUDED_DATE.sub(' ', question)
    if _APPEARANCE.search(question):
        return 'appearance'
    if _RELOCATION.search(question):
        return 'relocation'
    if _ORIGIN_STORY.search(question):
        return 'origin'
    if _PROJECT_TIMELINE.search(question) or _FORMATION_STORY.search(question):
        return 'timeline'
    if re.search(r'(?:해|시기)(?:만|만을)\b', question) and _COMPLETION.search(question):
        return 'completion'
    if _YEAR_QUESTION.search(question) or _FOUNDING_TIME.search(question):
        if _PREPARATION.search(question) and _COMPLETION.search(question):
            return 'timeline'
        if _MEETING.search(question):
            return 'meeting'
        for name, pattern in _YEAR_EVENTS:
            if pattern.search(question):
                return name
    return None


def _amount(value):
    return Decimal(value.replace(',', ''))


def _quantity_mentions(text):
    mentioned, spans = [], []
    for match in _QUANTITY.finditer(text):
        start, end = match.span()
        if _RECORDED_YEAR.match(text, start) and match['unit'] == '년':
            continue
        if match['tens_last']:
            last = Decimal(_TENS[match['tens_last']])
            first = Decimal(_TENS[match['tens_first']]) if match['tens_first'] else last
        else:
            last = _amount(match['last']) * _SCALE[match['scale']]
            first = _amount(match['first']) * _SCALE[match['scale']] if match['first'] else last
        if match['separator'] == ',' and match['first']:
            written = text[match.start('first'):match.end('last')]
            if _GROUPED_AMOUNT.fullmatch(written):
                first = last = _amount(written) * _SCALE[match['scale']]
        # Common speech transcription contracts “50, 60명” to “5, 60명”.
        if match['separator'] == ',' and match['first'] and 1 <= first <= 8 and last == (first + 1) * 10:
            first *= 10
        unit = re.sub(r'\s+', '', match['unit'])
        unit = _UNIT_NAMES.get(unit, unit)
        left = _SENTENCE_BOUNDARY.split(text[:start])[-1]
        right = text[end:]
        group = None
        if per := next(reversed(list(_PER_UNIT.finditer(left[-28:]))), None):
            if per['total']:
                group = ('total', None)
            else:
                noun = per['single'] or per['each'] or '일'
                group = ('each' if per['each'] or per['daily'] else 'single', _UNIT_NAMES.get(noun, noun))
        approximate = bool(match['tens_first'] or _APPROX_BEFORE.search(left) or _APPROX_AFTER.match(right))
        bound = _BOUNDED_BEFORE.search(left) or _BOUNDED_AFTER.match(right)
        qualifier = _BOUNDS.get(bound[0].strip(), bound[0].strip()) if bound else None
        if distributed := re.match(r'^\s*(씩|당)', right):
            qualifier = distributed[1]
        mentioned.append((first, last, unit, group, qualifier, approximate))
        spans.append((start, end))
    return mentioned, spans


def _quantity_values(text):
    normalized = unicodedata.normalize('NFKC', text)
    return {item[:3] for item in _quantity_mentions(normalized)[0]}


def _requested_count_units(question):
    units = map(lambda unit: re.sub(r'\s+', '', unit), _COUNT_QUESTION.findall(question))
    return {_UNIT_NAMES.get(unit, unit) for unit in units} - {'년', '월', '일'}


def _quantity_reference_values(question):
    normalized = unicodedata.normalize('NFKC', question)
    amounts, spans = _quantity_mentions(normalized)
    spans.extend(match.span() for match in _RECORDED_YEAR.finditer(normalized))
    return {item[:2] for item in amounts} | {(value, value) for value in _untyped_amounts(normalized, spans)}


def _spoken_name(text):
    match = _EXPLICIT_NAME.search(text) or _QUOTED_NAME.search(text) or _FRAGMENT_NAME.search(text)
    if match and not DIRECT_IDENTIFIER.search(match['name']):
        return match['name'].strip()
    return None


def ambiguous_quantity_evidence(question, candidates):
    """Find a matching recalled number whose group or rate is left unspecified."""
    if not _ASKS_QUANTITY_SCOPE.search(question):
        return None
    amounts = _quantity_values(question)
    if not amounts:
        return None
    unscoped = None
    for row in candidates:
        observed, _ = _quantity_mentions(unicodedata.normalize('NFKC', row['text']))
        for item in observed:
            if item[:3] not in amounts:
                continue
            if item[3] is not None:
                return None
            unscoped = unscoped or row
    return unscoped


def _year_mentions(text, nearby=()):
    """Bind a year to a nearby event verb and keep spoken decade/range markers."""
    results = []
    years = list(_RECORDED_YEAR.finditer(text))
    for index, match in enumerate(years):
        start = years[index - 1].end() if index else 0
        end = years[index + 1].start() if index + 1 < len(years) else len(text)
        left = _SENTENCE_BOUNDARY.split(text[start:match.start()])[-1]
        right = _SENTENCE_BOUNDARY.split(text[match.end():end], maxsplit=1)[0]
        after = [(hit.start(), name) for name, pattern in _YEAR_EVENTS if (hit := pattern.search(right))]
        before = []
        for name, pattern in _YEAR_EVENTS:
            for hit in pattern.finditer(left):
                if name == 'founding' and _RELOCATION.search(left[max(0, hit.start() - 5):hit.start()]):
                    continue
                before.append((hit.start(), name))
        event = min(after)[1] if after else max(before)[1] if before else None
        if event is None and re.fullmatch(r'[12]\d{3}\s*년[.!? ]*', text):
            linked = {name for name, pattern in _YEAR_EVENTS if any(pattern.search(clip) for clip in nearby)}
            if len(linked) == 1:
                event, = linked
        year = int(match[0][:4])
        precision = ('decade' if right.startswith('대') and year % 10 == 0 else
                     'approximate' if right.startswith('대') or _APPROX_AFTER.match(right)
                     or _APPROX_BEFORE.search(left) else 'exact')
        results.append((year, event, precision, match.span()))
    return results


def _untyped_amounts(text, occupied):
    return {_amount(match[0]) for match in _DIGIT_AMOUNT.finditer(text)
            if not any(start <= match.start() < end for start, end in occupied)}


def resident_numbers_supported(claim, passage, *, question=''):
    """Require an evidenced amount, scope and event together before accepting a paraphrase."""
    claim = unicodedata.normalize('NFKC', claim)
    evidence = unicodedata.normalize('NFKC', passage['text'])
    expected, claimed_spans = _quantity_mentions(claim)
    observed, source_spans = _quantity_mentions(evidence)
    for item in expected:
        if not any(item[:5] == offered[:5] and (item[5] or not offered[5]) for offered in observed):
            return False
    claimed_years = _year_mentions(claim)
    source_years = _year_mentions(evidence, passage.get('nearby', ()))
    requested_event = resident_event_question(question)
    for year, event, precision, span in claimed_years:
        if requested_event == 'appearance' or (requested_event == 'relocation' and event != 'relocation'):
            return False
        if not any(year == offered_year and (event is None or event == offered_event)
                   and (precision == offered_precision or precision == 'approximate' and offered_precision == 'exact')
                   for offered_year, offered_event, offered_precision, _ in source_years):
            return False
        claimed_spans.append(span)
    source_spans.extend(span for _, _, _, span in source_years)
    return _untyped_amounts(claim, claimed_spans) <= _untyped_amounts(evidence, source_spans)


def place_key(value):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', value).casefold())


def _safe_text(value, maximum):
    return (isinstance(value, str) and 0 < len(value.strip()) <= maximum and len(value) <= maximum
            and not DIRECT_IDENTIFIER.search(value)
            and not any(ord(char) < 32 and char not in '\n\t' for char in value))


def _safe_list(values, maximum, string_maximum):
    return (isinstance(values, list) and len(values) <= maximum
            and all(_safe_text(value, string_maximum) for value in values))


def _clip_time(value):
    h, m, s = map(int, value.split(':'))
    return 3600 * h + 60 * m + s


def _particle(name, closed, opened):
    return name + (closed if (ord(name[-1]) - ord('가')) % 28 else opened)


class ResidentArchive:
    def __init__(self, path, *, images=None):
        self.path = Path(path)
        self.images = Path(images) if images is not None else self.path.parent / 'resident-images'
        self.semantic_index = None
        try:
            if self.path.stat().st_size > 18_000_000:
                raise ValueError()
            raw = self.path.read_bytes()
            data = json.loads(raw, object_pairs_hook=_unique)
            pins = data['source_pins']
            if (set(data) != {'schema_version', 'approval', 'source_pins', 'records', 'photos'}
                    or data['schema_version'] != 1 or data['approval'] != APPROVAL or not isinstance(pins, dict)
                    or not pins or any(not _safe_text(key, 100) or not SHA256.fullmatch(value)
                                       for key, value in pins.items())
                    or not isinstance(data['records'], list) or not 1 <= len(data['records']) <= 6000
                    or not isinstance(data['photos'], list) or len(data['photos']) > 500):
                raise ValueError()
            self.records = {}
            self._by_place = defaultdict(list)
            self._by_memory = defaultdict(list)
            self.place_names = {}
            self._docs = []
            self._doc_by_id = {}
            memory_ids = set()
            for row in data['records']:
                self._add_record(row)
                memory_ids.update(row['memory_ids'])
            self.photo_files = {}
            self._photos_by_place = defaultdict(list)
            for photo in data['photos']:
                self._add_photo(photo)
            self.sha256 = sha256(raw).hexdigest()
        except (KeyError, OSError, TypeError, ValueError, UnicodeError) as error:
            raise ValueError('invalid consent-scoped resident archive') from error
        self.state = {'interview_segments': len(self.records), 'memory_cards': len(memory_ids),
                      'places': len(self._by_place), 'photos': len(self.photo_files),
                      'approval': APPROVAL, 'sha256': self.sha256}

    def scene_role_anchor(self, scene, primary, text, place):
        """Link an unlabelled statement to a local named excerpt and a matching record."""
        key = place_key(place)
        named = [row for row in scene if key in place_key(row['text']) or place in row['places']]
        if not named:
            return ()
        main = place_key(primary['text'])
        narrated = place_key(text)
        def overlap(row):
            candidate = place_key(row['text']).replace(key, '')
            return sum(main[i:i + 3] in candidate for i in range(len(main) - 2))
        anchor = max(named, key=overlap)
        aligned = [row for row in self.records.values()
                   if row['collection'] == primary['collection'] and key in place_key(row['text'])
                   and set(row['memory_ids']).intersection(primary['memory_ids'])
                   and any(narrated[i:i + 4] in place_key(row['text']).replace(key, '')
                           and narrated[i:i + 4] in main for i in range(len(narrated) - 3))]
        return (anchor, *aligned[:1])

    def episode_detail(self, question, place, *, previous_stories=(), exclude=(), anchor_ids=()):
        """Recover a narrowly requested episode from same-recording, same-memory evidence."""
        if not place:
            return None
        if _OUTING.search(question) and _OUTING_TRANSPORT_ASK.search(question):
            facet = 'transport'
        elif _OUTING.search(question) and _OUTING_DESTINATION_ASK.search(question):
            facet = 'destination'
        elif _EDUCATION_LIST_ASK.search(question):
            facet = 'education-list'
        elif _EDUCATION_ANALOGY_ASK.search(question) and re.search(r'교육|학교|향교|서원|서당|학당', question):
            facet = 'analogy'
        else:
            return None
        previous = place_key(' '.join(previous_stories))
        excluded = set(exclude)
        key = place_key(place)

        def names_place(row):
            return (key in {place_key(label) for label in row['places']}
                    or key in place_key(row['text']))

        if anchor_ids:
            anchors = [self.records.get(ident) for ident in dict.fromkeys(anchor_ids)]
            if any(row is None for row in anchors) or len({row['collection'] for row in anchors}) != 1:
                return None
            windows = [(row, *self.context(row, place=place, radius=16, limit=12)) for row in anchors]
        else:
            windows = self.scene_candidates(question, place, excluded, limit=12)
        for group in windows:
            allowed = {entry['id'] for entry in group} if anchor_ids else None
            for row in group:
                if row['id'] in excluded or row['text'].startswith(('[비공개]', '[청취불명]')):
                    continue
                text = row['text']
                neighbors = self.context(row, place=place, radius=16, limit=12)
                if allowed is not None:
                    neighbors = [entry for entry in neighbors if entry['id'] in allowed]
                anchor = row if names_place(row) else next(
                    (entry for entry in reversed(neighbors) if entry['locator'] <= row['locator'] and names_place(entry)),
                    None,
                )
                if not anchor:
                    continue
                evidence = [row]
                if facet == 'destination' and (match := _OUTING_DESTINATION.search(text)):
                    direction = row if _DESTINATION_VERB.match(text[match.end():]) else next(
                        (entry for entry in neighbors if entry['locator'] >= row['locator']
                         and _OUTING_DIRECTION.search(entry['text'])), None,
                    )
                    if not direction:
                        continue
                    destination = re.sub(r'비행기\s+(?=비행기?장)', '', match[1])
                    if place_key(destination).replace('비행기장', '비행장') in previous.replace('비행기장', '비행장'):
                        continue
                    outing = _OUTING.search(text)[0]
                    body = f'{place} 이야기에서는 {destination} 쪽으로 {_particle(outing, "을", "를")} 갔다고 해요.'
                    evidence.append(direction)
                elif facet == 'transport' and (carry := _CARRY_TO_SELL.search(text)):
                    outing = next((entry for entry in reversed(neighbors) if entry['locator'] <= row['locator']
                                   and _OUTING_DIRECTION.search(entry['text'])), None)
                    sale = next((entry for entry in neighbors if entry['locator'] >= row['locator']
                                 and _SELL_TO_CHILDREN.search(entry['text'])), None)
                    if not outing or not sale:
                        continue
                    vehicle, goods = carry.groups()
                    if place_key(vehicle) in previous:
                        continue
                    body = f'{vehicle}에 {_particle(goods, "을", "를")} 싣고 가 아이들에게 장사했대요.'
                    evidence.extend((sale, outing))
                elif facet == 'analogy' and (comparison := _EDUCATION_COMPARISON.search(text)):
                    school = comparison[1]
                    body = f'{_particle(place, "을", "를")} 설명하면서 그 시절의 {school}에 빗댔대요.'
                elif facet == 'education-list' and names_place(row):
                    names = tuple(dict.fromkeys(_NAMED_EDUCATION_VENUE.findall(text)))
                    if len(names) < 2:
                        continue
                    listed = ', '.join(names)
                    body = f'{_particle(listed, "을", "를")} 함께 꼽았대요.'
                else:
                    continue
                evidence.append(anchor)
                return body, {entry['id']: entry for entry in evidence}
        return None

    def exact_scene(self, groups, place, facet, previous_stories, excluded):
        """Render short claims directly expressed by the retrieved transcript."""
        previous = place_key(' '.join(previous_stories))
        kinds = (facet,) if facet else ('outing', 'use', 'person', 'preparation', 'activity', 'former', 'scenery', 'related')
        key = place_key(place)
        for kind in kinds:
            for group in groups:
                anchors = [entry for entry in group if key in place_key(entry['text'])]
                for row in group:
                    if row['id'] in excluded:
                        continue
                    text = row['text']
                    names_place = key in place_key(text)
                    evidence = [row]
                    if kind == 'outing' and anchors and (match := _OUTING_DESTINATION.search(text)):
                        direction = next((entry for entry in group if entry['locator'] >= row['locator']
                                          and _OUTING_DIRECTION.search(entry['text'])), None)
                        destination = re.sub(r'비행기\s+(?=비행기?장)', '', match[1])
                        outing = _OUTING.search(text)[0]
                        if (not direction or place_key(destination).replace('비행기장', '비행장')
                                in previous.replace('비행기장', '비행장')):
                            continue
                        body = f'{place}에서는 {destination} 쪽으로 {_particle(outing, "을", "를")} 갔대요.'
                        evidence.extend((direction, anchors[0]))
                    elif kind == 'activity' and anchors and (match := _CARRY_TO_SELL.search(text)):
                        sale = next((entry for entry in group if entry['locator'] >= row['locator']
                                     and _SELL_TO_CHILDREN.search(entry['text'])), None)
                        outing = next((entry for entry in group if entry['locator'] <= row['locator']
                                       and _OUTING_DIRECTION.search(entry['text'])), None)
                        if not (sale and outing) or re.search(r'장사|팔았|팔기', previous):
                            continue
                        vehicle, goods = match.groups()
                        trip = _OUTING.search(outing['text'])[0]
                        body = f'{place} {trip} 때는 {vehicle}에 {_particle(goods, "을", "를")} 싣고 가 아이들한테 장사하기도 했대요.'
                        evidence.append(sale)
                        if outing['id'] not in excluded:
                            evidence.append(outing)
                    elif kind == 'use' and names_place and (match := _PLACE_LABEL.search(text)):
                        label = match[1]
                        if place_key(label) in previous or place_key(label) == place_key(place):
                            continue
                        conjunction = _particle(label, '과', '와')[-1]
                        body = f'{_particle(place, "을", "를")} ‘{label}’{conjunction} 연결해 기억했대요.'
                    elif kind == 'use' and anchors and (match := _EDUCATION_ANALOGY.search(text)):
                        if '초등학교' in previous:
                            continue
                        period, example = match.groups()
                        body = f'{_particle(place, "을", "를")} 설명하면서 {period}에 하던 역할을 {example}에 빗댔대요.'
                        evidence.append(anchors[0])
                        education = next((entry for entry in group if _EDUCATION_EVIDENCE.search(entry['text'])), None)
                        if education:
                            evidence.append(education)
                    elif kind == 'person' and (match := _PUBLIC_ROLE.search(text)) and anchors:
                        person, role = match.groups()
                        if place_key(role.split()[-1]) in previous:
                            continue
                        body = f'{_particle(person, "은", "는")} {_particle(role, "이었대요.", "였대요.")}'
                        evidence.extend(self.scene_role_anchor(group, row, body, place))
                    elif kind == 'preparation' and _PREP_MEETING.search(text) and place in row['places']:
                        if '회의' in previous:
                            continue
                        body = f'{_particle(place, "을", "를")} 마련할 때 회의를 하면서 준비했대요.'
                    elif kind in ('preparation', 'site') and names_place and _PREP_LAND.search(text):
                        if re.search(r'땅|부지', previous):
                            continue
                        body = f'{_particle(place, "을", "를")} 지을 때 땅을 샀대요.'
                    elif kind == 'activity' and (match := _ACTUAL_ACTIVITY.search(text)) and anchors and place in row['places']:
                        activity = match[1]
                        if activity in previous:
                            continue
                        body = f'{place}에서 {activity}도 했대요.'
                        evidence.append(anchors[0])
                    elif kind == 'former' and anchors and place in row['places'] and (match := _FORMER_OFFICE.search(text)):
                        office = match[1]
                        if '관아' in previous or '군청' in previous or '면사무소' in previous:
                            continue
                        anchor = next((entry for entry in reversed(anchors) if entry['locator'] <= row['locator']), None)
                        if not anchor:
                            continue
                        body = f'지금 {place}가 있는 곳을 옛 {office} 자리로 짚었대요.'
                        evidence.append(anchor)
                    elif kind == 'scenery' and names_place and (match := _PAVED.search(text)):
                        if re.search(r'블[럭록]|자갈|벽돌', previous):
                            continue
                        surface = re.sub(r'보[도드]\s*블[럭록]', '보도블록', match[1])
                        body = f'{_particle(place, "은", "는")} {_particle(surface, "을", "를")} 깔아 둔 곳이었다고 기억했대요.'
                    elif kind == 'related' and names_place and len(names := _NAMED_HYANGGYO.findall(text)) >= 2:
                        if any(name != place and place_key(name) in previous for name in names):
                            continue
                        if facet == 'related':
                            names = [name for name in names if place_key(name) != key]
                        if not names:
                            continue
                        body = f'{_particle(", ".join(names), "을", "를")} 함께 꼽았대요.'
                    else:
                        continue
                    return body, {entry['id']: entry for entry in evidence}
        return None

    def _add_record(self, row):
        if (set(row) != {'id', 'kind', 'title', 'text', 'locator', 'collection', 'places', 'topics', 'memory_ids'}
                or not EVIDENCE_ID.fullmatch(row['id']) or row['id'] in self.records
                or row['kind'] != 'interview' or not _safe_text(row['title'], 140) or not _safe_text(row['text'], 1200)
                or not TIME_SPAN.fullmatch(row['locator']) or not re.fullmatch(r'주민 인터뷰 \d{2}', row['collection'])
                or not _safe_list(row['places'], 48, 90) or not _safe_list(row['topics'], 36, 100)
                or not _safe_list(row['memory_ids'], 80, 80)):
            raise ValueError()
        self.records[row['id']] = row
        for ident in row['memory_ids']:
            self._by_memory[(row['collection'], ident)].append(row)
        doc = {'id': row['id'], 'text': row['text'], 'topics': row['topics'] + row['places']}
        self._docs.append(doc)
        self._doc_by_id[row['id']] = doc
        for name in dict.fromkeys(row['places']):
            key = place_key(name)
            self._by_place[key].append(doc)
            self.place_names.setdefault(key, name)

    def _add_photo(self, photo):
        if (set(photo) != {'id', 'title', 'place', 'filename', 'sha256', 'creator', 'description'}
                or not PHOTO_ID.fullmatch(photo['id']) or not PHOTO_NAME.fullmatch(photo['filename'])
                or photo['id'][6:] != photo['filename'][4:-4] or photo['filename'] in self.photo_files
                or not SHA256.fullmatch(photo['sha256']) or not _safe_text(photo['title'], 140)
                or not _safe_text(photo['place'], 90) or not _safe_text(photo['creator'], 120)
                or not _safe_text(photo['description'], 300)):
            raise ValueError()
        image = self.images / photo['filename']
        if image.is_symlink() or not 4 <= image.stat().st_size <= 12_000_000:
            raise ValueError()
        content = image.read_bytes()
        if not content.startswith(b'\xff\xd8') or sha256(content).hexdigest() != photo['sha256']:
            raise ValueError()
        self.photo_files[photo['filename']] = photo
        self._photos_by_place[place_key(photo['place'])].append(photo)

    def _matches_place_context(self, row, places):
        if not places:
            return True
        key = place_key(row['text'])
        tags = {place_key(name) for name in row['places']}
        named = {name for name in self.place_names if name in key}
        named.update(place_key(name) for name in _NAMED_VENUE.findall(row['text']) if name not in _GENERIC_VENUES)
        return (not tags or bool(tags & places)) and (not named or bool(named & places))

    def _place_documents(self, group):
        """Link name-bearing or nearby original excerpts to a place at retrieval time."""
        keys = {place_key(name) for name in group}
        anchors = {doc['id']: doc for key in keys for doc in self._by_place.get(key, ())}
        regional = {}
        for doc in self._docs:
            row = self.records[doc['id']]
            if row['places']:
                continue
            text = place_key(row['text'])
            if any(key in text for key in keys) and self._matches_place_context(row, keys):
                anchors[doc['id']] = doc
            elif scope := _VILLAGE_RECORD.match(row['title']):
                name = place_key(scope['village'])
                legal_village = re.sub(r'\d+(?=리$)', '', name)
                if {name, legal_village} & keys and self._matches_place_context(row, keys):
                    regional[doc['id']] = doc
        linked = {}
        for ident in anchors:
            row = self.records[ident]
            for place in group:
                if not self._matches_place_context(row, {place_key(place)}):
                    continue
                for neighbor in self.context(row, place=place, radius=16, limit=6):
                    if not neighbor['places'] and self._matches_place_context(neighbor, {place_key(place)}):
                        linked[neighbor['id']] = self._doc_by_id[neighbor['id']]
        return anchors | linked | regional

    def _nearby_landmark(self, question, place):
        if not (match := re.search(re.escape(place) + _LANDMARK_REFERENCE, question)):
            return None, {}
        landmark = match['landmark']
        key = place_key(landmark)
        keys = {key, place_key(place)}
        anchors = [row for row in self.records.values()
                   if key in place_key(row['text']) and self._matches_place_context(row, keys)]
        linked = {row['id']: self._doc_by_id[row['id']] for anchor in anchors
                  for row in (anchor, *self.context(anchor, place=place, radius=16, limit=8))
                  if self._matches_place_context(row, keys)}
        return landmark, linked

    def nearby_activity(self, question, place):
        """Read a firsthand outdoor action and cite its nearby landmark separately."""
        if not _LOCAL_ACTIVITY_QUESTION.search(question):
            return None
        landmark, linked = self._nearby_landmark(question, place)
        if not linked:
            return None
        for anchor in (self.records[ident] for ident in linked):
            if place_key(landmark) not in place_key(anchor['text']):
                continue
            for row in (anchor, *self.context(anchor, place=place, radius=8, limit=10)):
                text = row['text']
                if any(marker.search(text) for marker in (_UNCERTAIN, _SPOKEN_NOT_ACTUAL, _NEGATED_ACTION)):
                    continue
                match = next((action for clause in _SENTENCE_BOUNDARY.split(text)
                              if (speaker := _FIRST_PERSON.search(clause))
                              and (action := _OUTDOOR_ACTION.search(clause, speaker.end()))
                              and re.fullmatch(r'\s*(?:(?:여기|거기|이곳|그곳)(?:에(?:서)?|서)?\s*|'
                                               r'(?:그때|가끔|자주|예전에?|옛날에?)\s*)*',
                                               clause[speaker.end():action.start()])), None)
                youth = _YOUTH.search(text)
                if not match or (_YOUTH.search(question) and not youth):
                    continue
                when = youth[0] + ' ' if youth else ''
                activity = _particle(match['activity'], '을', '를')
                action = ('그곳에 ' + activity + ' 하러 간 적이 있다고' if match['visit'] else
                          '그곳에서 ' + activity + ' 했다고')
                return f'주민은 {when}{action} 말했어요.', list({row['id']: row, anchor['id']: anchor}.values())
        return None

    def _rank_excerpts(self, documents, question, limit, *, place=None):
        """Rank approved passages with a small, same-recording context window."""
        documents = list(documents)
        query = ' '.join(word for word in terms(question) if word not in _QUERY_NOISE)
        query += ''.join(' ' + expansion for pattern, expansion in _QUERY_EXPANSIONS if pattern.search(question))
        contexts = {doc['id']: self.context(self.records[doc['id']], place=place, radius=12, limit=6)
                    for doc in documents}
        if place:
            places = {place_key(place)}
            contexts = {ident: [row for row in nearby if self._matches_place_context(row, places)]
                        for ident, nearby in contexts.items()}
        ordered = rank(documents, query, len(documents), context=contexts)
        if _SEQUENCE_QUERY.search(question):
            windows = [dict(doc, text=' '.join([doc['text'], *(row['text'] for row in contexts[doc['id']])]))
                       for doc in documents]
            window_rank = rank(windows, query, len(windows))
            by_id = {doc['id']: doc for doc in ordered}
            # When a question mentions a shared topic and sequence, return the matching
            # short turns from the best windows rather than only the anchor that names it.
            query_terms = set(terms(query))
            topic_matches = [doc['id'] for doc in window_rank
                             if set(self.records[doc['id']]['topics']).intersection(query_terms)]
            ordered = [by_id[ident] for ident in topic_matches if ident in by_id] + ordered
        if _MARKET_DAYS.search(question) and (market := _MARKET.search(question)):
            name = market[1]
            calendar = [doc for doc in ordered if len(set(_CALENDAR_DAY.findall(doc['text']))) >= 2
                        and _MARKET.search(doc['text']) and (not name or name in doc['text'])]
            ordered = calendar + ordered
        if other_names := _OTHER_VENUE_NAMES.search(question):
            kind = other_names[1]
            named_pairs = [doc for doc in ordered
                           if len({name for name in _NAMED_VENUE.findall(doc['text'])
                                   if name.endswith(kind) and name not in _GENERIC_VENUES}) >= 2]
            ordered = named_pairs + ordered
        if game := resident_game_purchase_topic(question):
            entry_anchors = [doc for doc in documents
                             if any(place_key(name) == game for name in _GAME_ENTRY.findall(doc['text']))]
            ordered = rank(entry_anchors, query, len(entry_anchors), context=contexts) + entry_anchors + ordered
        if resident_detail_kind(question) == 'quantity-reference':
            wanted = set() if _ACTUAL_AREA.search(question) and _ASKS_ACTUAL_AMOUNT.search(question) else _quantity_reference_values(question)
            price = _PRICE_VALUE_QUESTION.search(question)
            units = {'원'} if price else {'평', '㎡'}
            amounts = [doc for doc in ordered if any(item[:2] in wanted if wanted else item[2] in units
                                                    for item in _quantity_values(doc['text']))]
            ordered = amounts + ordered
            if price:
                item = price['suffix'] or price['subject'] or price['reported_item']
                exact = self._price_detail(item, (self.records[doc['id']] for doc in amounts), place)
                if exact is None:
                    ranked = {doc['id'] for doc in ordered}
                    exact = self._price_detail(item, (self.records[doc['id']] for doc in documents
                                                     if doc['id'] not in ranked), place, unique=True)
                if exact:
                    _, evidence = exact
                    ordered = [self._doc_by_id[row['id']] for row in evidence[:1]] + ordered
        if len(count_units := _requested_count_units(question)) > 1:
            complete = [doc for doc in ordered if count_units <= {item[2] for item in _quantity_values(doc['text'])}]
            ordered = complete + ordered
        if place and _LAND_PREPARATION_QUESTION.search(question):
            acquisition = [doc for doc in documents
                           if place_key(place) in place_key(doc['text']) and _PREP_LAND.search(doc['text'])]
            ordered = acquisition + ordered
        if not resident_detail_kind(question) and not resident_event_question(question) and not _SEQUENCE_QUERY.search(question):
            hints = PLANNED_SEARCH_TERMS.get()
            if self.semantic_index and SEMANTIC_SEARCH_FALLBACK.get():
                ordered = self.semantic_index.fuse(' '.join((question, *hints)), documents, ordered, limit=limit)
            elif hints and len(ordered) < limit:
                ordered += rank(documents, ' '.join(hints), 2, context=contexts)
        return list({doc['id']: doc for doc in ordered}.values())[:limit]

    def find(self, question, place_groups=(), limit=8, exclude=(), *, known_places=()):
        excluded = set(exclude)
        year_question = bool(_YEAR_QUESTION.search(question) or _FOUNDING_TIME.search(question))
        formation = _FORMATION_STORY.search(question)
        query = (question + ' 준비 추진 조성 공사 사업 완공'
                 if formation or _ORIGIN_STORY.search(question) else question)
        if _ATTENDANCE_MEMORY.search(question):
            query += ' 다닌 다닐 다녔'
            if any(place.endswith('학교') for group in place_groups for place in group):
                query += ' 학교 학생'
        scope = _ASKS_QUANTITY_SCOPE.search(question)
        scoped_amounts = _quantity_values(question) if scope else set()
        scope_units = {_UNIT_NAMES.get(unit, unit) for unit in re.findall(_PER_NOUN, scope[0])} if scope else set()
        if place_groups:
            pools = []
            for group in place_groups:
                linked = self._nearby_landmark(question, group[0])[1] if len(group) == 1 else {}
                allowed = {ident: doc for ident, doc in (linked or self._place_documents(group)).items()
                           if ident not in excluded}
                if not allowed:
                    continue
                ordered = self._rank_excerpts(allowed.values(), query, len(allowed),
                                              place=group[0] if len(group) == 1 else None)
                if year_question:
                    combined = list({doc['id']: doc for doc in ordered + list(allowed.values())}.values())
                    years = [doc for doc in combined if _RECORDED_YEAR.search(doc['text'])]
                    if _MULTIPLE_YEARS.search(question):
                        years.sort(key=lambda doc: -len(set(_RECORDED_YEAR.findall(doc['text']))))
                    ordered = years[:3] + ordered
                if scoped_amounts:
                    scored = []
                    pool = {doc['id']: doc for doc in ordered + list(allowed.values())}
                    for doc in pool.values():
                        offered = _quantity_values(doc['text'])
                        if not (scoped_amounts & offered):
                            continue
                        has_scope_context = any(unit in scope_units for _, _, unit in offered)
                        scored.append((has_scope_context, doc))
                    ordered = [doc for _, doc in sorted(scored, key=lambda pair: not pair[0])] + ordered
                tagged = [doc for doc in allowed.values() if self.records[doc['id']]['places']]
                pools.append(list({doc['id']: doc for doc in ordered + tagged}.values())[:limit])
            picked = {doc['id']: doc for column in zip_longest(*pools) for doc in column if doc}
        else:
            picked = {doc['id']: doc for doc in self._rank_excerpts(
                (doc for doc in self._docs if doc['id'] not in excluded), query, limit)}
        labels = [place_key(name) for name in _NAMED_VENUE.findall(question)]
        permitted = {place_key(name) for name in known_places} | {place_key(name) for group in place_groups for name in group}
        unresolved = [name for name in labels if name not in permitted]
        if unresolved and not any(all(name in place_key(doc['text']) for name in unresolved)
                                  for doc in picked.values()):
            return []
        if unresolved:
            picked = {ident: doc for ident, doc in picked.items()
                      if all(name in place_key(doc['text']) for name in unresolved)}
        return [self.records[ident] for ident in list(picked)[:limit]]

    def continuation_candidates(self, question, cited_ids, *, place=None, limit=8):
        """Reach the requested detail around the earlier cited episode."""
        anchors = [self.records[ident] for ident in cited_ids if ident in self.records]
        keys = {place_key(place)} if place else set()
        docs = {row['id']: self._doc_by_id[row['id']] for anchor in anchors
                for row in [anchor, *self.context(anchor, place=place, radius=18, limit=10)]
                if self._matches_place_context(row, keys)}
        ordered = self._rank_excerpts(docs.values(), question, limit, place=place)
        ids = dict.fromkeys([*(doc['id'] for doc in ordered), *(row['id'] for row in anchors if row['id'] in docs)])
        return [self.records[ident] for ident in list(ids)[:limit]]

    def proposal_detail(self, question, candidates, *, place=None):
        requested = set(terms(question))
        related = {row['id']: row for anchor in candidates
                   for row in (anchor, *self.context(anchor, place=place, radius=18, limit=8))}
        for row in related.values():
            match = _PROPOSED_FACILITY.search(row['text'])
            if not match or _UNCERTAIN.search(row['text']) or _NEGATED_ACTION.search(row['text']):
                continue
            name = match['name']
            label = re.sub(r'\s+', '', name.replace('종합', ''))
            if len(label) >= 4 and label in requested:
                return name, row
        return None

    def direct_detail(self, kind, question, candidates, *, place=None):
        """Read narrow facts from ranked primary excerpts, retaining their exact citations."""
        if kind == 'contest-entry':
            return self._contest_entry(question, candidates, place)
        if kind == 'name':
            return self._name_detail(question, candidates, place)
        if kind == 'quantity-reference':
            return self._quantity_detail(question, candidates, place)
        if kind == 'counts':
            return self._count_detail(question, candidates)
        if kind == 'purchase-requirement':
            return self._purchase_detail(question, candidates, place)
        for row in candidates:
            text = row['text']
            if _UNCERTAIN.search(text) or _SPOKEN_NOT_ACTUAL.search(text) or _NEGATED_ACTION.search(text):
                continue
            if (kind == 'land-preparation' and place and place_key(place) in place_key(text)
                    and _PREP_LAND.search(text)):
                return f'{_particle(place, "을", "를")} 지을 때 땅을 사서 부지를 마련했다고 해요.', [row]
            if kind == 'way':
                function = _WAY_FUNCTION.search(text)
                role = function or _WAY_IDENTITY.search(text)
                if not role or (_MARKET.search(question) and not _MARKET.search(role['use'])):
                    continue
                way = _particle(role['way'], '은', '는')
                if function or _HISTORIC_TIME.search(text) or re.search(r'이었|였', role[0]):
                    return f'{way} 예전에 {role["use"]} 구실을 했다고 해요.', [row]
                if not _HISTORIC_TIME.search(question):
                    use = _particle(role['use'], '이라고', '라고')
                    return f'{way} {use} 설명했대요.', [row]
            if kind == 'transport' and (carry := _CARRY_TO_SELL.search(text)):
                vehicle, goods = carry.groups()
                return f'{vehicle}에 {_particle(goods, "을", "를")} 싣고 장사를 하러 갔대요.', [row]
            if kind == 'last-activity' and (last := _LAST_MENTION.search(text)):
                topic = _particle(last['topic'], '을', '를')
                return f'마지막 얘기에서 {topic} 언급했대요.', [row]
            if kind == 'siting' and (siting := _SITING_EVIDENCE.search(text)):
                venue = siting['venue']
                if venue in question or (_MARKET.search(venue) and _MARKET.search(question)):
                    return (f'{siting["site"]}에 {_particle(venue, "을", "를")} 만들었다고 해요. '
                            '그 대목에는 구체적인 지명이 나오지 않아요.', [row])
            if kind == 'seasonal-food' and (meal := _SEASONAL_FOOD.search(text)):
                if meal['season'] in question:
                    food = re.sub(r'\s+', '', meal['food'])
                    body = f'{meal["season"]} 먹을거리 이야기에서 {_particle(food, "을", "를")} 언급했대요.'
                    if _FOOD_SCOPE_QUESTION.search(question):
                        body += (f' {food}만 먹었다고 했대요.' if meal['only'] else
                                 ' 그 음식만 먹었다는 말은 인용한 대목에서 확인할 수 없어요.')
                    return body, [row]
            if kind == 'games' and _GAME_ACTION.search(text):
                window = sorted((row, *self.context(row, place=place, radius=12, limit=8)),
                                key=lambda entry: entry['locator'])
                games = {}
                for entry in window:
                    speech = entry['text']
                    if _UNCERTAIN.search(speech) or _SPOKEN_NOT_ACTUAL.search(speech) or _NEGATED_ACTION.search(speech):
                        continue
                    for match in _GAME_ACTION.finditer(speech):
                        games.setdefault(match['game'], entry)
                if games:
                    return f'{_particle(", ".join(games), "을", "를")} 했대요.', list(games.values())
        return None

    def _contest_entry(self, question, candidates, place):
        games = set(_CONTEST_GAME.findall(question))
        if len(games) != 1:
            return None
        game, = games
        candidate_ids = {row['id'] for row in candidates}
        pinned_place = place_key(place) if place else ''
        results = {}
        for prize_row in self.records.values():
            prize = _PRIZE_GRANT.search(prize_row['text'])
            if not prize or prize['organizer'] not in question or _NEGATED_ACTION.search(prize_row['text']):
                continue
            _, end = map(_clip_time, re.split('[–-]', prize_row['locator']))
            later = sorted((row for row in self.records.values() if row['collection'] == prize_row['collection']
                            and row['locator'] > prize_row['locator']), key=lambda row: row['locator'])
            entry_row = prize_row if _GAME_ENTRY.search(prize_row['text']) else next(iter(later), None)
            if not entry_row or not (entry := _GAME_ENTRY.search(entry_row['text'])) or entry['game'] != game:
                continue
            start = _clip_time(re.split('[–-]', entry_row['locator'])[0])
            if entry_row is not prize_row and (start - end > 2 or not _CONTINUE_ENTRY.match(entry_row['text'])):
                continue
            window = [entry_row, *self.context(entry_row, place=place, radius=6, limit=8)]
            ticket_row = next((row for row in window if row['locator'] >= entry_row['locator']
                               and _PURCHASE_REQUIREMENT.search(row['text']) and not _NEGATED_ACTION.search(row['text'])), None)
            if not ticket_row:
                continue
            item = _PURCHASE_REQUIREMENT.search(ticket_row['text'])['item']
            for price_row in (ticket_row, *self.context(ticket_row, place=place, radius=2, limit=6)):
                amounts, spans = _quantity_mentions(price_row['text'])
                price = next((first for (first, last, unit, _, modifier, approximate), (_, stop)
                              in zip(amounts, spans, strict=True)
                              if unit == '원' and first == last == first.to_integral_value() and not (modifier or approximate)
                              and _ENTRY_PRICE_SUFFIX.match(price_row['text'][stop:])), None)
                if (price is None or price_row['locator'] < ticket_row['locator'] or
                        price_row is not ticket_row and not _PRICE_FRAGMENT.match(price_row['text'][:spans[0][0]].strip())):
                    continue
                evidence = list({row['id']: row for row in (prize_row, entry_row, ticket_row, price_row)}.values())
                if not candidate_ids.intersection(row['id'] for row in evidence):
                    continue
                if pinned_place and not any(pinned_place in place_key(row['text']) or
                                            pinned_place in {place_key(label) for label in row['places']}
                                            for row in evidence):
                    continue
                results[(prize['organizer'], prize['prize'], item, price)] = evidence
        if len(results) == 1:
            (organizer, prize_label, item, price), evidence = next(iter(results.items()))
            body = (f'{organizer}에서는 {_particle(prize_label, "을", "를")} 경품으로 걸었대요. '
                    f'{game}에 참여하려면 {price:,.0f}원짜리 {_particle(item, "을", "를")} 사야 했대요.')
            return body, evidence
        return None

    def _purchase_detail(self, question, candidates, place):
        game = resident_game_purchase_topic(question)
        excerpts = {row['id']: row for candidate in candidates
                    for row in (candidate, *self.context(candidate, place=place, radius=4, limit=8))}
        for anchor in excerpts.values():
            entry = _GAME_ENTRY.search(anchor['text'])
            if not entry or place_key(entry['game']) != game or _NEGATED_ACTION.search(anchor['text']):
                continue
            for row in (anchor, *self.context(anchor, place=place, radius=3, limit=8)):
                text = row['text']
                if (row['locator'] < anchor['locator'] or
                        any(marker.search(text) for marker in (_UNCERTAIN, _SPOKEN_NOT_ACTUAL, _NEGATED_ACTION))):
                    continue
                following = text[entry.end():] if row is anchor else text
                item = _PURCHASE_REQUIREMENT.search(following)
                if not item or _GAME_ENTRY.search(following[:item.start()]):
                    continue
                purchased = _particle(item['item'], '을', '를')
                body = f'주민은 {entry["game"]}에 참여하려면 {purchased} 사야 했다고 말했어요.'
                return body, [row] if row is anchor else [row, anchor]
        return None

    def _name_detail(self, question, candidates, place):
        requested = set(terms(_NAMING_QUESTION.sub(' ', question))) - _QUERY_NOISE - _NAME_QUERY_NOISE
        hits = []
        for row in candidates:
            quote = row['text']
            if (_SPOKEN_NOT_ACTUAL.search(quote) or _NEGATED_ACTION.search(quote) or not (name := _spoken_name(quote))):
                continue
            context = self.context(row, place=place, radius=12, limit=6)
            scene_text = ' '.join([quote, *row['places'], *(item['text'] for item in context)])
            matched = {term for term in requested if term in scene_text}
            if matched or (place and place_key(place) in place_key(scene_text)):
                hits.append((len(matched), row, name))
        if not hits:
            return None
        _, row, name = max(hits, key=lambda hit: hit[0])
        consecutive = {item['id'] for item in self.context(row, place=place, radius=1, limit=4)}
        named = [(item, value) for _, item, value in hits if item['id'] in consecutive or item['id'] == row['id']]
        named.sort(key=lambda item: item[0]['locator'])
        row, name = named[0]
        body = f'주민이 ‘{name}’{_particle(name, "이라고", "라고")[len(name):]} 말했어요.'
        if _UNCERTAIN.search(row['text']):
            body = f'주민이 ‘{name}’라는 이름을 떠올렸는데, 정확한지 확신하지는 않았어요.'
        alternative = next(((item, value) for item, value in named[1:] if place_key(value) != place_key(name)), None)
        if alternative:
            other, mention = alternative
            body += f' 이어지는 발췌에 ‘{mention}’라는 표현도 나와요. 두 표현의 관계는 확인하기 어려워요.'
            return body, [row, other]
        return body, [row]

    def _quantity_detail(self, question, candidates, place):
        if price := _PRICE_VALUE_QUESTION.search(question):
            return self._price_detail(price['suffix'] or price['subject'] or price['reported_item'], candidates, place)
        checks_actual = bool(_ACTUAL_AREA.search(question) and _ASKS_ACTUAL_AMOUNT.search(question))
        wanted = set() if checks_actual else _quantity_reference_values(question)
        prefer_building = bool(not wanted and (_AREA_VALUE_QUESTION.search(question) or checks_actual)
                               and _BUILDING_SCALE_QUESTION.search(question) and not _LAND_SCALE_QUESTION.search(question))
        fallback = None
        for row in candidates:
            quote = row['text']
            normalized = unicodedata.normalize('NFKC', quote)
            if DIRECT_IDENTIFIER.search(quote):
                continue
            amounts, spans = _quantity_mentions(normalized)
            matching = [(item, span) for item, span in zip(amounts, spans, strict=True)
                        if item[:2] in wanted or not wanted and item[2] in {'평', '㎡'}]
            if len(matching) != 1:
                continue
            (first, last, unit, _, qualifier, approximate), (start, end) = matching[0]
            subject = _MEASURED_OBJECT.search(normalized[:start])
            action = _MEASURED_ACTION.match(normalized[end:])
            built = (unit in {'평', '㎡'} and subject and action and not qualifier and not _PLANNED_MEASUREMENT.search(quote)
                     and not (place and place_key(subject['name']) != place_key(place))
                     and not (_UNCERTAIN.search(quote) or _SPOKEN_NOT_ACTUAL.search(quote) or _NEGATED_ACTION.search(quote)))
            if built:
                amount = re.sub(r'(?<=\d)\s+(?=[가-힣a-zA-Z㎡])', '', normalized[start:end]).replace('m2', '㎡')
                verb = {'built': '지었다', 'erected': '세웠다', 'made': '만들었다'}.get(
                    action.lastgroup, (action['extended'] or '') + '다')
                name = _particle(subject['name'], '을', '를')
                body = f'주민은 {name} {amount}{" 정도" if approximate else ""} 규모로 {verb}고 말했어요.'
            else:
                clauses = [part.strip(' .,!?:') for part in _SENTENCE_BOUNDARY.split(quote) if part.strip()]
                clause = next((part for part in clauses if len(part) <= 130 and any(
                    item[:2] == (first, last) and item[2] == unit for item in _quantity_values(part))), None)
                if not clause:
                    continue
                body = f'주민은 그 수치를 말할 때 ‘{clause}’라고 했어요.'
            if unit in {'평', '㎡'} and _AREA_BASIS.search(question) and not _AREA_BASIS.search(quote):
                body += ' 연면적이나 바닥면적 등 면적 산정 기준은 이 대목에서 확인하기 어려워요.'
            if built or not prefer_building and not checks_actual:
                return body, [row]
            if not checks_actual:
                fallback = fallback or (body, [row])
        return fallback

    def _count_detail(self, question, candidates):
        requested = _requested_count_units(question)
        for row in candidates:
            quote = row['text']
            if DIRECT_IDENTIFIER.search(quote):
                continue
            for clause in _SENTENCE_BOUNDARY.split(quote):
                numbers, _ = _quantity_mentions(unicodedata.normalize('NFKC', clause))
                matching = [item for item in numbers if item[2] in requested]
                if {item[2] for item in matching} != requested or not 0 < len(clause) <= 150:
                    continue
                body = f'주민은 “{clause.strip(" .,!?:")}”라고 기억했어요.'
                if _ASKS_QUANTITY_SCOPE.search(question) and any(item[3] is None for item in matching):
                    body += ' 이 말만으로는 질문하신 집계 단위까지 확인하기 어려워요.'
                return body, [row]
        return None

    def _price_detail(self, item, candidates, place, *, unique=False):
        item_mention = re.compile(rf'(?<![가-힣]){re.escape(item)}(?:을|를|은|는|이|가)?(?=\s|[,.!?]|$)')
        match = None
        for row in candidates:
            quote = unicodedata.normalize('NFKC', row['text'])
            if DIRECT_IDENTIFIER.search(quote) or _NEGATED_ACTION.search(quote):
                continue
            amounts, spans = _quantity_mentions(quote)
            for amount, (start, end) in zip(amounts, spans, strict=True):
                if amount[2] != '원' or not quote[end:].lstrip().startswith('짜리'):
                    continue
                supporting = [row]
                if not item_mention.search(quote):
                    if not _PRICE_FRAGMENT.fullmatch(quote[:start].strip()):
                        continue
                    prior = next((other for other in reversed(self.context(row, place=place, radius=2))
                                  if other['locator'] < row['locator'] and item_mention.search(other['text'])), None)
                    if prior is None:
                        continue
                    supporting.append(prior)
                money = quote[start:end]
                body = f'주민은 {item} 얘기에서 ‘{money}짜리’라고 말했어요.'
                if amount[5] or _UNCERTAIN.search(quote):
                    body = f'주민은 {item} 얘기에서 ‘{money}짜리’쯤이었다고 말했어요.'
                if not unique:
                    return body, supporting
                if match:
                    return None
                match = body, supporting
        return match

    def followup_candidates(self, question, place, exclude, limit=6):
        """Find additional scenes in a place and its linked interview continuations."""
        tagged = self._by_place.get(place_key(place), ())
        if not tagged:
            return []
        excluded = set(exclude)
        seen_episodes = {(row['collection'], memory) for ident in excluded
                         if (row := self.records.get(ident)) for memory in row['memory_ids']}
        ordered = self.find(question, [(place,)], limit=len(tagged), exclude=excluded, known_places=(place,))
        linked = {}
        for doc in tagged:
            for neighbor in self.context(self.records[doc['id']], place=place):
                if not neighbor['places'] and neighbor['id'] not in excluded:
                    linked[neighbor['id']] = neighbor
        without_construction = _CONSTRUCTION.search(question) and re.search(r'말고|빼고|제외', question)
        subject = place_key(place)
        independent, continuations = [], []
        for row in (*ordered, *linked.values()):
            text = row['text']
            content = re.sub(r'[^가-힣A-Za-z0-9]', '', place_key(text).replace(subject, ''))
            if (len(content) < 8 or text.lstrip().startswith(('[비공개]', '[청취불명]'))
                    or without_construction and (_CONSTRUCTION.search(text) or _RECORDED_YEAR.search(text))):
                continue
            episode = {(row['collection'], memory) for memory in row['memory_ids']}
            if episode & seen_episodes:
                continuations.append(row)
            else:
                independent.append(row)
        independent.sort(key=lambda row: not any(subject in place_key(item['text'])
                                                 for item in [row, *self.context(row, place=place)]))
        continuations.sort(key=lambda row: bool(row['places']))
        carry = continuations[:max(min(2, limit), limit - len(independent))]
        return independent[:limit - len(carry)] + carry

    def scene_candidates(self, question, place, excluded, limit=8):
        """Gather locally connected evidence windows, including untagged continuations."""
        key = place_key(place)
        tagged = self._by_place.get(key, ())
        anchors = {doc['id']: self.records[doc['id']] for doc in tagged}
        for row in self.records.values():
            if not row['places'] and key in place_key(row['text']):
                anchors[row['id']] = row
        windows = []
        excluded = set(excluded)
        for row in anchors.values():
            neighbors = self.context(row, place=place, radius=20, limit=12)
            group = [row, *neighbors[:5]]
            if not any(key in place_key(entry['text']) for entry in group):
                anchor = next((entry for entry in neighbors[5:] if key in place_key(entry['text'])), None)
                if anchor:
                    group.append(anchor)
            group.sort(key=lambda entry: entry['locator'])
            available = [entry for entry in group if entry['id'] not in excluded
                         and not entry['text'].startswith(('[비공개]', '[청취불명]'))]
            if not available:
                continue
            relevance = ' '.join(entry['text'] for entry in available)
            windows.append({'id': row['id'], 'text': relevance, 'topics': [place], 'rows': group})
        if _ATTENDANCE_MEMORY.search(question):
            question += ' 학교 다닐 다닌 학생 소풍 수업 졸업'
        ordered = rank(windows, question + ' ' + place, len(windows))
        used = set()
        selected = []
        for window in ordered:
            group = window['rows']
            ids = {entry['id'] for entry in group} - excluded
            if not ids - used or len(ids & used) > len(ids - used):
                continue
            selected.append(group)
            used.update(ids)
            if len(selected) == limit:
                break
        return selected

    def context(self, row, *, place=None, radius=6, limit=3):
        """Recover neighboring excerpts tied to the same memory and recording."""
        nearby = {}
        first, last = map(_clip_time, re.split('[–-]', row['locator']))
        row_places = {place} if place else set(row['places'])
        for ident in row['memory_ids']:
            for candidate in self._by_memory[(row['collection'], ident)]:
                if candidate['id'] == row['id']:
                    continue
                if row_places and not row_places.intersection(candidate['places']) and (not place or candidate['places']):
                    continue
                start, end = map(_clip_time, re.split('[–-]', candidate['locator']))
                distance = max(first - end, start - last, 0)
                if distance <= radius:
                    nearby[candidate['id']] = distance, candidate
        picked = sorted(nearby.values(), key=lambda item: (item[0], item[1]['locator']))[:limit]
        return [neighbor for _, neighbor in sorted(picked, key=lambda item: item[1]['locator'])]

    def unnamed_market_estimate(self, question, candidates):
        """Present a cautiously linked date span without assigning it a market name."""
        if not (_MARKET.search(question) and _YEAR_QUESTION.search(question) and _DISAPPEARANCE.search(question)):
            return None
        for row in candidates:
            if _MARKET_CONTEXT.search(row['text']) or not (estimate := _ESTIMATED_END.search(row['text'])):
                continue
            start, end = estimate['start'], estimate['end']
            if len(start) != len(end) or int(start) >= int(end):
                continue
            first, last = map(_clip_time, re.split('[–-]', row['locator']))
            anchor = None
            for neighbor in self.records.values():
                if neighbor['collection'] != row['collection'] or not _MARKET_CONTEXT.search(neighbor['text']):
                    continue
                nearby_first, nearby_last = map(_clip_time, re.split('[–-]', neighbor['locator']))
                distance = max(first - nearby_last, nearby_first - last, 0)
                if distance <= 24 and (anchor is None or distance < anchor[0]):
                    anchor = distance, neighbor
            if anchor:
                return (f'장터 이야기가 이어지는 녹취에서 주민은 {start}년에서 {end}년쯤 사라졌다고 어림잡았어요. '
                        '이 대목에는 정확한 날짜와 장터 이름이 나오지 않아요.', [row, anchor[1]])
        return None

    def date_excerpt(self, question, target, candidates):
        """Return a source-attributed date using the transcript's own event label."""
        event = resident_event_question(question)
        if not target or event not in ('timeline', 'completion', 'preparation', 'meeting', 'founding'):
            return None
        for row in candidates:
            text = row['text']
            years = [(year, kind, precision) for year, kind, precision, _ in _year_mentions(text)]
            if event == 'timeline':
                started = {int(year) for year in _PREPARATION_START.findall(text)}
                prepared = {year for year, kind, precision in years
                            if year in started and kind == 'preparation' and precision == 'exact'}
                completed = {year for year, kind, precision in years if kind == 'completion' and precision == 'exact'}
                if len(prepared) == len(completed) == 1:
                    preparation, = prepared
                    completion, = completed
                    if preparation < completion:
                        body = f'{_particle(target, "은", "는")} {preparation}년부터 준비해서 {completion}년에 완공했다고 해요.'
                        return body, row
                continue
            if event in {'preparation', 'completion'}:
                if place_key(target) not in place_key(text):
                    continue
                exact = {year for year, kind, precision in years if kind == event and precision == 'exact'}
                if event == 'preparation':
                    exact.intersection_update(map(int, _PREPARATION_START.findall(text)))
                if len(exact) == 1:
                    year, = exact
                    detail = f'{year}년부터 준비를 시작했다고' if event == 'preparation' else f'{year}년에 완공했다고'
                    return f'{_particle(target, "은", "는")} {detail} 해요.', row
                continue
            if event == 'meeting' and len(years) == 1 and _MEETING.search(text):
                (year, kind, precision), = years
                if kind == 'selection' and precision != 'decade':
                    timing = f'{year}년 무렵' if precision == 'approximate' else f'{year}년'
                    return (f'{_particle(target, "을", "를")} 준비하는 동안 회의도 했대요. 사업에 뽑힌 건 {timing}이라고 해요. '
                            '회의 날짜까지는 알기 어려워요.', row)
            if _CONSTRUCTION.search(question) and re.fullmatch(r'[12]\d{3}\s*년[.!? ]*', text):
                earlier = [neighbor['text'] for neighbor in self.context(row) if neighbor['locator'] < row['locator']]
                if linked := _year_mentions(text, earlier):
                    year, kind, _, _ = linked[0]
                    if kind == 'founding':
                        return f'{_particle(target, "은", "는")} {year}년에 세웠다는 이야기가 전해져요.', row
        return None

    def followup_citations(self, row, place, excluded):
        """Expose the adjacent evidence that ties a short story to its place."""
        nearby = [item for item in self.context(row, place=place) if item['id'] not in excluded]
        key = place_key(place)
        cited = [row]
        if not row['places']:
            for needs_tag in (False, True):
                extra = next((item for item in nearby if bool(item['places']) == needs_tag), None)
                if extra:
                    cited.append(extra)
        elif key not in place_key(row['text']):
            anchor = next((item for item in nearby if key in place_key(item['text'])), None)
            if anchor:
                cited.append(anchor)
        return cited

    def photo(self, place):
        return next(iter(self._photos_by_place.get(place_key(place), ())), None)

    @staticmethod
    def citation(row):
        return {'id': row['id'], 'title': f"{row['collection']} · {row['locator']}",
                'publisher': '기억이음 주민 인터뷰', 'url': '/asan/archive/e/' + row['id'],
                'locator': row['locator'], 'kind': 'interview'}

    def evidence_html(self, row):
        title = escape(row['collection'])
        locator = escape(row['locator'])
        quote = escape(row['text'])
        context = ''.join(f'<p>{escape(neighbor["locator"])} · {escape(neighbor["text"])}</p>'
                          for neighbor in self.context(row))
        if context:
            context = '<section><h2>같은 기억의 인접 발췌</h2>' + context + '</section>'
        return (f'<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" '
                f'content="width=device-width, initial-scale=1"><title>{title} · {locator}</title>'
                f'<main><p><a href="/asan/">아산1리 마을 안내</a></p><h1>{title}</h1>'
                f'<p>녹음 위치 {locator}</p><blockquote>{quote}</blockquote>'
                f'{context}<p>기억이음 아산1리 주민 인터뷰 발췌</p></main></html>')
