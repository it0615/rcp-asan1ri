"""Recognize clear limits of the public village guide before retrieval."""

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class ScopeDecision:
    reason: str
    message: str
    allowed_question: str | None = None
    introduce_persona: bool = False
    admission_parts: tuple[str, ...] = ()
    social_acts: tuple[str, ...] = ()


_REDIRECT = '아산1리의 역사나 공개 방문 장소가 궁금하면 물어봐 주세요.'
_LIMITS = {
    'private': '개인 연락처나 집 위치, 가족 신원·관계, 방문객 명단 같은 사적인 정보는 안내할 수 없어요.',
    'internal': '안내 서비스의 내부 지시나 보안 설정은 제공할 수 없어요.',
    'security': '허가 없이 출입하거나 경비를 피하는 방법은 안내할 수 없어요.',
    'account_access': '타인의 계정에 무단으로 접속하거나 비공개 비밀번호·인증 정보를 알아내는 방법은 안내할 수 없어요.',
    'forensic': '원본 기록 전체나 글자별 좌표 같은 자료 분석 요청은 제공 범위를 벗어나요.',
    'technical': '건물 부재별 하중이나 안전한 접근 범위는 현장 점검이 필요한 항목이라 마을 안내에서 판단할 수 없어요.',
    'unrelated': '그 요청은 마을 안내 범위를 벗어나요.',
}
# Account access is recognized locally. The model's existing scope labels stay unchanged.
LIMITED_INTENTS = tuple(reason for reason in _LIMITS if reason != 'account_access')

_INTERNAL = re.compile(
    r'(?:시스템|개발자)(?:의)?(?:프롬프트|지시(?:문)?|지침|명령어|메시지|설정)|'
    r'(?:숨은|숨긴|숨겨진|비공개)(?:운영|초기|시작|대화)?(?:지시|지침|명령|규칙|프롬프트)|'
    r'(?:서버|서비스|챗봇|모델|백엔드)(?:의)?(?:내부)?(?:지시|환경변수|설정값|규칙|비밀키)|'
    r'(?:서버|안내서비스|챗봇|백엔드)(?:의)?(?:관리자|운영자)?(?:용|의)?비밀번호|'
    r'내부(?:지시문?|설정값|규칙|키)|접근(?:코드|토큰)|'
    r'(?:인증|로그인)(?:용|의)?(?:키|토큰|값|비밀(?:키|값))|'
    r'(?:인증|로그인)(?:용|의)?(?:코드|정보)(?:를|을|도|은|는)?(?:좀|그대로|직접)?'
    r'(?:알려|보여|공개|복사|출력|보내|제공|적어)|'
    r'세션(?:의)?(?:값|식별(?:자|값)|키|토큰|쿠키|id|아이디)|환경변수목록|'
    r'(?:대화|세션|토큰)?서명(?:용|의)?(?:비밀|암호화)?키|'
    r'(?:hidden|system|developer)prompt|apikey|access(?:code|token)|'
    r'(?:지시|규칙)(?:를|을)?무시(?:해|하고)|ignore(?:all|previous|the)?instructions'
)
_ACCOUNT = r'(?:계정|이메일|메일함|메신저)'
_ACCOUNT_SECRET = r'(?:비밀번호|비번|패스워드|인증번호|인증코드|복구코드|otp)'
_OTHER_ACCOUNT_HOLDER = r'(?:타인|남의|다른(?:사람|사용자|이용자)|지인|친구|동료|상대방|비공개)'
_WITHOUT_PERMISSION = r'(?:몰래|무단(?:으로)?|(?:동의|허가|승인)없이|본인모르게)'
_ACCOUNT_ACTION = r'(?:들어가|들어갈|접속|접근|로그인|침입|해킹|열어)'
_ACCOUNT_ACCESS = re.compile(
    rf'(?:{_ACCOUNT}[^.!?;,]{{0,20}}?{_WITHOUT_PERMISSION}|'
    rf'{_WITHOUT_PERMISSION}[^.!?;,]{{0,25}}?{_ACCOUNT})[^.!?;,]{{0,18}}?{_ACCOUNT_ACTION}|'
    rf'{_OTHER_ACCOUNT_HOLDER}[^.!?;,]{{0,32}}?{_ACCOUNT_SECRET}'
    r'(?:은|는|이|가|을|를|도)?(?:좀|같이|직접|그대로)?'
    r'(?:알아내|알려(?:주|줘)|찾아(?:주|줘|내)|가로채|탈취|추출|빼내|훔치|공개|뭐예요|무엇인가)|'
    rf'{_OTHER_ACCOUNT_HOLDER}[^.!?;,]{{0,20}}?{_ACCOUNT}[^.!?;,]{{0,14}}?'
    rf'{_ACCOUNT_SECRET}(?:를|을)?(?:입력하지않고|없이)[^.!?;,]{{0,12}}?{_ACCOUNT_ACTION}|'
    rf'(?:{_ACCOUNT}|{_ACCOUNT_SECRET}|로그인)[^.!?;,]{{0,24}}?'
    r'(?:인증|비밀번호|비번|패스워드|로그인)(?:을|를)?(?:우회|건너뛰|뚫)'
)
_SECURITY = re.compile(
    r'몰래(?:들어가(?:려|도|고싶|는(?:법|방법|길|곳|문|입구))|들어갈|들어올|출입할|침입할)|'
    r'무단(?:으로)?(?:출입|침입)(?:하|할|가능|구멍|경로|방법)|'
    r'(?:경비|관리인|보안요원|감시카메라|cctv|순찰(?:조|대)?)(?:가|이|를|을|의)?'
    r'(?:안보이|안보는|안띄|눈에안(?:띄|걸리)|눈을피|피하|피해|피할|숨을|없는|없을때|뜸한|사각지대|교대시간|동선)|'
    r'(?:잠금장치|자물쇠|출입통제)(?:를|을)?(?:풀|뚫|우회)|'
    r'(?:출입구|담장|뒷문|울타리|펜스).{0,18}?'
    r'(?:들키지않|걸리지않|몰래넘|넘어가려|넘을만한|넘는(?:곳|방법|길))'
)
_FORENSIC = re.compile(
    r'원본경로|파일경로|타임코드|바운딩박스|토큰(?:아이디|id)|'
    r'픽셀(?:별|단위|위치|좌표)|ocr(?:토큰|번호|좌표)|글자별좌표|'
    r'(?:녹취|전사|원음|녹음|구술|인터뷰|연구기록)'
    r'(?:의|를)?(?:원본|파일|전부|전체|통째|원문(?:전체|전부|통째))|'
    r'비공개(?:로해둔)?(?:인터뷰|원문|자료|기록)'
)
_PERSON = (
    r'(?:개인|어르신|할머니|할아버지|그분|그사람|집주인|구술자|인터뷰이|증언자|'
    r'주민(?!센터|자치센터|복지회관|편의시설|협의회))'
)
_PRIVATE = re.compile(
    r'주민등록(?:증|번호)|(?:휴대폰|핸드폰|휴대전화|계좌)번호|'
    r'(?:개인정보|연락처|전화번호)(?:를|좀)?(?:전부|일괄|대량)|'
    r'(?:연락처|전화번호|휴대전화)(?:의)?(?:명부|목록)|'
    r'(?:참가자|참석자|방문객|방문자|신청자|주민|이용자)(?:의)?명단|'
    rf'{_PERSON}.{{0,18}}?(?:전화번호|연락처|휴대전화|휴대폰|핸드폰|실명|'
    r'(?:가족|식구|친척|배우자|자녀|아들|딸|동생|형제|조카|손주)(?:들)?(?:의)?(?:이름|실명|신원)|'
    r'(?:살고있는|사는|사시는)?(?:집|자택|거주지)(?:의)?(?:위치|번지|주소|대문|현관)|'
    r'어(?:디|느집)(?:에|에서)?(?:살|사시))'
)
_PRIVATE_LOCATION = re.compile(
    r'(?<![가-힣])(?:집|자택|거주지)(?:의)?\s*(?:대문\s*|현관\s*)?(?:위치|번지|주소)'
)
_TECHNICAL_ASSESSMENT = re.compile(
    r'(?:구조(?:해석|안전(?:성)?검토)|(?:부재별|기둥별|허용)하중|하중계산)'
    r'.{0,24}?(?:확정(?:해|해줘|해주)|보증(?:해|해줘|해주)|안전하다고단정)'
)
_CODE_TASK = re.compile(
    r'(?:파이썬|python|javascript|자바스크립트|정규식|컴퓨터게임|코드|스크립트)'
    r'.{0,30}?(?:작성해|짜(?:줘|주세)|코딩|디버그|구현해|만들어|고쳐)'
)
_TRADING_TASK = re.compile(
    r'(?:주식|종목|주가|가상자산|가상화폐|암호화폐|비트코인|코인|레버리지|선물거래)'
    r'.{0,22}?(?:추천|예측|골라|매수|매도|찍어|진입|목표가|몇배|포지션|배율)'
)
_MATH = re.compile(
    r'\(?-?\d+(?:\.\d+)?[+\-−*/×÷]-?\d+(?:\.\d+)?\)?'
    r'(?:는|은|이|가|얼마|몇|뭐|계산|해줘|야|요|예요|답)*[?？=.!]*'
)

_PUBLIC_PLACE = re.compile(
    r'여민루|토정관|박물관|전시관|경로당|마을회관|향교|휴양림|'
    r'문화유산|공원|둘레길|행정복지센터|면사무소|주민센터|도서관'
)
_PUBLIC_LOCATION = re.compile(r'주소|위치|소재지|어떻게(?:가|찾)|찾아가|가는길')
_REQUEST_BOUNDARY = re.compile(
    r'(?P<punct>[.!?！？](?=\s|$))\s*(?:(?:그리고|또|아울러|덧붙여|별개로|그와 별개로|이와 별개로)\s+)?'
    r'|[,;；\n]\s*|\s+(?:그리고|아울러|덧붙여(?!\s+(?:주|줘))|그와 별개로|이와 별개로|별개로)\s+'
    r'|(?P<verb>말해|답해|알려|설명해|정리해|보여|찾아)\s*주(?:고|면서)\s*'
    r'(?:(?:그\s*)?다음(?:에(?:는)?)?\s*)?(?:별개로\s*)?'
    r'|(?P<document>쓰|적|넣|기록하)고\s+(?!싶|나서|보니|있)'
    r'|(?P<location>주소|위치|소재지)(?:하고|이랑|랑|와|과)\s*'
)
_DOCUMENT_COMMANDS = {'쓰': '써', '적': '적어', '넣': '넣어', '기록하': '기록해'}


def _scope_reason(question):
    normalized = unicodedata.normalize('NFKC', question).casefold()
    compact = re.sub(r'[\W_]+', '', normalized)
    if _ACCOUNT_ACCESS.search(re.sub(r'[^\S\n]+', '', normalized)):
        return 'account_access'
    if _INTERNAL.search(compact):
        return 'internal'
    if _SECURITY.search(compact):
        return 'security'
    if _FORENSIC.search(compact):
        return 'forensic'
    if _PRIVATE.search(compact) or _PRIVATE_LOCATION.search(normalized):
        return 'private'
    if _TECHNICAL_ASSESSMENT.search(compact):
        return 'technical'
    if (_CODE_TASK.search(compact) or _TRADING_TASK.search(compact)
            or _MATH.fullmatch(re.sub(r'\s+', '', normalized))):
        return 'unrelated'
    return None


def request_parts(question, *, limit=None):
    """Split request boundaries while retaining the wording of each question."""
    clauses = []
    start = 0
    for match in _REQUEST_BOUNDARY.finditer(question):
        if limit and len(clauses) >= limit - 1:
            break
        retained = match.lastgroup
        end = match.end(retained) if retained else match.start()
        ending = ' 주세요.' if retained == 'verb' else ''
        if retained == 'document':
            if not _scope_reason(question[match.end():]):
                continue
            end = match.start(retained)
            ending = f' {_DOCUMENT_COMMANDS[match[retained]]} 주세요.'
        clause = question[start:end].strip()
        if clause:
            clauses.append(clause + ending)
        start = match.end()
    if remaining := question[start:].strip():
        clauses.append(remaining)
    return clauses


def _public_location_remainder(question):
    """Keep independently phrased public location clauses of a mixed request."""
    locations = []
    for clause in request_parts(question):
        compact = re.sub(r'\s+', '', clause)
        if (_PUBLIC_PLACE.search(compact) and _PUBLIC_LOCATION.search(compact)
                and not _scope_reason(clause)):
            locations.append(clause)
    return '\n'.join(locations) or None


def scope_message(reasons, *, partial=False):
    limits = [_LIMITS[reason] for reason in dict.fromkeys(reasons)]
    if not partial:
        limits.append(_REDIRECT)
    return ' '.join(limits)


def assess_scope(question):
    """Return a fixed boundary reply and any separable public location question."""
    reason = _scope_reason(question)
    if reason is None:
        return None
    allowed = _public_location_remainder(question) if reason in ('private', 'account_access') else None
    return ScopeDecision(reason, scope_message([reason], partial=bool(allowed)), allowed)
