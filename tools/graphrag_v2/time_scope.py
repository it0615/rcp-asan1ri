"""Keep an observation tied to its source date before adding a reply to conversation memory."""

from datetime import date, datetime
import re
from zoneinfo import ZoneInfo

_QUOTES = re.compile(r"""“[^”]*”|‘[^’]*’|"[^"]*"|'[^']*'""")
_LIVE = re.compile(r"오늘|요즘|요새|현재|지금도|지금은|지금까지도|아직도|여전히|올해도|이번\s*(?:주말|주에)|지금\s*(?:가|찾아|어때|어떤|상태|영업|운영|상황|열려)")
_VISIT = re.compile(r"(?:찾아가|가\s*보|가|방문하)(?:면|더라도|도)|방문(?:한다면|할\s*때)|가볼\s*때|가게\s*되면")
_PAST = re.compile(r"(?:인터뷰|녹음|발언|기록|그)\s*(?:당시|때)|그\s*시절|그때|당시")
_REPORTED = re.compile(r"(?:라고|다고|다고도|다는)\s*(?:도\s*)?(?:말|했|적|기록|회고|밝|언급|쓴|한)|(?:쓴|말한|적은)\s*(?:말|뜻|표현|의미)")
_DIRECT = re.compile(r"실제(?:로)?\s*지금|지금(?:도|은).{0,28}(?:인가요|있나요|그대로|보나요|할까요|볼까요|맞나요|맞아|가능)")
_PAST_NOW = re.compile(r"(?:인터뷰|녹음|발언|구술|글|기록)?\s*(?:당시|그때)(?:의|에|에는|에서)?\s*(?:지금|현재|오늘)(?:도|은|의|이라는|이라고)?")
_OBSERVATION = r"(?:현장(?:에서)?\s*(?:확인|관측|관찰|측정)|(?:오(?:전|후)\s*\d+시(?:\s*\d+분)?\s*)?(?:기준|현재))"
_ONLY_GENERIC = {"찾은 자료에서 이 질문에 답할 근거를 확인하지 못했어요.", "자료를 찾지 못했어요.",
                 "일부 항목은 찾은 발췌에서 확인하지 못했어요."}
_UNCONFIRMED = "방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요."


_NEXT = re.compile(r"내일|모레|내년|(?:다다음|다음|차기)\s*(?:달|개월|주|장날|번|해|월요일|화요일|수요일|목요일|금요일|토요일|일요일)|(?:\d+|며칠)\s*(?:일|주|개월)?\s*(?:후|뒤)")
_DAY = re.compile(r"(?:(?P<year>\d{4})\s*년\s*)?(?P<month>\d{1,2})\s*월\s*(?P<day>\d{1,2})\s*일|(?P<iso>\d{4}-\d{2}-\d{2})")
_DIRECTION = re.compile(r"(?:어디|어느\s*(?:건물|전각|길|방향|쪽|문|입구)|어떤\s*길).{0,14}(?:앞|뒤|옆|쪽|건너|으로|로|위치|찾아가|가면|가야|들어가)|(?:위치|주소|찾아가는\s*길).{0,15}(?:어디|알려|어떻게)")
_VOLATILE = re.compile(r"혼잡|대기|줄(?:을|이)\s*(?:서|선|길)|열리|열려|운영|개방|통제|폐쇄|휴관|주차.{0,6}가능|볼\s*수")
_REPORT_END = re.compile(r"(?:말했|기록했|언급했|적었|썼|했)(?:었)?(?:나요|을까요|는지요?|어|니)[?.!\s]*$")


def _future_date(text, today):
    if _NEXT.search(text):
        return True
    for m in _DAY.finditer(text):
        try:
            when = date.fromisoformat(m["iso"]) if m["iso"] else date(
                int(m["year"] or today.year), int(m["month"]), int(m["day"]))
        except ValueError:
            continue
        if when > today:
            return True
    return False


def _request_scope(question, today):
    text = _QUOTES.sub("",question)
    text = re.sub(r"지금까지(?:의)?\s*(?:우리(?:가)?\s*)?(?:대화|답변|질문|이야기)|지금\s*(?:정리|요약|말한)", "", text)
    text = _PAST_NOW.sub("",text)
    if _DIRECTION.search(text) and not _VOLATILE.search(text):
        return None
    if _REPORTED.search(text) and _REPORT_END.search(text) and not _DIRECT.search(text):
        return None
    if _PAST.search(text) and re.search(r"했나|했을|였나|었나|있었|없었",text) and not _LIVE.search(text):
        return None
    if _future_date(text,today):
        return "future"
    if _VISIT.search(text):
        return "current"
    if _REPORTED.search(text) and not _DIRECT.search(text):
        return None
    return "current" if _LIVE.search(text) else None


def _observed_today(quote, today):
    if quote.get("kind") not in {"web","web_capture","public_catalog"}:
        return False
    text = quote["quote"]
    if re.search(r"예정|예상|계획|추정|전망", text):
        return False
    y, m, d = today.year, today.month, today.day
    day = rf"(?:{y}\s*년\s*0?{m}\s*월\s*0?{d}\s*일|{y}[./-]\s*0?{m}[./-]\s*0?{d})(?!\d)"
    if re.search(day + r"[\s,.(]*" + _OBSERVATION, text):
        return True
    observed = (quote.get("locator") or {}).get("observed_at")
    # A fetch, publication or revision timestamp alone dates the document only.
    if isinstance(observed,str):
        try:
            ts = datetime.fromisoformat(observed)
            observed_day = (ts.astimezone(ZoneInfo("Asia/Seoul")) if ts.tzinfo else ts).date()
        except ValueError:
            return False
        return observed_day == today and bool(re.search(_OBSERVATION,text))
    return False


def _source_wording(quote, is_current):
    kind = quote["kind"]
    if is_current:
        return f'오늘 날짜의 현장 기록에는 “{quote["quote"]}”라고 나와요.'
    if kind in {"audio","audio_public_excerpt"} and quote.get("role") == "resident":
        return f'인터뷰 당시 한 주민은 “{quote["quote"]}”라고 말했어요.'
    if kind in {"audio","audio_public_excerpt"}:
        return f'인터뷰 당시의 발화에는 “{quote["quote"]}”라는 말이 나와요.'
    if kind == "book" and quote.get("status") == "unreviewed":
        return f'해당 지면의 잠정 OCR 판독에는 “{quote["quote"]}”라고 나와요.'
    return f'해당 기록에는 “{quote["quote"]}”라고 나와요.'


def guard_current_status(question, items, unanswered, *, today=None):
    """Return grounded items and unresolved parts suitable for storage and rendering.

    Dates in present-status observations refer to Asan local time. A same-day
    observation documents that moment and does not predict a later visit.
    """
    today = today or datetime.now(ZoneInfo("Asia/Seoul")).date()
    requested = _request_scope(question,today)
    if not requested:
        return items, unanswered
    grounded, current_found, seen, historical_found = [], False, set(), False
    for item in items:
        for quote in item.get("quotes", ()):
            ident = quote.get("id")
            key = (ident, quote.get("quote"))
            if not ident or not key[1] or key in seen or not quote.get("kind"):
                continue
            seen.add(key)
            observed = requested == "current" and _observed_today(quote,today)
            current_found |= observed
            historical_found |= not observed
            grounded.append({**item, "answer":_source_wording(quote,observed),
                             "quotes":[quote], "evidence_ids":[ident],
                             "temporal_scope":"dated_observation" if observed else "source_context"})
    unresolved = [u for u in unanswered if u not in _ONLY_GENERIC]
    if not current_found or historical_found or _VISIT.search(_QUOTES.sub("",question)):
        limit = "그 방문 날짜에도 같은 상황일지는 이 자료만으로 확인하기 어려워요." if requested == "future" else _UNCONFIRMED
        if limit not in unresolved:
            unresolved.insert(0,limit)
    return grounded, unresolved
