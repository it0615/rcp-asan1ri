"""Resolve export requests against already accepted answers in a conversation."""
import csv
import io
import json
import re


_FORMAT = re.compile(r"(?<![a-z0-9_])(csv|json)(?![a-z0-9_])|마크다운\s*표|(?<![가-힣])표(?:로|에|를|\s*형식)", re.I)
_NUMBERS = "영 한 두 세 네 다섯 여섯 일곱 여덟 아홉 열".split()
_NUMBER = r"(?:\d+|열\s*(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉)?|첫|한|두|세|네|다섯|여섯|일곱|여덟|아홉)"
_ORDINAL = re.compile(
    rf"(?<![\w])({_NUMBER})\s*(?:번째|째|번)(?:로|에)?\s*(?:답|응답|질문|대화|턴|알려\s*준|들려\s*준|설명한|말해\s*준)"
    r"|(?<![가-힣])(첫)\s*(?:답|응답|질문|턴)"
)
_REFERENCE = re.compile(r"방금|직전|마지막|앞서|아까|이전|앞의|앞선|두\s*답|(?:그|이|위|같은)\s*(?:답|내용|결과|자료)|답변?만")
_ACTION = re.compile(r"바꿔|바꾸|변환|내보내|저장|옮겨|만들|만드|그대로|파일|담아|담기|출력|정리|표로|포맷|기록해")
_NEW_FACT = re.compile(r"추가(?:로|해|하|할|해서|하고)|새(?:로|로운|\s*자료|\s*내용)|찾[아고]|찾는|조사|알아보|알아내|확인해|검증해|어디|무엇|누가|얼마|언제|맞는지|인가요|있나요|이유를\s*(?:찾|설명|알려)")
_NO_NEW_FACT = re.compile(
    r"(?:새(?:로|로운)?\s*)?(?:(?:내용|자료|정보|사실|검색)(?:을|를|은|는)?\s*)?"
    r"(?:더\s*)?(?:찾|검색하|조사하|추가하|알아보|확인하|검증하)지\s*(?:말고|말아|마세요|마|않고)"
    r"|(?:새(?:로|로운)?\s*)?(?:검색|조회|조사|추가)\s*없이"
)
_ITEM = re.compile(rf"(?<![가-힣\d])({_NUMBER})\s*(?:번째|째|번)\s*(?:항목|행|줄)")
_COUNT = re.compile(rf"(?<![가-힣\d])({_NUMBER})\s*(?:항목|줄|데이터\s*행|행)(?:으로|만|을|씩|\s|[.,?!]|$)")
_WORD = r"[\w가-힣-]+"
_COLUMNS = re.compile(rf"({_WORD}(?:\s*[,·|/]\s*{_WORD})+)(?:\s+이렇게)?\s*(?:{_NUMBER}\s*)?(?:개의?\s*)?(?:열|컬럼|필드|키)")
_ALIAS = {"모임일": ("모이는 날", "모임 날짜", "모임 일시", "모임일"), "날짜": ("일자", "날짜"),
          "회비": ("회비", "월회비")}
_MONEY = re.compile(r"(?:매월\s*)?\d[\d,]*(?:\.\d+)?\s*(?:만\s*|천\s*)?원")
_DATE = re.compile(r"(?:(?:매월|매달|\d{2,4}[ \t]*년)\s*)?(?:\d{1,2}[ \t]*월\s*)?\d{1,2}[ \t]*일(?:\s*(?:(?:오전|오후|저녁)\s*)?\d{1,2}[ \t]*시(?:\s*(?:반|\d{1,2}[ \t]*분))?)?")


def format_name(question):
    match = _FORMAT.search(question)
    return (match[1].lower() if match[1] else "table") if match else None


def conversion_only(question, fmt):
    if not fmt or _NEW_FACT.search(_NO_NEW_FACT.sub("", question)):
        return False
    if _REFERENCE.search(question) or _ORDINAL.search(question):
        return True
    # An elliptical standalone instruction such as "JSON으로 바꿔 줘" refers to
    # the last answer. A new factual question merely asking for a format does not.
    prefix = question[:_FORMAT.search(question).start()].strip()
    return not prefix and bool(_ACTION.search(question)) and len(question) < 35


def _number(text):
    text = text.strip().replace(" ", "")
    if text.isdigit():
        return int(text)
    if text == "첫":
        return 1
    if text.startswith("열") and len(text) > 1:
        return 10 + _NUMBERS.index(text[1:])
    return _NUMBERS.index(text)


def _prior(question, session):
    history = session.get("answer_history", [])
    ordinal = _ORDINAL.search(question)
    if ordinal:
        index = _number(ordinal[1] or ordinal[2])
        if 0 < index <= len(history):
            return history[index - 1], f"{index}번째 답에 변환할 검증 항목이 없습니다."
        return [], f"대화 기록에 {index}번째 답이 없습니다."
    if re.search(r"두\s*답", question):
        if len(history) >= 2 and all(history[-2:]):
            return history[-2] + history[-1], ""
        return [], "앞선 두 답에서 각각 검증된 항목이 필요합니다."
    if re.search(r"아까|앞서", question) and len(history) > 1 and not re.search(r"직전|마지막|방금", question):
        return [], "변환하려는 답이 몇 번째 답인지 알려 주세요."
    return session.get("last_items", history[-1] if history else []), "직전 답에 변환할 검증 항목이 없습니다."


def _single(values):
    distinct = list(dict.fromkeys(v.strip() for v in values if v and v.strip()))
    return distinct[0] if len(distinct) == 1 else ""


def _field(column, items):
    if column in {"근거", "출처", "인용", "evidence_ids"}:
        return " / ".join(dict.fromkeys(f"{q['id']} {q['quote']}" for i in items for q in i["quotes"]))
    answers = [i["answer"] for i in items]
    if column in {"답", "답변", "내용", "answer"}:
        return " / ".join(answers)
    labels = _ALIAS.get(column, (column,))
    label = "(?:" + "|".join(re.escape(value) for value in labels) + ")"
    named = re.compile(r"(?<![가-힣\w])" + label + r"\s*[:：]\s*(.*?)(?=(?:[,;]\s*|\s+)[가-힣\w ]{1,14}\s*[:：]|$)")
    explicit = [match[1] for answer in answers for match in named.finditer(answer)]
    if explicit:
        return _single(explicit)
    # Narrow, literal projections from the accepted answer only. A column with
    # two conflicting values or no supported representation is unresolved.
    if column in {"회비", "금액", "가격", "비용"}:
        pattern = _MONEY
        cues = {"회비": r"회비|내는 돈|거출", "가격": r"가격|값|판매가",
                "금액": r"금액|가격|비용|회비|요금", "비용": r"비용|요금"}[column]
    elif column in {"모임일", "날짜", "일시"}:
        pattern = _DATE
        cues = r"모임|모이|모여|모였|개최|만나" if column == "모임일" else r"날짜|일시|일자"
    else:
        return ""
    values = [match[0] for answer in answers
              for clause in re.split(r"[.;!?]|(?<!\d),|,(?!\d)", answer)
              if re.search(cues, clause) for match in pattern.finditer(clause)]
    return _single(values)


def prepare_export(question, fmt, session):
    """Return original items, an optional clarification, and projected artifact fields."""
    items, missing = _prior(question, session)
    if not items:
        return [], missing, {}
    selected = _ITEM.search(question)
    if selected:
        index = _number(selected[1])
        if not 0 < index <= len(items):
            return [], f"지정한 답에 {index}번째 검증 항목이 없습니다.", {}
        items = [items[index - 1]]
    count_match = _COUNT.search(question)
    count = _number(count_match[1]) if count_match else None
    field_request = re.sub(r"(?:만들고|해주고|하고|바꾸고|옮기고|주세요|줘요|주고)\s*,", " ", question)
    column_match = _COLUMNS.search(field_request)
    if not column_match:
        if count is not None and count != len(items):
            return [], f"지정한 답에는 검증된 항목이 {len(items)}개 있습니다. 어느 항목을 사용할지 알려 주세요.", {}
        return items, "", {}
    columns = [s.strip() for s in re.split(r"[,·|/]", column_match[1])]
    groups = [items] if count == 1 else [[item] for item in items]
    if count is not None and len(groups) != count:
        return [], f"지정한 답의 항목 수가 요청한 {count}개와 다릅니다.", {}
    rows = [{column: _field(column, group) for column in columns} for group in groups]
    missing = [column for column in columns if any(not row[column] for row in rows)]
    if missing:
        return [], f"지정한 답에서 {', '.join(missing)} 값을 하나로 확인할 수 없습니다.", {}
    if fmt == "table":
        return items, "", {"table": rows}
    if fmt == "json":
        return items, "", {"file": {"format": fmt, "media_type": "application/json",
                                     "content": json.dumps(rows, ensure_ascii=False, indent=2) + "\n"}}
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return items, "", {"file": {"format": fmt, "media_type": "text/csv", "content": stream.getvalue()}}
