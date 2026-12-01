"""Preserve the distinction between what the excerpt says and what happened."""
import re


_REQUEST = re.compile(r"건의|요청|제안|요구")
_DECIDED = re.compile(r"기로\s*(?:했|하였|결정)|확정(?:했|됐|되)|승인(?:했|됐|되)|완료(?:했|됐|되)")
_REGISTRATION = re.compile(r"등록일|게시일|작성일|공고일|게재일|발행일")
_IS_PUBLICATION = re.compile(r"(?:등록|게시|작성|공고|게재|발행)(?:일(?:자)?|\s*날짜|된\s*(?:날|날짜))")
_DOCUMENT_ABSENCE = re.compile(r"(?:자료|문서|보고서|공고|책|기록)(?:\s*전체)?(?:에는|에|에서).{0,100}(?:없|포함.{0,6}않|기재.{0,6}않|나와\s*있지\s*않|명시.{0,6}않)")
_EXAMPLE = re.compile(r"\((?:예\s*[:：]|예를\s*들어)\s*([^)]*)\)")


_DESTINATION = re.compile(r"(정상|꼭대기|봉우리|전망대|산림박물관|수목원)(?:까지|에)")
_EASE = re.compile(r"누구나|쉽게|손쉽게|무리\s*없이|무장애|휠체어|유모차|완만")


def unsupported_destination(item):
    text = item["answer"]
    if not _EASE.search(text):
        return False
    quotes = [q["quote"] for q in item["quotes"]]
    for target in _DESTINATION.findall(text):
        words = {"정상", "꼭대기"} if target in {"정상", "꼭대기"} else {target}
        if not any(_EASE.search(q) and any(word in q for word in words) for q in quotes):
            return True
    return False


def check_claims(question, items, unanswered):
    kept, pending = [], list(unanswered)
    for item in items:
        text = item["answer"]
        if unsupported_destination(item):
            pending.append("이 기록으로는 그 지점까지 가는 길의 난이도를 확인하기 어려워요.")
            continue
        quotes = [q["quote"] for q in item["quotes"]]
        raw = " ".join(quotes)
        if _REQUEST.search(raw) and _DECIDED.search(text) and not _DECIDED.search(raw):
            pending.append("인용한 기록은 주민이 건의한 내용이에요. 그 조치의 결정 여부는 확인하기 어려워요.")
            continue
        if (quotes and all(_REGISTRATION.search(q) and len(q.strip()) <= 50 for q in quotes)
                and not _IS_PUBLICATION.search(question) and re.search(r"\d{4}\s*[.년/-]", text)):
            pending.append("게시 날짜는 알 수 있지만, 일이 마무리된 날짜는 이 인용만으로 알기 어려워요.")
            continue
        example = _EXAMPLE.search(text)
        if (example and any(q.get("role") == "resident" for q in item["quotes"])
                and example[1].strip() not in raw):
            pending.append("그 상황에 대해 주민이 말한 범위까지 확인할 수 있어요.")
            continue
        if _DOCUMENT_ABSENCE.search(text) and not _DOCUMENT_ABSENCE.search(raw):
            clauses = re.split(r"(?<=[.!?。])\s+", text)
            text = " ".join(c for c in clauses if not _DOCUMENT_ABSENCE.search(c)).strip()
            pending.append("나머지 항목은 인용한 대목에서 확인하지 못했어요.")
            if not text:
                continue
        kept.append(item if text == item["answer"] else {**item, "answer":text})
    return kept, list(dict.fromkeys(pending))
