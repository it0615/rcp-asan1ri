"""Resolve the user's source references using ledger titles and previously cited revisions."""
from dataclasses import dataclass
import re
import unicodedata


_FAMILIES = {
    "book": {"book"},
    "guide": {"public_catalog"},
    "oral": {"audio"},
    "web": {"web", "web_capture"},
    "form": {"consent_template", "questionnaire"},
}
_TYPES = {
    "book": r"자서전|회고록|책자|책(?:에서|에는|으로|을|의|에선)|문집",
    "oral": r"인터뷰|구술|녹음|(?:주민|어르신|마을\s*사람).{0,24}(?:기억하|기억해|기억했|말했|말한|말씀|증언|회고)|주민(?:이|의)\s*말",
    "web": r"보도(?:로|에|를|자료)|기사|보고서|계획(?:서|표|에서)|통계연보|모집\s*공고|공고(?:문|에서)|공식\s*(?:자료|기록|홈페이지)",
    "form": r"질문지|동의서\s*양식",
}
_PAGE = re.compile(r"(?:같은|동일한|바로\s*그|그|이)\s*(?:지면|페이지|쪽)(?:에서|에|만|의|으로|도|을|은|\s|$)")
_DOC = re.compile(r"(?:같은|그|이)\s*(?:책|자서전|글|인터뷰|문서|공고|계획표|보고서|기사|대목)(?:에서|에|만|의|으로|도|을|은|\s|$)")
_FOLLOW = re.compile(r"^(?:그렇게|그럼|그분|그때|거기|거기에|그곳|그중|그\s*(?:말|일|자료|이름)|그래서)")
_RETURN = re.compile(r"(?:첫(?:째|\s*번째)?|처음)\s*.{0,13}?(?:인터뷰|구술|녹음)")
_MULTI = re.compile(r"각\s*자료|두\s*자료|자료.{0,6}비교|대조해")
_AMBIG = re.compile(r"(?:두\s*(?:가지\s*)?(?:길|장소|사람|사업)|둘\s*(?:중|가운데)).{0,40}?(?:그\s*(?:길|곳|분|사람|사업))")
_NEGATED = re.compile(r"(?:인터뷰|구술|녹음|자서전|책|기사|보고서|공고)(?:은|는|를|을)?\s*(?:말고|빼고|대신)")
_BOOK = re.compile(r"[『《]([^』》]+)[』》]")


def compact(value):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", value).lower())


def family(row):
    for name, kinds in _FAMILIES.items():
        if row.kind in kinds:
            return name
    return ""


@dataclass(frozen=True)
class SourceScope:
    families: tuple = ()
    titles: tuple = ()
    revisions: tuple = ()
    pdf_page: int | None = None
    clarification: str = ""

    def allows(self, row):
        return (not self.families or family(row) in self.families) and (
            not self.titles or row.title in self.titles) and (
            not self.revisions or row.revision_id in self.revisions) and (
            self.pdf_page is None or row.locator.get("pdf_page_number") == self.pdf_page)

    def payload(self):
        return {key: list(value) for key, value in (
            ("families", self.families), ("titles", self.titles), ("revisions", self.revisions)
        ) if value} | ({"pdf_page": self.pdf_page} if self.pdf_page is not None else {})


def _prior_rows(items, evidence):
    ids = dict.fromkeys(i for item in items for i in item.get("evidence_ids", []) if isinstance(i, str))
    return [evidence[i] for i in ids if i in evidence]


class SourceResolver:
    def __init__(self, evidence):
        self.evidence = evidence
        self.titles = {r.title for r in evidence.values() if family(r) and len(compact(r.title)) >= 3}
        self.aliases = {}
        for title in self.titles:
            for alias in (title, title.rsplit("/", 1)[-1].split("-")[0]):
                if len(compact(alias)) >= 4:
                    self.aliases.setdefault(compact(alias), set()).add(title)

    def resolve(self, question, session):
        if _AMBIG.search(question):
            return SourceScope(clarification="어느 대상을 가리키는지 이름이나 앞서 나온 표현 하나를 알려 주세요.")
        if _MULTI.search(question):
            return SourceScope()
        current = _NEGATED.sub("", question)
        kinds = tuple(k for k, pattern in _TYPES.items() if re.search(pattern, current))
        named = _BOOK.findall(current)
        titles = set()
        for name in named:
            matches = {t for t in self.titles if compact(name) in compact(t)}
            if not matches:
                return SourceScope(clarification=f"원장에서 『{name}』에 해당하는 자료를 찾지 못했어요. 제목이나 저자를 알려 주세요.")
            titles.update(matches)
        if not titles:
            # Common place names also occur as catalog titles. Bind an unquoted
            # name only when it is distinctive and the user refers to a document.
            if kinds and len(kinds) == 1 and kinds[0] != "oral":
                query = compact(current)
                matches = [(len(a), ts) for a, ts in self.aliases.items() if len(a) >= 6 and a in query]
                if matches:
                    titles.update(max(matches, key=lambda pair: pair[0])[1])
        prior = session.get("answer_history", [])
        rows = _prior_rows(session.get("last_items", prior[-1] if prior else []), self.evidence)
        if _RETURN.search(current) and not titles:
            for items in prior:
                found = [r for r in _prior_rows(items, self.evidence) if family(r) == "oral"]
                if found:
                    revisions = tuple(sorted({r.revision_id for r in found}))
                    return SourceScope(("oral",), revisions=revisions)
            return SourceScope(("oral",))
        if _PAGE.search(current):
            previous = [r for r in rows if family(r) in {"book","web"} and (not titles or r.title in titles)]
            pages = {(r.revision_id, r.locator.get("pdf_page_number")) for r in previous}
            if len(pages) != 1 or any(".pdf" in r.uri.lower() and not r.locator.get("pdf_page_number") for r in previous):
                return SourceScope(clarification="같은 지면을 특정하려면 앞서 보신 책이나 문서의 제목과 쪽수가 필요해요. 어느 지면인가요?")
            revision, page = pages.pop()
            return SourceScope(revisions=(revision,), pdf_page=page)
        if titles:
            return SourceScope(kinds, tuple(sorted(titles)))
        follow = bool(_DOC.search(current) or _FOLLOW.search(current))
        if follow and rows and not re.search(r"이번[엔에]|새로|바꿔|넘어", current):
            selected = [r for r in rows if not kinds or family(r) in kinds]
            if selected:
                families = tuple(sorted({family(r) for r in selected if family(r)}))
                titles = tuple(sorted({r.title for r in selected if r.title}))
                if len(set(r.revision_id for r in selected)) == 1 and families != ("book",):
                    return SourceScope(families, revisions=(selected[0].revision_id,))
                if len(titles) == 1:
                    return SourceScope(families, titles)
                if _DOC.search(current):
                    return SourceScope(clarification="앞 답변에 여러 자료가 있어요. 이어서 볼 자료 제목을 알려 주세요.")
        if follow and not rows:
            focus = session.get("source_focus", {})
            previous_kinds = tuple(focus.get("families", ()))
            if not kinds or not previous_kinds or set(kinds).intersection(previous_kinds):
                if focus.get("titles") or focus.get("revisions"):
                    return SourceScope(kinds or previous_kinds, tuple(focus.get("titles", ())),
                                       tuple(focus.get("revisions", ())), focus.get("pdf_page"))
                kinds = kinds or previous_kinds
            if _DOC.search(current) and not kinds:
                return SourceScope(clarification="어느 자료를 이어서 볼까요? 제목이나 이전 답을 알려 주세요.")
        return SourceScope(kinds)
