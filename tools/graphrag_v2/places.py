"""Select existing passages from explicit, directional descriptions of a landmark."""
from collections import defaultdict
import re


_SPATIAL = re.compile(
    r"(?<![가-힣])(?P<anchor>[가-힣0-9]{2,22}?)\s+(?P<direction>앞|옆|뒤|맞은편|건너편)"
    r"(?:쪽)?\s*(?:에(?:는|도)?|으로는)\s+"
    r"(?P<name>[가-힣]{2,14}?)(?:라는\s+(?:문|누각|건물|정자|시설|다리|탑|바위|우물|공원))?"
    r"(?:이|가)\s+(?:남아\s*|서\s*|위치해\s*)?있(?:다|습니다)(?=[.?!\s]|$)"
)
_QUERY = re.compile(r"(?<![가-힣])([가-힣0-9]{2,22}?)\s+(앞|옆|뒤|맞은편|건너편)")
_FOLLOW = re.compile(r"^\s*(?:그|이)\s*(?:문|건물|다리|탑|정자|시설|공원|누각|바위|우물|곳)(?:[은는의이을에도]|\s|$)")
_GENERIC = {"정문", "학교", "건물", "마을", "도로", "입구", "길가", "동네"}
_KINDS = {"web", "public_catalog", "book"}
_PAST = re.compile(r"옛날|과거|무슨\s*곳|무슨\s*일|역사|쓰이|쓰였|용도|역할")
_STRUCTURE = re.compile(r"생김새|생겼|모양|위쪽|지붕|건축|형태")
_EXPLAIN = re.compile(r"관청|출입|역할|용도|쓰였|사용|세웠|지었|세워|지어|머물|쉬던")
_SHAPE = re.compile(r"마루|지붕|기둥|모양|구조|형태|위층|건축")


def _mentions(name, text):
    # Exclude road names or longer names starting with the same characters.
    return re.search(r"(?<![가-힣])" + re.escape(name) + r"(?:은|는|이|가|를|을|의|에|만|라고|이라고|라는|예요|이에요|입니다|이다)?(?![가-힣])", text)


class PlaceLookup:
    def __init__(self, evidence):
        self.rows = [row for row in evidence.values() if row.kind in _KINDS]
        self.evidence = evidence
        self.links = defaultdict(list)
        self.names = set()
        for row in self.rows:
            for match in _SPATIAL.finditer(row.text):
                anchor, direction, name = match.group("anchor", "direction", "name")
                if anchor in _GENERIC or name in _GENERIC:
                    continue
                self.links[anchor, direction].append((name, row))
                self.names.add(name)

    def resolve(self, question, prior_items=(), *, allows=lambda row: True, limit=4):
        """Return source rows to prepend to retrieval. A missing or ambiguous relation returns []."""
        if limit < 1:
            return []
        links = [(name, row) for key in _QUERY.findall(question)
                 for name, row in self.links.get(key, ()) if allows(row)]
        names = {name for name, _ in links}
        if not names and _FOLLOW.search(question):
            for item in prior_items:
                cited = [self.evidence[i] for i in item.get("evidence_ids", []) if i in self.evidence]
                for name in self.names:
                    if _mentions(name, item.get("answer", "")) and any(
                            allows(r) and (_mentions(name, r.title) or _mentions(name, r.text)) for r in cited):
                        names.add(name)
        if len(names) != 1:
            return []
        name, = names
        witnesses = [row for _, row in links]
        feature = _STRUCTURE.search(question)
        intent = _SHAPE if feature else _EXPLAIN if _PAST.search(question) else None
        details = []
        for row in self.rows:
            if not allows(row):
                continue
            title = bool(_mentions(name, row.title))
            if not title and not _mentions(name, row.text):
                continue
            # A bare street address gives little evidence about shape or function.
            cue = bool(intent and intent.search(row.text))
            details.append((not cue, not title, row.kind != "web", len(row.text), row.id, row))
        details.sort(key=lambda entry: entry[:-1])
        ordered = witnesses[:1] + [entry[-1] for entry in details]
        unique = {}
        for row in ordered:
            unique.setdefault(" ".join(row.text.split()), row)
            if len(unique) == limit:
                break
        return list(unique.values())
