"""Bind a named heritage object to its source records when neighboring objects share a site."""
from collections import defaultdict
import re


_OBJECT = {
    "statue": re.compile(r"돌부처|석불|불상|여래상|여래입상|여래좌상"),
    "pagoda": re.compile(r"석탑|층탑|(?:그|이|저)\s+탑"),
}
_TITLE_TERM = re.compile(r"석조여래|석조보살|돌부처|석불|불상|여래상|여래입상|여래좌상|[일이삼사오육칠팔구십\d]+층석탑|석탑")
_SITE = re.compile(r"([가-힣]{2,10}사)$")


class HeritageObjects:
    def __init__(self, evidence):
        self.evidence = evidence
        self.groups = defaultdict(list)
        self.by_revision = {}
        for row in evidence.values():
            if row.kind not in {"web", "web_capture", "public_catalog"} or not row.text:
                continue
            title = row.title.split(" - ")[0]
            term = _TITLE_TERM.search(title)
            if not term:
                continue
            site = _SITE.search(title[:term.start()].strip())
            if not site:
                continue
            key = (site[1], "pagoda" if "탑" in term[0] else "statue")
            self.groups[key].append(row)
            self.by_revision[row.revision_id] = key

    def resolve(self, question, prior_items, scope):
        types = [k for k, pattern in _OBJECT.items() if pattern.search(question)]
        if len(types) != 1:
            return []
        kind = types[0]
        sites = {site for site, _ in self.groups if site in question}
        if not sites and re.search(r"(?:그|이|저)\s*(?:탑|불상|돌부처|석불|석탑)", question):
            sites = {self.by_revision[q.get("source_revision")][0] for item in prior_items for q in item.get("quotes", ())
                     if self.by_revision.get(q.get("source_revision"), (None,None))[1] == kind}
        if len(sites) != 1:
            return []
        rows = [r for r in self.groups.get((sites.pop(),kind), ()) if scope.allows(r)]
        # Prefer the original source's descriptive passage to bare addresses or
        # duplicate capture windows. Only original texts are offered to the model.
        def rank(row):
            terms = set(re.findall(r"[가-힣]{2,}", question))
            return (row.kind != "web", not 35 <= len(row.text) <= 1450,
                    -sum(term in row.text for term in terms), row.id)
        return sorted(rows, key=rank)[:16]
