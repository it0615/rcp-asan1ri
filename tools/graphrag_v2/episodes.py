"""Rank oral-history memory descriptions, exposing only matched original excerpts to answers."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


NODES = (Path(__file__).resolve().parents[2] /
         "output/asan1ri-web-20261107/combined-data-v1/knowledge-graph/nodes.jsonl")
NODES_SHA256 = "f89ccc16e611763cf2e94323d69937da4a22a89d0141744b5989282ddd798b9f"
_REVIEWED = {"reviewed", "reviewed_ready", "human_reviewed"}


def _original(span, evidence):
    row = evidence.get(span["id"])
    if not row or row.kind != "audio" or row.role != "resident" or row.status not in _REVIEWED:
        return False
    loc = span["locator"]
    return (bool(span["quote"].strip()) and span["quote"].strip() in row.text
            and span["source_id"] == row.source_id and span["narrator_id"] == row.locator.get("person_id")
            and all(type(loc[key]) is int and loc[key] == row.locator.get(key)
                    for key in ("start_sample","end_sample","sample_rate")))


class EpisodeIndex:
    def __init__(self, evidence, terms):
        self.evidence = evidence
        self.terms = terms
        self.anchors = {}
        self.postings = defaultdict(list)
        self.lengths = {}
        self.status = "unavailable"

    @classmethod
    def load(cls, evidence, terms, *, path=NODES, expected_sha256=NODES_SHA256):
        index = cls(evidence, terms)
        try:
            data = Path(path).read_bytes()
        except OSError:
            return index
        if sha256(data).hexdigest() != expected_sha256:
            index.status = "digest_mismatch"
            return index
        for line in data.splitlines():
            node = json.loads(line)
            if node.get("type") != "Memory":
                continue
            record = node["record"]
            if record["source_kind"] != "audio":
                continue
            anchors = list(dict.fromkeys(ref["id"] for ref in record["evidence"] if _original(ref, evidence)))
            if not anchors:
                continue
            ident = record["id"]
            text = " ".join((record["title"], record["reported_summary"], *record["topics"]))
            counts = Counter(terms(text))
            index.anchors[ident] = anchors
            index.lengths[ident] = sum(counts.values())
            for term, count in counts.items():
                index.postings[term].append((ident, count))
        index.mean_length = sum(index.lengths.values()) / max(1, len(index.lengths))
        index.status = "ready"
        return index

    def augment(self, query, ranked, passage_scores, scope, limit):
        limit = max(0, min(limit, 16))
        original = ranked[:limit]
        if (not self.lengths or limit < 4 or tuple(scope.families) != ("oral",)
                or scope.clarification):
            return original

        scores = Counter()
        specific = set()
        n = len(self.lengths)
        for term in sorted(set(self.terms(query))):
            postings = self.postings.get(term, ())
            df = len(postings)
            idf = math.log1p((n - df + .5) / (df + .5))
            weight = 1.15 if term.startswith("w:") else .50 if len(term) == 5 else .27
            for ident, freq in postings:
                if df <= n/4:
                    specific.add(ident)
                norm = .55 + .55 * self.lengths[ident] / self.mean_length
                scores[ident] += weight * idf * (freq*2.1) / (freq+norm)
        # An uncommon matching term and an in-scope human-reviewed span are both required.
        for ident in sorted(specific, key=lambda i: (-scores[i], i)):
            spans = [i for i in self.anchors[ident] if scope.allows(self.evidence[i])]
            if not spans:
                continue
            spans.sort(key=lambda i: (-passage_scores.get(i, 0), i))
            keep = (limit+1)//2
            return list(dict.fromkeys([*original[:keep], *spans, *original[keep:]]))[:limit]
        return original
