"""Hybrid retrieval with bounded, exact citations from explicitly referenced answers."""
from collections.abc import Mapping
from itertools import zip_longest

from tools.graphrag_v2.retrieval import _INSTRUMENT, _QUOTE_LIMIT, _supportable
from tools.graphrag_v2.scope import SourceScope
from tools.graphrag_v4.direct import _MAX_CITES
from tools.graphrag_v6.search import HybridSearch as WindowSearch


def _key(quote):
    return (quote["id"], *quote["offset_in_evidence"])


def _eligible(guide, item, scope, ask_form):
    """Rebuild each citation from today's ledger, including role and locator."""
    out = []
    if not isinstance(item, Mapping) or not isinstance(item.get("quotes"), (tuple, list)):
        return out
    for saved in item["quotes"]:
        if not isinstance(saved, Mapping) or not isinstance(saved.get("id"), str):
            continue
        row = guide.evidence.get(saved["id"])
        pair = saved.get("offset_in_evidence")
        if (row is None or not scope.allows(row) or not _supportable(row, False, ask_form)
                or guide._unit(row.id) not in guide.units
                or not isinstance(pair, (tuple, list)) or len(pair) != 2):
            continue
        a, b = pair
        if not (type(a) is int and type(b) is int and 0 <= a < b <= len(row.text)
                and 2 <= b - a <= _QUOTE_LIMIT):
            continue
        citation = row.citation(row.text[a:b], a, b)
        if citation == saved:
            out.append(citation)
    return out


def _selected_quotes(guide, previous, scope, ask_form):
    # The planner may select several turns with several claims in each.
    # Take one source interval per claim per round so a heavily cited first
    # claim cannot consume the extra packet budget before later facets.
    items = [_eligible(guide, item, scope, ask_form) for item in previous]
    selected = {}
    remaining_chars = 1400
    for round_quotes in zip_longest(*items):
        for quote in round_quotes:
            if quote is None or _key(quote) in selected or len(quote["quote"]) > remaining_chars:
                continue
            selected[_key(quote)] = quote
            remaining_chars -= len(quote["quote"])
            if len(selected) == _MAX_CITES:
                return list(selected.values())
    return list(selected.values())


class HybridSearch(WindowSearch):
    def retrieve(self, question, queries=(), *, scope=None, previous=(), context=False, medium="mixed"):
        if isinstance(scope, dict):
            scope = SourceScope(**{k: v for k, v in scope.items()
                                   if k in ("families", "titles", "revisions", "pdf_page")})
        scope = scope or SourceScope()
        ask_form = bool(_INSTRUMENT.search(question)) or "form" in scope.families
        selected = _selected_quotes(self.guide, previous, scope, ask_form)
        # Keep v6's fresh query ranking and neighboring-scene retrieval. Only
        # current, verified intervals can also serve as previous scene anchors.
        anchors = [{"quotes": selected}] if selected else []
        packet, lookup, trace = super().retrieve(
            question, queries, scope=scope, previous=anchors, context=context, medium=medium
        )
        by_interval = {_key(q): n for n, q in lookup.items()}
        prior_spans = []
        records = {}
        for q in selected:
            key = _key(q)
            if key in by_interval:
                prior_spans.append(by_interval[key])
                continue
            n = len(lookup) + 1
            lookup[n] = q
            prior_spans.append(n)
            # Use one ledger row per supplemental card. Distinct speakers or
            # distant fragments never inherit one another's timing or context.
            record = records.get(q["id"])
            if record is None:
                record = {k: q[k] for k in ("title", "kind", "role", "status")}
                record.update(source=q["source_id"], spans=[])
                if q["kind"] == "audio":
                    for field in ("speaker_id", "start_sample", "end_sample", "sample_rate"):
                        record[field] = q["locator"][field]
                records[q["id"]] = record
                packet.append(record)
            record["spans"].append({"id": n, "text": q["quote"]})
        trace["prior_citation_spans"] = prior_spans
        trace["final_candidates"] = list(dict.fromkeys([
            *trace["final_candidates"], *(self.guide._unit(q["id"]) for q in selected),
        ]))
        trace["packet_rows"] = list(dict.fromkeys(q["id"] for q in lookup.values()))
        return packet, lookup, trace
