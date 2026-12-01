"""Keep a verified claim together with the exact evidence used to check it."""
from tools.graphrag_v2.evidence_guard import check_claims as check_legacy
from tools.graphrag_v4.direct import _NO_SUPPORT


def _bound_to_packet(item, citations):
    text = item.get("answer")
    quotes = item.get("quotes")
    if not isinstance(text, str) or not text.strip() or not quotes:
        return False
    # One ledger row may yield several distinct spans. Matching an ID alone
    # would allow a different quote, speaker, or revision to reach the visitor.
    if not all(isinstance(q, dict) and q.get("id") and q.get("quote") and q in citations for q in quotes):
        return False
    return item.get("evidence_ids") == list(dict.fromkeys(q["id"] for q in quotes))


def check_claims(question, items, unanswered, *, lookup=None):
    """Preserve semantically verified claims; recheck their packet membership.

    The v6 writer passes individual claims only after checking their meaning
    against their own citations. A separately verified evidence limit belongs
    in unanswered. Reinterpreting negation in the rendered Korean text here can
    change the proposition even though the same citations would remain on it.
    """
    citations = tuple(lookup.values()) if lookup else ()
    kept, pending = [], list(unanswered)
    for item in items:
        if item.get("grounding") == "verified_claim":
            if _bound_to_packet(item, citations):
                kept.append(item)
            else:
                pending.append(_NO_SUPPORT)
        else:
            accepted, missing = check_legacy(question, [item], [])
            kept.extend(accepted)
            pending.extend(missing)
    return kept, list(dict.fromkeys(pending))
