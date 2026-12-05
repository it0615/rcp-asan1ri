"""Pure scope adjustments applied after a source request is resolved."""
import unicodedata
from dataclasses import replace


def release_narrator(scope, prior):
    """Drop a same/different-narrator condition when there is no previous speaker to compare with.

    prior is None when narrator matching was not evaluated, and an empty set when
    it was evaluated but no earlier speaker exists. A released prior is None so
    callers skip narrator filtering instead of excluding everything.
    """
    if scope.narrator != 'any' and prior is not None and not prior:
        return replace(scope, narrator='any'), None, True
    return scope, prior, False


def is_followup(previous_turns, scene_ids):
    """True when the latest turn that cited anything cited one of the scene's utterances."""
    for turn in reversed(previous_turns):
        anchors = turn.get('citations') or []
        if anchors:
            return any(anchor.get('id') in scene_ids for anchor in anchors)
    return False


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def tied_documents(doc_names, scene_text, question):
    """Document refs whose place name appears in the scene text or the question."""
    haystacks = (normalize(scene_text), normalize(question))
    tied = set()
    for ref, names in doc_names.items():
        for name in names:
            key = normalize(name)
            if len(key) > 2 and any(key in text for text in haystacks):
                tied.add(ref)
                break
    return tied
