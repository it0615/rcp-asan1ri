"""Pure scope adjustments applied after a source request is resolved."""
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
