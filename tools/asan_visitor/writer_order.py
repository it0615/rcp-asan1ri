"""Order excerpts for the private writer so one oral episode's utterances sit side by side."""


def _locate(groups):
    where = {}
    for gi, group in enumerate(groups):
        for si, span in enumerate(group['spans']):
            where.setdefault(span['ref'], (gi, si))
    return where


def _same_kind(a, b):
    return a.get('metadata') == b.get('metadata') and a.get('source_family') == b.get('source_family')


def _flat(groups):
    return [span['ref'] for group in groups for span in group['spans']]


def adjacent_with_count(groups, episodes):
    """Return (groups, moved) where each oral episode's spans follow one another in told order.

    Only order (and, for equal-metadata groups, which of them holds a span) changes; ref, text and
    label never do. Present refs of an episode are gathered into the group holding the earliest of
    them, at that span's place, when they sit in one group or in groups with equal metadata; groups
    left empty are dropped. An episode is skipped when fewer than two of its refs are present or its
    groups differ in metadata. A span moved by an earlier episode is not moved again, but a later
    episode still gathers its remaining unmoved spans. `moved` counts spans whose position changed.
    """
    result = [{**group, 'spans': list(group['spans'])} for group in groups]
    before = _flat(result)
    moved = set()
    for episode in episodes:
        where = _locate(result)
        refs = []
        for part in episode.get('parts', ()):
            ref = part.get('ref')
            if ref in where and ref not in refs:
                refs.append(ref)
        if len(refs) < 2:
            continue
        homes = sorted({where[ref][0] for ref in refs})
        if any(not _same_kind(result[homes[0]], result[h]) for h in homes[1:]):
            continue
        refs = [ref for ref in refs if ref not in moved]
        if len(refs) < 2:
            continue
        first_gi, first_si = min(where[ref] for ref in refs)
        by_ref = {span['ref']: span for gi in homes for span in result[gi]['spans'] if span['ref'] in refs}
        for gi in homes:
            result[gi]['spans'] = [span for span in result[gi]['spans'] if span['ref'] not in refs]
        slot = first_si - sum(1 for ref in refs if where[ref][0] == first_gi and where[ref][1] < first_si)
        result[first_gi]['spans'][slot:slot] = [by_ref[ref] for ref in refs]
        result = [group for group in result if group['spans']]
        moved.update(refs)
    after = _flat(result)
    count = sum(1 for index, ref in enumerate(after) if before[index] != ref)
    return result, count


def adjacent(groups, episodes):
    return adjacent_with_count(groups, episodes)[0]
