"""Order excerpts for the private writer so one oral episode's utterances sit side by side."""


def _locate(groups):
    where = {}
    for gi, group in enumerate(groups):
        for si, span in enumerate(group['spans']):
            where.setdefault(span['ref'], (gi, si))
    return where


def _same_kind(a, b):
    return a.get('metadata') == b.get('metadata') and a.get('source_family') == b.get('source_family')


def _places(groups, refs):
    places = {}
    index = 0
    for group in groups:
        for span in group['spans']:
            if span['ref'] in refs:
                places[span['ref']] = (index, id(group))
            index += 1
    return places


def adjacent_with_count(groups, episodes):
    """Return (groups, moved) where each oral episode's spans follow one another in told order.

    Only order (and, for equal-metadata groups, which of them holds a span) changes; ref, text and
    label never do. The present refs of an episode are split by the metadata of the group holding
    them. Each subset of two or more is gathered into the group holding the earliest of them, at
    that span's place; other refs stay where they are. Groups left empty are dropped. A span moved
    by an earlier episode is not moved again, but a later episode still gathers its remaining
    unmoved spans. `moved` counts the gathered spans that changed place in the flat order or
    changed group (so a pure merge counts too), not spans that merely shifted to make room.
    """
    result = [{**group, 'spans': list(group['spans'])} for group in groups]
    changed = set()
    moved = set()
    for episode in episodes:
        order = []
        for part in episode.get('parts', ()):
            ref = part.get('ref')
            if ref not in order:
                order.append(ref)
        subsets = []
        for ref in order:
            where = _locate(result)
            if ref not in where:
                continue
            for subset in subsets:
                if _same_kind(result[where[subset[0]][0]], result[where[ref][0]]):
                    subset.append(ref)
                    break
            else:
                subsets.append([ref])
        for subset in subsets:
            where = _locate(result)
            refs = [ref for ref in subset if ref not in moved]
            if len(refs) < 2:
                continue
            homes = sorted({where[ref][0] for ref in refs})
            before = _places(result, set(refs))
            first_gi, first_si = min(where[ref] for ref in refs)
            by_ref = {span['ref']: span for gi in homes for span in result[gi]['spans'] if span['ref'] in refs}
            for gi in homes:
                result[gi]['spans'] = [span for span in result[gi]['spans'] if span['ref'] not in refs]
            slot = first_si - sum(1 for ref in refs if where[ref][0] == first_gi and where[ref][1] < first_si)
            result[first_gi]['spans'][slot:slot] = [by_ref[ref] for ref in refs]
            result = [group for group in result if group['spans']]
            after = _places(result, set(refs))
            changed.update(ref for ref in refs if before[ref] != after[ref])
            moved.update(refs)
    return result, len(changed)


def adjacent(groups, episodes):
    return adjacent_with_count(groups, episodes)[0]
