"""Order excerpts for the private writer so one oral episode's utterances sit side by side."""


def adjacent(groups, episodes):
    """Return groups whose spans of each oral episode follow one another in told order.

    Only order changes. An episode is skipped when fewer than two of its refs are present or when
    they are spread over several groups; a span moved by an earlier episode stays where it was put.
    """
    result = [{**group, 'spans': list(group['spans'])} for group in groups]
    where = {}
    for index, group in enumerate(result):
        for span in group['spans']:
            where.setdefault(span['ref'], index)
    moved = set()
    for episode in episodes:
        refs = []
        for part in episode.get('parts', ()):
            ref = part.get('ref')
            if ref in where and ref not in refs:
                refs.append(ref)
        if len(refs) < 2 or len({where[ref] for ref in refs}) != 1:
            continue
        refs = [ref for ref in refs if ref not in moved]
        if len(refs) < 2:
            continue
        index = where[refs[0]]
        spans = result[index]['spans']
        by_ref = {span['ref']: span for span in spans}
        slot = min(i for i, span in enumerate(spans) if span['ref'] in refs)
        before = sum(1 for span in spans[:slot] if span['ref'] not in refs)
        rest = [span for span in spans if span['ref'] not in refs]
        rest[before:before] = [by_ref[ref] for ref in refs]
        result[index]['spans'] = rest
        moved.update(refs)
    return result
