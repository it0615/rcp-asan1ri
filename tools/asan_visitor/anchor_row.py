"""Narrow a citation to the table row that holds a land-lot number (지번).

Source tables are flat text without row breaks, so a row runs from a lot number
up to the next lot number. The row's place name sits at the end of the previous
row's reason and cannot be separated, so a row starts at the lot number itself.
"""
import re

# Four digits on both sides is a year range (2019-2026), never a lot number.
LOT = re.compile(r'(?<!\d)(?!\d{4}-\d{4}(?!\d))\d{1,4}-\d{1,4}(?!\d)')
LAST_ROW_CAP = 120


def anchors(question):
    return list(dict.fromkeys(LOT.findall(question)))


def _spans(text, anchor):
    for match in LOT.finditer(text):
        if match.group() != anchor:
            continue
        following = LOT.search(text, match.end())
        end = following.start() if following else len(text)
        yield match.start(), min(end, match.end() + LAST_ROW_CAP)


def row_span(text, anchor):
    return next(_spans(text, anchor), None)


def find_rows(index, anchors):
    wanted = set(anchors)
    found = []
    for record_id, text in index.execute('SELECT id, text FROM record'):
        if not text:
            continue
        for anchor in dict.fromkeys(m.group() for m in LOT.finditer(text) if m.group() in wanted):
            found.extend((record_id, start, end) for start, end in _spans(text, anchor))
    return found
