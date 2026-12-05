"""Narrow a citation to the table row that holds a land-lot number (지번).

Source tables are flat text without row breaks, so a row runs from a lot number
up to the next lot number. The row's place name sits at the end of the previous
row's reason and cannot be separated, so a row starts at the lot number itself.
"""
import re

# Four digits on both sides is a year range (2019-2026), never a lot number.
LOT = re.compile(r'(?<!\d)(?!\d{4}-\d{4}(?!\d))\d{1,4}-\d{1,4}(?!\d)')
LAST_ROW_CAP = 120


PLACE_BEFORE = '리동가읍면'
BARE_LOT = re.compile(r'(?<=[리동가])\d{1,4}(?:-\d{1,4})?(?!\d)')
RECORD_KINDS = ('public_catalog', 'web', 'web_capture')
MAX_OCCURRENCES = 12
# Counting, time and school units: a number followed by one of these is not a lot number.
_UNITS = r'(?:페이지|학년|호선|번째|가구|반|년|월|일|시|분|명|개|세|살|층|차|회(?!전)|권|쪽|대)'
# Attached to the number ('3-4명이'): a particle or time word may follow. After one space ('3-4 명'):
# the unit must be a whole word, so '523-29 일은' or ' 시가' (a lot, then a noun) keep the anchor.
UNIT_ATTACHED = re.compile(_UNITS + r'(?=$|[\s?.,!]|이|가|은|는|을|를|에|만|씩|쯤|간|때|전|후|정도|동안)')
UNIT_SPACED = re.compile(r' ' + _UNITS + r'(?=$|[\s?.,!])')
# '의' and '도' are not tails: '명의' (in the name of) and '년도' (fiscal year) follow real lots too.


def anchors(question):
    """Lot numbers that carry place context: after 리/동/가/읍/면 or before 번지."""
    found = []
    for match in LOT.finditer(question):
        before = question[:match.start()].rstrip()
        after = question[match.end():]
        lstripped = after.lstrip()
        if lstripped.startswith('번지') or (before.endswith(tuple(PLACE_BEFORE)) and not (UNIT_ATTACHED.match(after) or UNIT_SPACED.match(after))):
            found.append(match.group())
    return list(dict.fromkeys(found))


SENTENCE_END = re.compile(r'(?:[다요]\.|\.)(?=\s|$)|\n')
SENTENCE_BREAK = re.compile(r'(?:[다요]\.|\.)\s|\n')
LOOKBACK = 200


def _sentence_start(text, start):
    window_start = max(0, start - LOOKBACK)
    breaks = list(SENTENCE_BREAK.finditer(text, window_start, start))
    if breaks:
        begin = breaks[-1].end()
    elif window_start == 0:
        begin = 0
    else:
        return None
    while begin < start and text[begin].isspace():
        begin += 1
    return begin


def _prose_row(text, start, anchor_end, end):
    """The whole sentence when the anchor sits alone in a prose sentence, else None."""
    begin = _sentence_start(text, start)
    if begin is None:
        return None
    before = text[begin:start]
    if LOT.search(before) or BARE_LOT.search(before):
        return None
    stop = SENTENCE_END.search(text, anchor_end, end)
    if stop is None:
        return None
    return begin, (stop.start() if stop.group() == '\n' else stop.end())


def _spans(text, anchor):
    for match in LOT.finditer(text):
        if match.group() != anchor:
            continue
        ends = [m.start() for m in (LOT.search(text, match.end()), BARE_LOT.search(text, match.end())) if m]
        end = min(min(ends, default=len(text)), match.end() + LAST_ROW_CAP)
        yield _prose_row(text, match.start(), match.end(), end) or (match.start(), end)


def row_span(text, anchor):
    return next(_spans(text, anchor), None)


def find_rows(index, anchors):
    wanted = set(anchors)
    marks = ','.join('?' * len(RECORD_KINDS))
    per_anchor = {anchor: [] for anchor in wanted}
    for record_id, text in index.execute(f'SELECT id, text FROM record WHERE kind IN ({marks})', RECORD_KINDS):
        if not text:
            continue
        for anchor in dict.fromkeys(m.group() for m in LOT.finditer(text) if m.group() in wanted):
            per_anchor[anchor].extend((record_id, start, end) for start, end in _spans(text, anchor))
    found = []
    for anchor in anchors:
        # A number that appears everywhere is not a lot the visitor named.
        if len(per_anchor.get(anchor, ())) <= MAX_OCCURRENCES:
            found.extend(per_anchor.get(anchor, ()))
    return found


def inside_rows(visible_text, quote, ranges):
    """True when some occurrence of the quote lies fully inside one allowed range."""
    if not isinstance(quote, str) or not quote:
        return False
    at = visible_text.find(quote)
    while at >= 0:
        if any(a <= at and at + len(quote) <= b for a, b in ranges):
            return True
        at = visible_text.find(quote, at + 1)
    return False
