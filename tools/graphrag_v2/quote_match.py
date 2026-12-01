"""Match citation text while retaining the original OCR/transcript span."""
import re


# Only these common units, optionally followed by a case particle, can vary
# their space after an Arabic numeral. Avoid splitting words like '일본인'.
_UNIT = r"(?:개월|시간|분|초|시|년|월|일|명|원|개|곳|회|건|세|살)"
_ENDING = r"(?:씩|으로|부터|까지|마다|에서|에게|의|이|가|은|는|을|를|도|만|에|로|과|와){0,3}"
_UNIT_AHEAD = rf"(?={_UNIT}{_ENDING}(?![가-힣]))"
_NUMBER_AND_UNIT = re.compile(r"([0-9]+(?:[.,][0-9]+)*)[ \t]*" + _UNIT_AHEAD)


def _literal(text):
    marks = {"'": "['‘’]", "‘": "['‘]", "’": "['’]", '"': '["“”]', "“": '["“]', "”": '["”]'}
    return "".join(r"\s+" if part.isspace() else "".join(marks.get(c, re.escape(c)) for c in part)
                   for part in re.findall(r"\s+|\S+", text))


def match_quote(quote, text):
    """Return a match in the original text. All non-whitespace characters must agree."""
    parts = []
    start = 0
    for amount in _NUMBER_AND_UNIT.finditer(quote):
        parts.append(_literal(quote[start:amount.start()]))
        # A substring beginning in the middle of a numeric amount could give
        # an exact-looking quote with a different value.
        parts.append(r"(?<![0-9+−-])(?<![0-9][.,])" + re.escape(amount[1]) + r"[ \t]*" + _UNIT_AHEAD)
        start = amount.end()
    parts.append(_literal(quote[start:]))
    return re.search("".join(parts), text)
