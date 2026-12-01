"""Attribute accepted oral-history answers at the visitor display boundary."""

import re


_REVIEWED = {"reviewed", "reviewed_ready", "human_reviewed"}
_QUOTED = re.compile(r'(“[^”]*”|‘[^’]*’|"[^"]*")')
_ATTRIBUTED = re.compile(
    r"(?:주민(?:\s*한\s*(?:분|사람))?|그분|발언자|화자|어르신|구술자).{0,30}"
    r"(?:말했|말해|말씀|회고|들려|설명했|기억했|전했|따르면)|"
    r"(?:했다고|했다고들|였다고|었다고|았다고|이라고|라고)\s*(?:해요|했어요)|(?:했|였|었|았)대요"
)
_RECORDING_FRAME = re.compile(r"(?:녹음|인터뷰|구술)\s*(?:당시|때|에서|무렵)")
_TIME = re.compile(r"(?<![가-힣])(?:지금|현재|오늘날)(까지도|까지|에서도|에도|도|에는|은|부터|의|에)?(?=[^가-힣]|$)")
_TIME_END = {"도":"에도", "은":"에는", "에서도":"에도", "에":"에"}
_FIRST = re.compile(r"(?<![가-힣])(?:우리는|우리가|저희는|저희가|우리|저희|저는|제가|저도|저한테|나는|내가|나도|저희들|제|내)(?=\s|[.,!?]|$)")
_PRONOUN = {"저는":"그 주민은", "제가":"그 주민이", "나는":"그 주민은", "내가":"그 주민이",
            "저도":"그 주민도", "나도":"그 주민도", "제":"그 주민의", "내":"그 주민의", "저한테":"그 주민에게",
            "우리는":"그 주민을 비롯한 사람들은", "저희는":"그 주민을 비롯한 사람들은",
            "우리가":"그 주민을 비롯한 사람들이", "저희가":"그 주민을 비롯한 사람들이",
            "우리":"그 주민이 말한", "저희":"그 주민이 말한", "저희들":"그 주민이 말한 사람들"}
_SENTENCE = re.compile(r'[^.!?。！？]+(?:[.!?。！？]+|$)')


def _resident_quote(q):
    return (isinstance(q, dict) and q.get("role") == "resident"
            and ((q.get("kind") == "audio" and q.get("status") in _REVIEWED)
                 or (q.get("kind") == "audio_public_excerpt" and q.get("status") == "legacy_projection"))
            and isinstance(q.get("quote"), str) and q["quote"].strip())


def _identity(q):
    loc = q.get("locator") or {}
    return (q.get("source_revision") or q.get("source_id"), loc.get("speaker_id") or loc.get("person_id"))


def _quoted_sentences(answer, quotes):
    """Display verbatim only when every accepted sentence occurs in its cited original."""
    sentences = [m[0].strip() for m in _SENTENCE.finditer(answer) if m[0].strip()]
    if not sentences:
        return None
    matched = []
    for sentence in sentences:
        candidates = [q for q in quotes if sentence in q["quote"]]
        if len(candidates) != 1:
            return None
        citation = candidates[0]
        loc = citation.get("locator") or {}
        matched.append((_identity(citation)[0], loc.get("start_sample"),
                        citation["quote"].index(sentence), sentence))
    if len({row[0] for row in matched}) == 1 and all(row[0] and type(row[1]) is int for row in matched):
        matched.sort(key=lambda row: (row[1], row[2]))
    return " … ".join(f"“{row[3]}”" for row in matched)


def _display_item(item):
    answer = item["answer"]
    quotes = item.get("quotes")
    if (item.get("status") != "model_checked" or not quotes or not all(_resident_quote(q) for q in quotes)):
        return answer

    parts = _QUOTED.split(answer)
    narration = " ".join(parts[::2])
    has_time = bool(_TIME.search(narration))
    attributed = _ATTRIBUTED.search(narration)
    if attributed and (not has_time or _RECORDING_FRAME.search(narration)):
        return answer

    speakers = {_identity(q) for q in quotes}
    one_speaker = len(speakers) == 1 and all(next(iter(speakers)))
    has_first = bool(_FIRST.search(narration))
    if has_first or has_time:
        quoted = _quoted_sentences(answer, quotes)
        if quoted:
            frame = "인터뷰 당시 한 주민이 한 말이에요." if one_speaker else "인터뷰 당시 녹음에 남은 주민 발화예요."
            return f"{frame} {quoted}"
        if has_first and not one_speaker:
            return "인터뷰 당시 녹음에 남은 발화예요. 이 말들을 한 주민의 경험으로 묶기는 어려워요."

    for pos in range(0, len(parts), 2):
        parts[pos] = _TIME.sub(lambda m: "녹음 당시" + _TIME_END.get(m[1], m[1] or ""), parts[pos])
        if one_speaker:
            parts[pos] = _FIRST.sub(lambda m: _PRONOUN[m[0]], parts[pos])
    reported = "".join(parts)
    if attributed:
        return reported
    frame = "한 주민의 회고에 따르면" if one_speaker else "녹음에 남은 주민 발화에 따르면"
    return f"{frame}, {reported}"



# Change only complete declarative endings in narration. Quoted testimony and
# book titles are left character-for-character intact.
_PROTECTED = re.compile(r'([“「『《][^”」』》]*[”」』》]|‘[^’]*’|"[^"]*"|\'[^\']*\')')
_ENDINGS = {"아닙니다":"아니에요", "있습니다":"있어요", "없습니다":"없어요", "않습니다":"않아요",
            "같습니다":"같아요", "합니다":"해요", "됩니다":"돼요", "보입니다":"보여요"}
_ENDING = re.compile(r"(아닙니다|있습니다|없습니다|않습니다|같습니다|합니다|됩니다|보입니다|[았었였했됐졌렸왔갔썼]습니다)(?=[.!](?:\s|$)|$)")
_NAMED = re.compile(r"(?<![가-힣])([가-힣]{2,})입니다(?=[.!](?:\s|$)|$)")


def _style(text, quotes):
    parts = _PROTECTED.split(text)
    cited = " ".join(q.get("quote", "") for q in quotes)
    def named(match):
        name = match[1]
        # Its attested use as a name avoids treating a verb like '줄입니다' as a copula.
        if not re.search(r"(?<![가-힣])" + re.escape(name) + r"(?:이라는|라는|이란|란|은|는)(?![가-힣])", cited):
            return match[0]
        return name + ("이에요" if (ord(name[-1])-0xAC00)%28 else "예요")
    for i in range(0, len(parts), 2):
        parts[i] = _ENDING.sub(lambda m: _ENDINGS.get(m[0], m[0][0]+"어요"), parts[i])
        parts[i] = _NAMED.sub(named, parts[i])
    return "".join(parts)


def _source_sentences(text):
    # A note or quotation may govern several sentences. Keep these together.
    if _PROTECTED.search(text) or "(" in text or ")" in text:
        return [text]
    return re.split(r'(?<=[.!])\s+(?=[가-힣A-Za-z0-9])', text)


def _spoken_item(item):
    quotes = item.get("quotes") or []
    if len(quotes) != 1 or not _resident_quote(quotes[0]):
        return None
    q = quotes[0]
    identity = _identity(q)
    start = (q.get("locator") or {}).get("start_sample")
    if (not all(identity) or type(start) is not int
            or item["answer"] != f'인터뷰 당시 한 주민은 “{q["quote"]}”라고 말했어요.'):
        return None
    return identity, start, q["quote"]


def _visit_lines(items):
    seen = set()
    lines = []
    i = 0
    while i < len(items):
        item = items[i]
        i += 1
        spoken = _spoken_item(item)
        if spoken:
            person, last_start, first = spoken
            words = [first]
            while i < len(items):
                following = _spoken_item(items[i])
                if not following or following[0] != person or following[1] <= last_start:
                    break
                _, last_start, word = following
                words.append(word)
                i += 1
            if len(words) > 1:
                lines.append("인터뷰 당시 한 주민이 들려준 말이에요. " + " … ".join(f"“{w}”" for w in words))
                continue
        quotes = item.get("quotes") or []
        evidence = tuple(sorted((q.get("id", ""), q.get("source_revision", ""), q.get("quote", "")) for q in quotes))
        scope = (evidence, item.get("status"), item.get("temporal_scope"), item.get("source_note"))
        unique = []
        for sentence in _source_sentences(_style(_display_item(item), quotes)):
            key = (scope, " ".join(sentence.split()))
            if not evidence or key not in seen:
                unique.append(sentence)
                seen.add(key)
        if unique:
            lines.append(" ".join(unique))
    return lines


def render_visit(response):
    """Change only the display string. The session, evidence, artifacts and input stay intact."""
    if response.get("mode") not in {"answer", "partial"} or not response.get("items"):
        return response
    items = response["items"]
    tail = response.get("unanswered", [])
    if not all(isinstance(item, dict) and isinstance(item.get("answer"), str) for item in items):
        return response
    raw = "\n".join([*(item["answer"] for item in items), *tail])
    if raw != response.get("answer"):
        return response
    shown = "\n".join([*_visit_lines(items), *tail])
    return {**response, "answer": shown} if shown != raw else response
