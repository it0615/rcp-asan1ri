"""Alternative presentations of an already verified public guide answer."""

import csv
import io
import json
import re
from urllib.parse import urlsplit


_FORMAT_MARKERS = {
    'table': r'(?:표|도표)(?:로|\s*형식으로|\s+(?:한|두|세|네|[1-9]\d?)\s*(?:줄|행)(?:으로|로))',
    'list': r'(?:목록|불릿)으로|(?:리스트|글머리\s*기호)로|'
            r'(?:목록|리스트|불릿)\s*형식으로|(?:항목|목록)별로',
    'csv': r'(?<![A-Za-z])CSV(?:\s*(?:파일|형식|포맷))?\s*(?:으?로|파일을?)',
    'json': r'(?<![A-Za-z])JSON(?:\s*(?:파일|형식|포맷))?\s*(?:으?로|파일을?)',
}
_FORMATS = re.compile('|'.join(
    rf'(?P<{name}>(?<![0-9A-Za-z가-힣])(?:{marker}))(?:만|도|는)?'
    for name, marker in _FORMAT_MARKERS.items()
), re.I)
_OUTPUT = re.compile(
    r'(?:^|\s)(?:주시겠어요|주실래요|주세요|줘요|줘|줄래요)(?=$|[.!?。！？])|'
    r'(?:^|\s)(?:저장|다운로드|내려\s*받)(?:하|할\s*수\s*있)게\s*(?:해|해주세요)|'
    r'(?:^|\s)(?:정리해|요약해|알려|보여|작성해|적어|써|만들어|변환해|바꿔|제공해|보내|저장해|내보내)\s*'
    r'(?:줘(?:요)?|줄래(?:요)?|주(?:세요|실래요|실\s*수\s*있나요|시면\s*좋겠어요)|$)|'
    r'(?:^|\s)(?:내려\s*받|다운로드하)(?:고\s*싶|을\s*수\s*있|게\s*(?:해|만들어))|'
    r'(?:^|\s)부탁(?:해(?:요)?|합니다)|(?:^|\s)(?:정리|작성|제공|변환|출력|다운로드)\s*부탁',
    re.I,
)
_NOT_AN_OUTPUT = re.compile(
    r'말고|대신|아닌|아니라|제외|하지\s*(?:마|않)|필요\s*없|지\s*말아|'
    r'(?:정리|작성|출력|제공|저장|변환|표시|나열)(?:된|한|하는|했|하는지|돼|되어)|'
    r'(?:적었|썼)는지|(?:적힌|쓰인|썼던)|라는\s*(?:말|문장|표현)'
)
_TABLE_ACTION = re.compile(r'^(?:나눠|구분해|구분하고|배치해|적고|보여주고)(?=\s|[.,!?]|$)')
_CLAUSE_END = re.compile(r'[,，;.!?。！？\r\n]')
_QUOTED = re.compile(r'“[^”]*”|‘[^’]*’|「[^」]*」|『[^』]*』|"[^"\n]*"')


def _format_request(message):
    message = _QUOTED.sub(lambda match: ' ' * len(match[0]) if _OUTPUT.search(match[0][1:-1]) else match[0],
                          message)
    for candidate in _FORMATS.finditer(message):
        remainder = _CLAUSE_END.split(message[candidate.end():], maxsplit=1)[0].strip()
        if _NOT_AN_OUTPUT.search(remainder):
            continue
        if (_OUTPUT.search(remainder) or candidate.lastgroup == 'table' and _TABLE_ACTION.match(remainder)
                or not remainder and not message[candidate.end():].strip(' \t.。!！')):
            return candidate


def requested_format(message):
    """Recognize explicit affirmative format instructions in a user message."""
    match = _format_request(message)
    return match.lastgroup if match else None


_OUTPUT_ONLY = re.compile(
    r'\s*(?:(?:한\s*번\s*더|다시|그대로|따로|간단히|첨부해도\s*좋고)\s*)?'
    r'(?:정리해|요약해|알려|보여|작성해|적어|써|만들어|변환해|바꿔|제공해|보내|저장해|내보내)?'
    r'\s*(?:줘(?:요)?|줄래(?:요)?|주(?:세요|실래요|실\s*수\s*있나요|시면\s*좋겠어요)|부탁(?:해(?:요)?)?)?'
    r'\s*'
)
_ARTIFACT_FIELD_REQUEST = re.compile(
    r'(?:그\s*)?(?:파일|표|목록|거기)(?:\s*안)?(?:에도?|에는?)\s*'
    r'(?:해당\s*)?(?:자료|출처|근거)?(?:의)?\s*(?:링크|URL)(?:도|를|는|까지)?\s*'
    r'(?:넣어|담아|붙여|포함해|실어|적어|써)\s*(?:주세요|줘요?|주실래요)?[.?!。！？]*', re.I)
_ARTIFACT_STATUS = re.compile(
    r'(?:파일|CSV|JSON|XLSX|엑셀|링크|URL)(?:은|는|이|가|도|를|을)?\s*'
    r'(?:직접\s*)?(?:제공|첨부|생성|다운로드|출력|변환)(?:할\s*수\s*없|되지\s*않|할\s*수는\s*없)', re.I)


def factual_question(message):
    """Keep layout instructions out of factual drafting and grounding."""
    if not (marker := _format_request(message)):
        return message
    start, stop = marker.span()
    separator = _CLAUSE_END.search(message, stop)
    end = separator.start() if separator else len(message)
    if _OUTPUT_ONLY.fullmatch(message[stop:end]):
        stop = end
    before, after = message[:start].rstrip(), message[stop:].lstrip()
    after = ' '.join(part for part in re.split(r'(?<=[.?!。！？])\s+', after)
                     if not _ARTIFACT_FIELD_REQUEST.fullmatch(part.strip()))
    if before.endswith(('.', '!', '?', '。', '！', '？')):
        after = after.lstrip('.!?.。！？ ')
    if not before:
        return after or message
    return before + ((' ' if after and after[0] not in '.?!。！？,，' else '') + after)


def factual_prose(question, text):
    """Exclude unsupported UI status sentences from claims about an archive source."""
    if not requested_format(question):
        return text
    return ' '.join(part for part in _items(text) if not _ARTIFACT_STATUS.search(part))


_ENCLOSURE = {'“': '”', '‘': '’', '「': '」', '『': '』', '(': ')', '[': ']', '"': '"', "'": "'"}
_PUNCTUATION = re.compile(r'''\r\n?|\n|[.!?。！？](?=\s|$)|[“”‘’「」『』()\[\]"']''')
_ABBREVIATION = re.compile(r'\b(?:[A-Z]|No|Nos|Dr|Mr|Mrs|Ms|St|Fig|Vol|Tel|etc|approx|vs|pp)\.$')
_CSV_FORMULA = re.compile(r'^[\s\ufeff\u200b]*[=+@－＝＋＠\t\r\n-]')
_ARCHIVE_CITATION = re.compile(r'/asan/(?:archive/e/RCP-A-[a-f0-9]{16,32}|images/rcp-[a-f0-9]{16}\.jpg)')


def _items(message):
    rows, enclosing, start = [], [], 0
    for mark in _PUNCTUATION.finditer(message):
        token = mark[0]
        if token == "'" and 0 < mark.start() < len(message) - 1:
            if message[mark.start() - 1].isalnum() and message[mark.end()].isalnum():
                continue
        if enclosing and token == enclosing[-1]:
            enclosing.pop()
        elif token in _ENCLOSURE:
            enclosing.append(_ENCLOSURE[token])
        elif not enclosing and (token.isspace() or token in '.!?。！？'):
            text = message[start:mark.end()].strip()
            if token == '.' and (_ABBREVIATION.search(text) or text[:-1].isdigit()
                                 or (text[-2:-1].isdigit() and message[mark.end():].lstrip()[:1].isdigit())):
                continue
            if text:
                rows.append(text)
            start = mark.end()
    if remaining := message[start:].strip():
        rows.append(remaining)
    return rows


def _citations(sources, *, with_id=False):
    keys = ('title', 'publisher', 'url')
    for source in sources:
        if not all(isinstance(source.get(key), str) and source[key].strip() for key in keys):
            continue
        try:
            url = urlsplit(source['url'])
        except ValueError:
            continue
        if (_ARCHIVE_CITATION.fullmatch(source['url'])
                or url.scheme == 'https' and url.hostname and not (url.username or url.password)):
            citation = {key: source[key] for key in keys}
            if with_id and isinstance(source.get('id'), str):
                citation['id'] = source['id']
            yield citation


def _csv_cell(value):
    return "'" + value if _CSV_FORMULA.match(value) else value


def _csv_answer(message, sources):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
    writer.writerow(['종류', '답변', '출처 제목', '발행 기관', '출처 URL'])
    writer.writerow(['답변', _csv_cell(message), '', '', ''])
    for source in sources:
        writer.writerow(['출처', '', *(_csv_cell(value) for value in source.values())])
    return '\ufeff' + stream.getvalue()


def format_reply(result, fmt):
    """Render cited answer text while keeping response-level citations separate."""
    if fmt not in _FORMAT_MARKERS or result.get('status') != 'answer':
        return None
    message = result.get('message', '')
    sources = list(_citations(result.get('sources', ())))
    if not message.strip() or not sources:
        return None
    if fmt == 'table':
        if table := result.get('_table'):
            signed_rows = table.get('row_source_ids') or [[table['source_id']]] * len(table['rows'])
            row_sources = [list(_citations((source for source in result['sources'] if source['id'] in ids),
                                           with_id=True)) for ids in signed_rows]
            return {'type': 'table', 'title': '답변 표', 'columns': table['columns'], 'rows': table['rows'],
                    'sources': sources, 'row_sources': row_sources}
        if items := result.get('answer_items'):
            return {'type': 'table', 'title': '답변 표', 'columns': ['항목', '내용'],
                    'rows': [[item['label'], item['text']] for item in items],
                    'sources': sources,
                    'row_sources': [list(_citations(item['sources'], with_id=True)) for item in items]}
        return {'type': 'table', 'title': '답변 표', 'columns': ['번호', '내용'],
                'rows': [[str(index), value] for index, value in enumerate(_items(message), 1)],
                'sources': sources}
    if fmt == 'list':
        return {'type': 'list', 'title': '답변 목록', 'items': _items(message), 'sources': sources}
    content = (_csv_answer(message, sources) if fmt == 'csv'
               else json.dumps({'message': message, 'sources': sources}, ensure_ascii=False, indent=2) + '\n')
    return {'type': 'download', 'title': f'{fmt.upper()} 내려받기', 'format': fmt,
            'filename': f'asan1ri-guide.{fmt}', 'text': content}
