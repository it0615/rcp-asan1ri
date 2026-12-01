"""Use manually checked relationships only from the retrieved canonical excerpts."""
import hashlib
import json
import re
from pathlib import Path

from .graph_persona import citation_ref
from .graph_plan import explicit_request_slots


VERIFICATION_METHOD = 'canonical_reviewed_relation'
_RULES = json.loads(Path(__file__).with_name('source_relations.json').read_text(encoding='utf-8'))
_OTHER_DETAIL = re.compile(
    r'\d|몇\s*(?:년|월|일|시|번|회|장|개|명|곳|군데)|언제|어디|누가|누구|왜|어느\s*(?:시장|장터|지역|마을)|'
    r'정확|이름|주소|위치|일시|날짜|기간|이유|유래|현재도|달라졌|차이|공통|비교|노래방|고스톱|'
    r'그리고|또\s+(?:무엇|어떻게|왜)|각각'
)


def reviewed_relation_plan(question, records):
    """Render one checked report if the current request and retrieved evidence qualify."""
    try:
        slots=explicit_request_slots(question)
    except ValueError:
        return None
    if len(slots)>2:
        return None
    if len(slots)==2 and not re.fullmatch(r'(?:기록|구술|인터뷰)(?:에|에서)\s*(?:나오는|있는|남은)\s*'
                                         r'(?:장면|대목|이야기)\s*한\s*가지를?\s*(?:들려줘|말해\s*줘)[.!]?',slots[-1]):
        return None
    query=slots[0].replace('아산1리','아산리')
    if _OTHER_DETAIL.search(query):
        return None
    for rule in _RULES:
        if not all(re.search(pattern,query) for pattern in rule['request']):
            continue
        for record in records:
            if record.get('ai_reviewed') is not True or record.get('source_kind')!=rule['kind']:
                continue
            expected=rule['records'].get(record['id'])
            if expected is None:
                continue
            matched={}
            for source in record['evidence']:
                ident=source['id']
                if (ident in expected and source.get('kind')==rule['kind'] and source.get('source_id')==rule['source_id'] and
                        hashlib.sha256(source['quote'].encode()).hexdigest()==expected[ident]):
                    matched[ident]=citation_ref(record['id'],ident,source['quote'])
            if len(matched)==len(expected):
                return {'facts':[{'id':'f1','text':rule['statement'],'evidence_ids':[matched[i] for i in expected]}]}
    return None
