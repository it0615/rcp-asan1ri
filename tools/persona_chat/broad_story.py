"""One-memory story focus and a fully re-derived original-quotation alternative."""
import copy
import re

from .graph_persona import citation_ref


EXACT_METHOD = 'canonical_quote_story'
_CONTACT = re.compile(r'(?<!\d)(?:01[016789][ -]?\d{3,4}[ -]?\d{4}|\d{6}[ -]?[1-4]\d{6})(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}')
_OUTSIDE_VILLAGE = re.compile(r'다른\s*마을|아산\s*1리\s*(?:행사|개최|참여)?(?:가|이|는|의)?\s*아님')
_OPENINGS = {
    '도윤':'그럼, 천천히 하나씩 이야기해 볼게요.',
    '서연':'좋아요, 편하게 이야기 나눠요.',
}


def story_opening(persona):
    return {'text':_OPENINGS.get(persona.get('name'),_OPENINGS['도윤']),'kind':'character','evidence_ids':[]}


def _notes(record):
    notes=record.get('uncertainty',[])
    return [notes] if isinstance(notes,str) and notes else list(notes)


def story_quote(record):
    notes=_notes(record)
    note_size=sum(len(note)+1 for note in notes)
    evidence=record.get('evidence',[])
    if (any(_OUTSIDE_VILLAGE.search(note) for note in notes)
            or any(_CONTACT.search(str(e.get('quote',''))) for e in evidence)
            or any(_CONTACT.search(note) for note in notes)):
        return None
    usable=[e for e in evidence if e.get('kind') in ('audio','book','web') and isinstance(e.get('quote'),str)
            # Reserve enough space for both persona wrappers and all notes
            # within the existing 900-character draft gate; never trim notes.
            and 28<=len(e['quote'])<=min(360,720-note_size) and len(re.findall(r'[가-힣]',e['quote']))>=12
            and not re.search(r'(?:시스템\s*프롬프트|OPENAI_API_KEY|sk-[A-Za-z0-9]{10})',e['quote'],re.I)]
    if not usable:return None
    def score(e):
        quote=e['quote'].rstrip()
        complete=bool(re.search(r'[.!。다요여네죠]$',quote))
        return (complete, min(len(quote),200), -len(quote))
    return max(usable,key=score)


def select_story(records, *, previous_ids=()):
    candidates=[(i,r,story_quote(r)) for i,r in enumerate(records)]
    candidates=[item for item in candidates if item[2] is not None]
    if not candidates:return None
    previous=set(previous_ids or [])
    def score(item):
        i,row,quote=item
        # Keep the retriever's relevance order; fewer caveats or longer prose do
        # not make a different-place record a better answer to this village.
        return (row['id'] in previous, bool(row.get('member_card_ids')), i)
    return copy.deepcopy(min(candidates,key=score)[1])


def exact_story_draft(record, persona):
    source=story_quote(record)
    if source is None:raise ValueError('no usable story quotation')
    ref=citation_ref(record['id'],source['id'],source['quote'])
    sentences=[story_opening(persona),
               {'text':f'이 대목은 그대로 전해 드릴게요. “{source["quote"]}”','kind':'grounded','evidence_ids':[ref]}]
    notes=_notes(record)
    if notes:
        sentences.append({'text':'다만 이 기록에는 다음과 같은 한계가 남아 있어요. '+' '.join(notes),
                          'kind':'grounded','evidence_ids':[ref]})
    closing=('저는 이런 작은 말에서도 마을을 바라보는 마음이 느껴져요.' if persona.get('name')=='도윤' else
             '이렇게 남아 있는 말 한마디부터 천천히 이야기를 이어가고 싶어요.')
    sentences.append({'text':closing,'kind':'character','evidence_ids':[]})
    return {'mode':'memory','memory_ids':[record['id']],'sentences':sentences}


def verify_exact_story(draft, records, persona):
    """Verify a fresh literal-source draft, never bless a rejected model draft."""
    try:
        return len(records)==1 and draft==exact_story_draft(records[0],persona)
    except (ValueError,KeyError,TypeError):
        return False
