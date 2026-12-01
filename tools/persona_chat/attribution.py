"""Conservative lexical connection check for selected book quotations.

This is a research guard, not semantic or human verification; it can reduce recall.
"""
import re
import unicodedata
from .search import terms

# Request words and interrogatives are not evidence of a subject connection.
_GENERIC = {'그것','그거','그곳','그분','그때','이것','이거','저것','저거',
            '어땠나요','어땠어요','어떠한','알려줘요','알려주세요','설명해주세요',
            '궁금합니다','궁금해요','무엇인가요','이야기','이야기가','이야기를',
            '어떤가요','있었나요','있나요','있습니까','말씀해주세요','대한','대해서',
            '이유가','언제인가요','몇년도','몇년','몇살','얼마나','어디인가요',
            '확인된','확정된','정확한','관련된','검증된','확실한','알려진'}
_PRONOUN = re.compile(r'(?:그것|그거|그곳|그분|그때|이것|이거|저것|저거)')

def _anchors(text):
    text=unicodedata.normalize('NFKC',text).lower()
    return [w for w in terms(text) if len(w)>=3 and w not in _GENERIC
            and not re.search(r'\d',w)
            and not re.search(r'(?:인가요|나요|세요|습니까|까요|주세요|해요|했나요|였나요)$',w)]

def filter_book_quotes(choices, lookup, question, history):
    anchors=_anchors(question)
    if not anchors and _PRONOUN.search(question):
        for previous in reversed(history[-3:]):
            anchors=_anchors(previous)
            if anchors: break
    if not anchors: return choices
    return [choice for choice in choices if lookup[choice['id']].get('kind')!='book'
            or any(w in unicodedata.normalize('NFKC',choice['quote']).lower() for w in anchors)]
