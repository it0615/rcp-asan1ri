"""Factual editorial metadata reviewed against the public project reader."""

import re


BOOK_URL = 'https://paiselab.com/RCP/history-book/'
BOOK_SOURCE = {
    'id': 'RCP-BOOK-CONTENTS',
    'title': '기억: 이음 충남 · 아산1리 마을기억 기록집',
    'publisher': '선문대학교 AI소프트웨어학과',
    'url': BOOK_URL,
    'verified_on': '2026-11-22',
}
BOOK_SOURCES = {
    BOOK_SOURCE['id']: BOOK_SOURCE,
    'RCP-BOOK-PHOTO-CHAPTER': dict(BOOK_SOURCE, id='RCP-BOOK-PHOTO-CHAPTER', url=BOOK_URL + '#page=12',
                                   title='기억: 이음 충남 · 그때의 사진, 오늘의 풍경'),
    'RCP-BOOK-PROJECT-METHOD': dict(BOOK_SOURCE, id='RCP-BOOK-PROJECT-METHOD', url=BOOK_URL + '#page=17',
                                    title='기억: 이음 충남 · 주민의 말, 만남의 기록'),
}
_BOOK = re.compile(r'기억\s*[:：]?\s*이음\s*충남|(?:마을\s*기억\s*)?기록집|전자책')
_CONTENTS = re.compile(r'차례|목차|내용|이야기|담겼|담긴|담겨|실렸|실린|무엇|뭐|소개|읽어|다뤘')
_SCENE = re.compile(r'(?:옛날|옛|지난날|예전|그때의)\s*(?:마을\s*)?(?:풍경|모습|장면)')
_COMMUNITY = re.compile(r'아산\s*1\s*리|(?:우리|이|그)\s*마을|마을\s*(?:기억|풍경|모습)')
_METHOD = re.compile(r'어떻게|무슨\s*방식|어떤\s*(?:과정|방식)|제작\s*과정')
_COLLECT = re.compile(r'모았|모은|수집|엮었|제작|만들었')
_EDITIONS = re.compile(r'다른\s*책|언제\s*(?:나왔|출간)|원문\s*전체|누가|명단|이름|연락처|주소|몇\s*쪽')


def book_answer(question, places):
    """Answer editorial questions from the reader's published contents and relevant pages."""
    if _EDITIONS.search(question):
        return None
    if _BOOK.search(question) and len(places) <= 1:
        if _METHOD.search(question) and _COLLECT.search(question):
            return ('아산1리에 여러 차례 찾아가 어르신들과 대화를 나누고, 직접 쓰신 자서전과 마을에서 찍은 사진을 '
                    '함께 살펴 기록집을 엮었어요.', dict(BOOK_SOURCES['RCP-BOOK-PROJECT-METHOD']))
        if _CONTENTS.search(question) and not _SCENE.search(question):
            return ('『기억: 이음 충남』은 옛 고을 아산리 이야기에서 시작해 옛 사진과 오늘의 풍경, '
                    '주민들과의 만남, 장소에 얽힌 기억을 따라가요. '
                    '함께 마을을 걸으며 찍은 사진과 어르신들의 이야기, 기록집을 만든 과정도 실렸어요.',
                    dict(BOOK_SOURCE))
    if _SCENE.search(question) and _COMMUNITY.search(question) and not set(places).difference({'아산1리', '아산리'}):
        return ('기록집에는 오래된 사진첩에 남은 아산리 장마당이 나와요. '
                '옛 사진과 오늘의 마을 길을 나란히 보여 주고, 여민루 곁 영인초등학교의 이름이 '
                '세월에 따라 어떻게 바뀌었는지도 살펴볼 수 있어요.',
                dict(BOOK_SOURCES['RCP-BOOK-PHOTO-CHAPTER']))
    return None
