"""Bounded lexical ranking with conservative Korean particle normalization."""
import math, re
from collections import Counter
_STOP={'이야기','알려주세요','알려줘','무엇인가요','어떤','어떻게','있나요','대해','대한','관해','관련','마을','아산1리','아산','기억','사진','내용','자료','말','말이','질문','무엇','무슨','있어요','해주세요','설명','궁금해요','있었나요','있습니까','무엇을','어떤가요'}
_SINGLE={'물','길','집','산','논','밭','강','못','샘','밥','술','풀','쌀','땅','불','돌','배','섬','꽃','숲','소','터'}
_PARTICLES=('으로부터','에서부터','에게서','으로는','에서는','에 대해','으로','에서','에게','께서','보다','처럼','하고','이나','에는','에도','까지','부터','와','과','은','는','이','가','을','를','에','의','도','로')
_MARKET_VISIT=re.compile(r'(?<![가-힣])장(?:을)?\s*보(?:러|려고|기\s*위해|러\s*가던)')


def retrieval_query(rewritten, original):
    """Bridge a colloquial market visit to the nouns used in the collection."""
    if _MARKET_VISIT.search(original) and not re.search(r'시장|장터',rewritten):
        return rewritten+' 시장 장터'
    return rewritten


def terms(text):
    result=[]
    for token in re.findall(r'[가-힣A-Za-z0-9]+',text.lower()):
        if token in _STOP: continue
        for suffix in _PARTICLES:
            if token.endswith(suffix) and (len(token)-len(suffix)>=2 or token[:-len(suffix)] in _SINGLE):
                token=token[:-len(suffix)];break
        if token not in _STOP and (len(token)>=2 or token in _SINGLE): result.append(token)
    return list(dict.fromkeys(result))


def quote_phrase(text, candidate_quotes, other_quotes):
    """Find a distinctive multiword phrase despite spacing and a final particle."""
    words = re.findall(r'[가-힣]+', text)
    phrases = set()
    for end in range(2, len(words) + 1):
        last = words[end - 1]
        for suffix in _PARTICLES:
            if len(last) > len(suffix) and last.endswith(suffix):
                last = last[:-len(suffix)]
                break
        for start in range(max(0, end - 4), end - 1):
            phrase = ''.join(words[start:end - 1]) + last
            if len(phrase) >= 4:
                phrases.add(phrase)
    candidate_texts = [re.sub(r'[ \t]+', '', quote) for quote in candidate_quotes]
    other_texts = [re.sub(r'[ \t]+', '', quote) for quote in other_quotes]
    return any(any(phrase in quote for quote in candidate_texts) and
               all(phrase not in quote for quote in other_texts) for phrase in phrases)


def frequencies(documents):
    counts=Counter()
    for d in documents: counts.update(set(terms(d.get('text','')+' '+' '.join(d.get('topics',[])))))
    return counts

def rank(documents, query, limit=6, *, context=None, df=None):
    words=terms(query)[:80]
    if not words or limit<=0:return []
    df=df or frequencies(documents); n=len(documents); scored=[]
    for doc in documents:
        text=(doc.get('text','')+' '+' '.join(doc.get('topics',[]))).lower()
        neighbor=' '.join(x.get('text','') for x in (context or {}).get(doc['id'],[])).lower()
        spaced_text=re.sub(r'(?<=[가-힣])[ \t]+(?=[가-힣])','',text)
        score=0.0
        for word in words:
            weight=1+math.log((n+1)/(df.get(word,0)+1))
            def matches(value):
                return word in value if len(word)>2 else any(t.startswith(word) for t in re.findall(r'[가-힣A-Za-z0-9]+',value))
            own=matches(text); nearby=matches(neighbor)
            if own: score+=weight*2
            elif len(word)>=4 and word in spaced_text: score+=weight*1.5
            elif nearby: score+=weight*.65
        if score>0:
            score/=1+math.log1p(len(text)/250)*.15
            scored.append((score,doc['id'],doc))
    scored.sort(key=lambda v:(-v[0],v[1]))
    return [x[2] for x in scored[:limit]]
