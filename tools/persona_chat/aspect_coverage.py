"""Strict bounded aspect coverage contracts and deterministic set cover."""
from itertools import combinations


def validate_aspects(result):
    if not isinstance(result,dict) or set(result)!={'aspects'} or not isinstance(result['aspects'],list) or not 1<=len(result['aspects'])<=8:
        raise ValueError('invalid question aspects')
    aspects=result['aspects']
    if any(not isinstance(x,str) or not x.strip() or x!=x.strip() or len(x)>120 for x in aspects) or len(aspects)!=len(set(aspects)):
        raise ValueError('invalid question aspects')
    return aspects


def validate_coverage(result,ids,count):
    if not isinstance(result,dict) or set(result)!={'coverage'} or not isinstance(result['coverage'],dict) or set(result['coverage'])!=set(ids) or len(ids)!=len(set(ids)):
        raise ValueError('invalid coverage')
    found={}
    aliases={'a'+str(i+1):i for i in range(count)}
    for ident,indexes in result['coverage'].items():
        if not isinstance(ident,str) or not isinstance(indexes,list):raise ValueError('invalid coverage')
        if any(not isinstance(x,str) or x not in aliases for x in indexes):raise ValueError('invalid coverage')
        found[ident]={aliases[x] for x in indexes}
    if set(found)!=set(ids):raise ValueError('invalid coverage')
    return {i:found[i] for i in ids}


def best_cover(coverage,count,score,max_items=3):
    ids=list(coverage);target=set(range(count));best=None
    for n in range(1,min(max_items,len(ids))+1):
        for group in combinations(ids,n):
            if set().union(*(coverage[x] for x in group))!=target:continue
            cost=score(list(group))
            if cost is None:continue
            key=(cost,n,tuple(ids.index(x) for x in group))
            if best is None or key<best[0]:best=(key,list(group))
    return best[1] if best else []
