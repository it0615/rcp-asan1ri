import copy
import hashlib
import datetime
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from .search import rank, frequencies, terms
from .build import sha

# Only whole request/function tokens and bounded grammatical suffixes are removed.
_FIGURE_STOP={'사진','도판','그림','이미지','화보','출처','설명','캡션','후보','보여','찾아','검색','알려','확인','소개','볼','보고','주세요','줘','보여주세요','찾아주세요','검색해주세요','알려주세요','확인해주세요','소개해주세요','붙은','있는','해주세요','부탁합니다','부탁해요','해줘','찾기','보여줘','찾아줘','원해요','싶어요','사진들','후보들'}
_FIGURE_SUFFIXES=('에서라는','이라는','라는','이라고','이라고는','으로부터','에서부터','에서는','으로는','에게서','으로','에서','에게','께서','까지','부터','에는','에도','처럼','보다','하고','이나','와','과','은','는','이','가','을','를','에','의','도','로')
_DATE=re.compile(r'(?<![0-9])([0-9]{4})(?:년\s*([0-9]{1,2})월\s*([0-9]{1,2})일|[.\-/]([0-9]{1,2})[.\-/]([0-9]{1,2}))(?![0-9])')
def figure_terms(text):
    def date(m):
        y=int(m.group(1)); month=int(m.group(2) or m.group(4)); day=int(m.group(3) or m.group(5))
        try: datetime.date(y,month,day)
        except ValueError: return ' invaliddateanchor '
        return ' date%04d%02d%02d ' % (y,month,day)
    text=_DATE.sub(date,text.lower())
    result=[]
    for match in re.finditer(r'[가-힣a-z0-9]+',text):
        token=match.group()
        if token.startswith('date') and re.fullmatch(r'date[0-9]{8}',token):
            result.append((token,token,'date')); continue
        original=token; removed=[]
        for _ in range(3):
            if token in _FIGURE_STOP: break
            suffix=next((x for x in _FIGURE_SUFFIXES if token.endswith(x) and len(token)>len(x)),None)
            if not suffix: break
            token=token[:-len(suffix)]; removed.append(suffix)
            if suffix in ('에서라는','이라는','라는','이라고','이라고는'): break
        if token and token not in _FIGURE_STOP:
            description=bool(re.match(r'\s*(?:설명|캡션|문구|글귀)(?:[은는이가을를의도]|\s|$)',text[match.end():]))
            quoted=(match.start()>0 and text[match.start()-1] in '\"\'“‘' and match.end()<len(text) and text[match.end()] in '\"\'”’')
            mode='bare' if not removed else ('quoted' if len(removed)==1 and removed[0] in ('에서라는','이라는','라는','이라고','이라고는') and (description or quoted) else 'ambiguous')
            result.append((original,token,mode))
    return list(dict.fromkeys(result))

def build_audio_context(citations):
    """At most six nearby same-source, same-speaker excerpts within 30 seconds."""
    groups={}; result={}
    for c in citations:
        if c.get('kind')!='audio': continue
        result[c['id']]=[]
        loc=c.get('locator',{}); rate=loc.get('sample_rate',0)
        if not rate or not c.get('source_id') or not c.get('narrator_id'): continue
        groups.setdefault((c['source_id'],c['narrator_id']),[]).append(c)
    for group in groups.values():
        group.sort(key=lambda c:c['locator']['start_sample']/c['locator']['sample_rate'])
        for i,c in enumerate(group):
            loc=c['locator']; start=loc['start_sample']/loc['sample_rate']; end=loc['end_sample']/loc['sample_rate']; neighbors=[]
            for j,other in enumerate(group):
                if i==j: continue
                ol=other['locator']; os=ol['start_sample']/ol['sample_rate']; oe=ol['end_sample']/ol['sample_rate']
                distance=max(0,os-end,start-oe)
                if distance<=30: neighbors.append((distance,abs(j-i),j,other))
            for _,_,_,other in sorted(neighbors,key=lambda x:(x[0],x[1],x[2]))[:6]:
                result[c['id']].append({'id':other['id'],'text':other.get('text','')})
    return result

class Corpus:
    def __init__(self,corpus_dir:Path, *, verified_media_cache_path=None, expected_media_cache_receipt_sha256=None):
        self.root=Path(corpus_dir); manifest_raw=(self.root/'manifest.json').read_bytes(); self.manifest=json.loads(manifest_raw)
        self.verified_media_cache_path=None
        if verified_media_cache_path is not None or expected_media_cache_receipt_sha256 is not None:
            try:
                if not isinstance(verified_media_cache_path,str) or not verified_media_cache_path or not Path(verified_media_cache_path).is_absolute() or not Path(verified_media_cache_path).is_dir(): raise ValueError()
                if not isinstance(expected_media_cache_receipt_sha256,str) or not re.fullmatch(r'[0-9a-f]{64}',expected_media_cache_receipt_sha256): raise ValueError()
                cache=Path(verified_media_cache_path)
                fd=os.open(cache/'receipt.json',os.O_RDONLY | getattr(os,'O_NOFOLLOW',0) | os.O_NONBLOCK)
                with os.fdopen(fd,'rb') as f:
                    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode): raise ValueError()
                    raw=f.read()
                if hashlib.sha256(raw).hexdigest()!=expected_media_cache_receipt_sha256: raise ValueError()
                receipt=json.loads(raw)
                media=self.manifest['media']
                expected={ident:meta['sha256'] for ident,meta in media.items()}
                if any(not isinstance(v,str) or not re.fullmatch(r'[0-9a-f]{64}',v) for v in expected.values()): raise ValueError()
                if receipt['corpus_manifest_sha256']!=hashlib.sha256(manifest_raw).hexdigest() or receipt['blobs']!=expected: raise ValueError()
                self.verified_media_cache_path=cache
            except (ValueError,TypeError,KeyError,OSError,AttributeError): raise ValueError('invalid verified media cache') from None
        required={'nodes.jsonl','edges.jsonl','citations.jsonl','corpus.sqlite3'}
        if set(self.manifest.get('outputs',{}))!=required: raise ValueError('incomplete output manifest')
        for name,expected in self.manifest['outputs'].items():
            if sha(self.root/name)!=expected: raise ValueError('corpus sha256 mismatch: '+name)
        def lines(name): return [json.loads(x) for x in (self.root/name).read_text().splitlines() if x.strip()]
        self.nodes={n['id']:n for n in lines('nodes.jsonl')}; self.edges=lines('edges.jsonl'); self.citations=lines('citations.jsonl'); self.memories=[n for n in self.nodes.values() if n['node_type']=='memory']; self.audio_context=build_audio_context(self.citations); self.quote_documents=[x for x in self.citations if x['kind']!='figure' and x['validation'].get('quote_eligible',True)]; self.figure_documents=[x for x in self.citations if x['kind']=='figure']; self.quote_df=frequencies(self.quote_documents); self.figure_df=frequencies(self.figure_documents)
    def search(self,query:str,limit:int=6)->list: return rank(self.quote_documents,query,limit,context=self.audio_context,df=self.quote_df)
    def search_figures(self,query:str,limit:int=4)->list:
        anchors=figure_terms(query)
        if not anchors or any(raw=='invaliddateanchor' for raw,_,_ in anchors) or limit<=0: return []
        matches=[]
        for doc in self.figure_documents:
            tokens=figure_terms(doc.get('text',''))
            if all(any((raw==caption_raw if mode in ('date','ambiguous') else (a==caption_raw if mode=='quoted' and len(a)==1 else a in caption_raw)) for caption_raw,_,_ in tokens) for raw,a,mode in anchors):
                matches.append(doc)
        return matches[:limit]

    def figure_candidates(self, query: str, limit: int = 16) -> list:
        """Bounded caption-only recall; selection must verify meaning separately."""
        words=re.findall(r'[가-힣a-z0-9]+',query.lower())
        grams={w[i:i+2] for w in words for i in range(len(w)-1)}
        scored=[]; seen=set()
        for doc in self.figure_documents:
            caption=doc.get('text')
            if not isinstance(caption,str) or not caption.strip() or caption in seen: continue
            compact=re.sub(r'[^가-힣a-z0-9]','',caption.lower())
            score=sum(g in compact for g in grams)
            if score: scored.append((score,doc)); seen.add(caption)
        scored.sort(key=lambda item:-item[0])
        return copy.deepcopy([doc for _,doc in scored[:max(0,min(limit,16))]])

    def verify_media(self,id:str):
        """Return a verified private snapshot handle; caller must close it."""
        meta=self.manifest['media'][id]; path=self.verified_media_cache_path/meta['sha256'] if self.verified_media_cache_path is not None else Path(meta['path']); flags=os.O_RDONLY | getattr(os,'O_NOFOLLOW',0) | os.O_NONBLOCK
        fd=os.open(path,flags); f=os.fdopen(fd,'rb'); snapshot=tempfile.TemporaryFile(mode='w+b')
        try:
            before=os.fstat(fd)
            if not stat.S_ISREG(before.st_mode): raise ValueError('invalid media file')
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b''):
                h.update(block); snapshot.write(block)
            after=os.fstat(fd)
            if (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns) or h.hexdigest()!=meta['sha256']: raise ValueError('media sha256 or file identity mismatch')
            snapshot.seek(0); return snapshot
        except BaseException:
            snapshot.close(); raise
        finally:
            f.close()
    def evidence(self,id:str)->dict:
        n=self.nodes[id]
        if n['node_type']!='evidence': raise KeyError(id)
        return n
    def neighbors(self,id:str)->dict:
        if id not in self.nodes: raise KeyError(id)
        edges=[e for e in self.edges if id in (e['from'],e['to'])]
        return {'nodes':[self.nodes[n] for n in sorted({e['to'] if e['from']==id else e['from'] for e in edges})], 'edges':edges}
