"""Deterministic registration of pinned evidence, distinct from semantic review."""
import copy
import hashlib
import json
import os
from pathlib import Path

KINDS=('audio','book','figure','ocr_candidate','web')


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _lines(raw):
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _json(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


class CollectiveArchive:
    def __init__(self, corpus, memory_store):
        try:
            root=Path(corpus.root)
            manifest_raw=(root/'manifest.json').read_bytes()
            self._pin=_sha(manifest_raw)
            if self._pin!=memory_store.source_corpus_manifest_sha256: raise ValueError()
            manifest=json.loads(manifest_raw)
            required={'nodes.jsonl','citations.jsonl','edges.jsonl','corpus.sqlite3'}
            if set(manifest['outputs'])!=required: raise ValueError()
            snapshot={name:(root/name).read_bytes() for name in required}
            if any(_sha(snapshot[name])!=manifest['outputs'][name] for name in required): raise ValueError()
            nodes=_lines(snapshot['nodes.jsonl']); citations=_lines(snapshot['citations.jsonl'])
            evidence=[n for n in nodes if n.get('node_type')=='evidence']
            if any(n.get('kind') not in KINDS or not isinstance(n.get('id'),str) or not n['id'] for n in evidence): raise ValueError()
            if len({n['id'] for n in nodes})!=len(nodes) or len({c['id'] for c in citations})!=len(citations): raise ValueError()
            by_id={n['id']:n for n in evidence}; cite={c['id']:c for c in citations}
            if not set(cite)<=set(by_id) or any(by_id[i]['kind']!=c['kind'] for i,c in cite.items()): raise ValueError()
            links={i:set() for i in by_id}
            for memory in memory_store.memories:
                for ref in memory['evidence']+memory['figure_refs']:
                    if ref['id'] not in links: raise ValueError()
                    links[ref['id']].add(memory['id'])
            self._data_pin=memory_store.dataset_sha256
            self._records={}
            pages={n.get('source_id'):n for n in evidence if n.get('kind')=='book'}
            for ident,n in sorted(by_id.items()):
                c=cite.get(ident,{}); kind=n['kind']
                try: eligible_source=memory_store.source_evidence(ident); eligible=True
                except KeyError: eligible_source=None; eligible=False
                # Only explicitly selected fields leave the private source snapshot.
                row={'id':ident,'kind':kind,'linked_memory_ids':sorted(links[ident]),'quote_eligible':eligible,
                     'shared_guides':['doyun','seoyeon'],'registration':'sourceMemory',
                     'human_validated':False,'resident_confirmed':False,'public_allowed':False,'chatbot_eligible':False}
                parent=pages.get(n.get('source_id'),{}) if kind=='ocr_candidate' else {}
                for key in ('source_id','narrator_id','locator','media','title'):
                    value=c.get(key,n.get(key,parent.get(key)))
                    if value is not None: row[key]=copy.deepcopy(value)
                validation=c.get('validation',n.get('validation',{}))
                row['validation']={k:v for k,v in validation.items() if isinstance(v,(bool,type(None))) and k in ('quote_eligible','human_validated','resident_confirmed','public_allowed','chatbot_eligible','transcript_audio_reviewed','semantic_reviewed','machine_generated','research_only','caption_unverified')}
                raw=n.get('raw') or {}; review=n.get('ocr_review') or {}
                if kind=='ocr_candidate':
                    if isinstance(raw.get('text'),str): row['alternative_text']=raw['text']
                    row['held_reason']='OCR 대안: 원문 확정 및 인용 보류'
                else:
                    text=c.get('text')
                    if not isinstance(text,str) and kind=='book': text=review.get('text') or (raw.get('initial') or {}).get('text')
                    if isinstance(text,str): row['text']=text
                    if not eligible:
                        row['held_reason']=('웹 원문 또는 독립 주장 검토 보류' if kind=='web' else 'OCR 조립 결과 또는 검토 상태가 인용 조건을 충족하지 않음' if kind=='book' else ('캡션 미확인' if not c.get('text') else '캡션 검증 전 그림 자료') if kind=='figure' else '검토된 전사 인용 조건 미충족')
                self._records[ident]=row
            self._ids={kind:sorted(i for i,r in self._records.items() if r['kind']==kind) for kind in KINDS if kind!='web' or any(r['kind']=='web' for r in self._records.values())}
        except (OSError,ValueError,KeyError,TypeError,AttributeError,json.JSONDecodeError):
            raise ValueError('invalid collective archive snapshot') from None

    def get(self, ident):
        return copy.deepcopy(self._records[ident])

    def list_records(self, kind=None, query='', offset=0, limit=20):
        if kind is not None and kind not in KINDS or not isinstance(query,str) or len(query)>200 or type(offset) is not int or offset<0 or offset>100000 or type(limit) is not int or not 1<=limit<=100:
            raise ValueError('invalid archive query')
        q=query.casefold().strip(); rows=[r for r in self._records.values() if (kind is None or r['kind']==kind) and (not q or q in ' '.join(str(r.get(k,'')) for k in ('id','text','alternative_text','title','source_id')).casefold())]
        return {'total':len(rows),'records':copy.deepcopy(rows[offset:offset+limit])}

    def coverage(self):
        return {'ids_by_kind':copy.deepcopy(self._ids),'counts':{k:len(v) for k,v in self._ids.items()},'registered':len(self._records),'searchable':len(self._records),'text_searchable':sum(bool((r.get('text') or r.get('alternative_text') or '').strip()) for r in self._records.values()),'quote_eligible':sum(r['quote_eligible'] for r in self._records.values()),'held':sum(not r['quote_eligible'] for r in self._records.values()),'linked_to_ai_memory':sum(bool(r['linked_memory_ids']) for r in self._records.values()),'source_corpus_manifest_sha256':self._pin,'memory_dataset_sha256':self._data_pin}

    def export(self,destination):
        destination=Path(destination)
        def private_parent(path):
            try:
                os.mkdir(path, 0o700)
            except FileNotFoundError:
                private_parent(path.parent)
                try: os.mkdir(path, 0o700)
                except FileExistsError:
                    if not path.is_dir(): raise
            except FileExistsError:
                if not path.is_dir(): raise
        private_parent(destination.parent)
        os.mkdir(destination, 0o700)
        def write_private(path, data):
            fd=os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as f: f.write(data)
        nodes=[{'id':'persona:'+p,'node_type':'fictionalGuide'} for p in ('doyun','seoyeon')]; edges=[]
        for ident in sorted(self._records):
            nodes.extend([{'id':'sourceMemory:'+ident,'node_type':'sourceMemory','evidence_id':ident},{'id':'sourceEvidence:'+ident,'node_type':'sourceEvidence','evidence_id':ident}])
            edges.append({'from':'sourceMemory:'+ident,'to':'sourceEvidence:'+ident,'relation':'sourceEvidence'})
            edges.extend({'from':'sourceMemory:'+ident,'to':'persona:'+p,'relation':'sharedGuide'} for p in ('doyun','seoyeon'))
        for name,values in [('records.jsonl',self._records.values()),('nodes.jsonl',nodes),('edges.jsonl',edges)]:
            write_private(destination/name,b''.join(_json(v)+b'\n' for v in values))
        manifest={'schema_version':1,'source_corpus_manifest_sha256':self._pin,'memory_dataset_sha256':self._data_pin,'coverage':self.coverage(),'research_private':True,'human_validated':False,'resident_confirmed':False,'public_allowed':False,'chatbot_eligible':False,'outputs':{name:_sha((destination/name).read_bytes()) for name in ('records.jsonl','nodes.jsonl','edges.jsonl')}}
        write_private(destination/'manifest.json',_json(manifest)+b'\n')
        return manifest
