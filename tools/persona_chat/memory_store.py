"""Pinned, private research candidates and their source-backed graph.

AI review is textual entailment only; association never asserts event or identity.
"""
import copy
import hashlib
import json
import sqlite3
from pathlib import Path


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def _topic_id(label):
    return 'topic:' + _sha(label.encode('utf-8'))


def _identifier(value):
    return value.get('id') if isinstance(value, dict) else value


def _safe_source(c):
    return {k: copy.deepcopy(c[k]) for k in ('id', 'kind', 'source_id', 'narrator_id', 'locator', 'media', 'validation', 'title') if k in c}


def book_attribution(source):
    """Explicit document metadata helps distinguish otherwise identical quotes."""
    locator=source.get('locator')
    if source.get('kind')!='book' or not isinstance(locator,dict): return {}
    return {k:locator[k] for k in ('author','book_title') if isinstance(locator.get(k),str) and locator[k].strip() and len(locator[k])<=300}


class MemoryStore:
    def __init__(self, corpus, data_path: Path, expected_sha256: str):
        try:
            raw = Path(data_path).read_bytes()
            if _sha(raw) != expected_sha256:
                raise ValueError()
            data = json.loads(raw)
            root = Path(corpus.root)
            manifest_raw = (root / 'manifest.json').read_bytes()
            pin = _sha(manifest_raw)
            if (type(data['schema_version']) is not int or data['schema_version'] not in (1,2,3) or data['research_private'] is not True or
                data['human_validated'] is not False or data['source_corpus_manifest_sha256'] != pin or
                not isinstance(data['dataset_id'], str) or not isinstance(data['records'], list)):
                raise ValueError()
            manifest = json.loads(manifest_raw)
            required = {'nodes.jsonl', 'edges.jsonl', 'citations.jsonl', 'corpus.sqlite3'}
            if set(manifest['outputs']) != required: raise ValueError()
            snapshot = {}
            for name in required:
                content = (root / name).read_bytes()
                if _sha(content) != manifest['outputs'][name]: raise ValueError()
                snapshot[name] = content
            def read_lines(name):
                return [json.loads(line) for line in snapshot[name].splitlines() if line.strip()]
            citation_list = read_lines('citations.jsonl')
            node_list = read_lines('nodes.jsonl')
            citations = {c['id']: c for c in citation_list}
            nodes = {n['id']: n for n in node_list}
            if len(citations) != len(citation_list) or len(nodes) != len(node_list):
                raise ValueError()
            self._web_bundles = {}; web_packets = {}
            if manifest.get('web_batches'):
                from tools.web_ingest.bundle import validate_bundle
                from tools.web_ingest.adapter import verify_citation, prepare_bundle
                if data['schema_version'] != 3: raise ValueError()
                for batch_pin, batch_path in manifest['web_batches'].items():
                    if batch_path != 'web-batches/'+batch_pin: raise ValueError()
                    batch = validate_bundle(root / batch_path)
                    if batch.manifest_sha256 != batch_pin: raise ValueError()
                    self._web_bundles[batch_pin] = batch
                    web_packets[batch_pin] = {p['candidate']['id']:p for p in prepare_bundle(batch)}
                for source in citation_list:
                    if source.get('kind') != 'web': continue
                    batch = self._web_bundles[source['web_provenance']['batch_manifest_sha256']]
                    verify_citation(source, batch)
                    if nodes[source['id']] != {**source, 'node_type':'evidence'}: raise ValueError()
            elif any(c.get('kind')=='web' for c in citation_list): raise ValueError()
            self._citations, self._nodes = citation_list, nodes
            self._citations_by_id = citations
            self._pin, self._data_pin = pin, expected_sha256
            self._dataset_id = data['dataset_id']
            self._audit = copy.deepcopy(data['records'])
            self._records = {}
            self._reviewed_stories = {}
            for row in data['records']:
                c, review = row['candidate'], row['review']
                ident = c['id']
                web = c.get('source_kind') == 'web'
                if web:
                    from tools.web_ingest.adapter import verify_memory_row
                    if data['schema_version'] != 3: raise ValueError()
                    verify_memory_row(row, self._web_bundles, web_packets)
                if (not isinstance(ident, str) or not ident or ident in self._records or
                    c['status'] != 'research_candidate' or (not web and c['ai_builder_model'] != 'gpt-6.1-terra') or
                    any(c[k] is not False for k in ('human_validated','resident_confirmed','public_allowed','chatbot_eligible')) or
                    review['id'] != ident or review['candidate_sha256'] != _sha(_canonical(c)) or
                    review['verdict'] != 'supported' or (not web and review['ai_reviewer_model'] != 'gpt-6.1-terra') or
                    review['human_validated'] is not False or
                    not isinstance(row['builder_context'], str) or not row['builder_context'].strip() or
                    not isinstance(row['reviewer_context'], str) or not row['reviewer_context'].strip() or
                    row['builder_context'] == row['reviewer_context']):
                    raise ValueError()
                if any(not isinstance(c[k], str) or not c[k].strip() for k in ('title','reported_summary')):
                    raise ValueError()
                if not isinstance(c['topics'], list) or not c['topics'] or any(not isinstance(t,str) or not t.strip() for t in c['topics']) or len(set(c['topics'])) != len(c['topics']):
                    raise ValueError()
                if not isinstance(c['uncertainty'], list) or any(not isinstance(u,str) or not u.strip() for u in c['uncertainty']) or not isinstance(c['evidence'], list) or not c['evidence'] or not isinstance(c['figure_refs'], list):
                    raise ValueError()
                kind=c['source_kind']; narrator=c['narrator_id']
                conversation=data['schema_version']>=2 and c.get('attribution_mode')=='conversation'
                narrators=c.get('narrator_ids',[])
                if conversation and (kind!='audio' or narrator is not None or not isinstance(narrators,list) or
                    not narrators or any(not isinstance(n,str) or not n for n in narrators) or
                    len(set(narrators))!=len(narrators)):raise ValueError()
                if kind not in ('audio','book','web') or (kind == 'audio' and not conversation and (not isinstance(narrator,str) or not narrator)) or (kind in ('book','web') and narrator is not None):
                    raise ValueError()
                sources=set(); evidence=[]; seen=set()
                for ref in c['evidence']:
                    eid,quote=ref['id'],ref['quote']; source=citations[eid]
                    if ((eid,quote) in seen or source['kind'] != kind or source.get('validation',{}).get('quote_eligible',True) is not True or
                        not isinstance(quote,str) or not quote.strip() or quote not in source['text'] or
                        not source.get('source_id') or (kind == 'audio' and
                        (source.get('narrator_id') not in narrators if conversation else source.get('narrator_id') != narrator))):
                        raise ValueError()
                    seen.add((eid,quote)); sources.add(source['source_id']); safe=_safe_source(source); safe['quote']=quote
                    if kind in ('book','web'):
                        text=source['text']; positions=[]; start=0
                        while True:
                            i=text.find(quote,start)
                            if i<0: break
                            positions.append({'start':i,'end':i+len(quote)}); start=i+1
                        safe['quote_spans']=positions; safe['ambiguous_location']=len(positions)>1
                    evidence.append(safe)
                if len(sources)!=1 or (conversation and set(narrators)!={e.get('narrator_id') for e in evidence}): raise ValueError()
                figures=[]
                for f in c['figure_refs']:
                    fid=_identifier(f); figure=citations.get(fid) or nodes[fid]
                    if kind!='book' or figure.get('node_type', 'evidence') != 'evidence' or figure['kind']!='figure' or figure['source_id'] not in sources or fid in {x['id'] for x in figures}:
                        raise ValueError()
                    figures.append(_safe_source(figure))
                self._records[ident]={'id':ident,'title':c['title'],'reported_summary':c['reported_summary'],'topics':copy.deepcopy(c['topics']), 'narrator_id':narrator,'source_kind':kind,'uncertainty':copy.deepcopy(c['uncertainty']),'evidence':evidence,'figure_refs':figures,'ai_reviewed':True,'human_validated':False,'resident_confirmed':False,'public_allowed':False,'chatbot_eligible':False}
                if conversation:self._records[ident].update(attribution_mode='conversation',narrator_ids=copy.deepcopy(narrators))
                if web:self._records[ident]['source_revision_id']=c['source_revision_id']
                scope=c.get('story_scope','atomic');members=c.get('member_card_ids')
                if scope not in ('atomic','topic') or (scope!='topic' and members is not None):raise ValueError()
                if 'story_scope' in c:self._records[ident]['story_scope']=scope
                if scope=='topic':
                    if (data['schema_version']<2 or not isinstance(members,list) or not members or
                        any(not isinstance(i,str) for i in members) or len(members)!=len(set(members))):raise ValueError()
                    self._records[ident]['member_card_ids']=copy.deepcopy(members)
                if 'reviewed_story_card' in row:
                    card=row['reviewed_story_card']
                    fields=('id','title','reported_summary','topics','source_kind','narrator_id','evidence','story_scope','member_card_ids')
                    warning=card.get('uncertainty') if isinstance(card,dict) else None
                    if isinstance(warning,str):warning=[warning] if warning.strip() else []
                    if (data['schema_version']<2 or not isinstance(card,dict) or
                        review.get('reviewed_card_sha256')!=_sha(_canonical(card)) or
                        warning!=c['uncertainty'] or
                        any(card.get(k)!=c.get(k) for k in (*fields,'attribution_mode','narrator_ids'))):raise ValueError()
                    self._reviewed_stories[ident]={'card':copy.deepcopy(card),'review':copy.deepcopy(review),
                        'builder_context':row['builder_context'],'reviewer_context':row['reviewer_context']}
            for record in self._records.values():
                if record.get('story_scope')!='topic':continue
                members=record['member_card_ids']
                if any(i not in self._records or self._records[i].get('story_scope','atomic')!='atomic' for i in members):raise ValueError()
                expected={(e['id'],e['quote']) for i in members for e in self._records[i]['evidence']}
                if {(e['id'],e['quote']) for e in record['evidence']}!=expected:raise ValueError()
            # Web quote eligibility is derived from verified supported rows, not
            # a crawler/corpus flag that can be changed and rehashed on its own.
            supported_web_ids={e['id'] for r in self._records.values() if r['source_kind']=='web' for e in r['evidence']}
            for citation in citation_list:
                if citation.get('kind')=='web' and citation['validation']['quote_eligible'] is not (citation['id'] in supported_web_ids):raise ValueError()
        except (KeyError, TypeError, ValueError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError('invalid research memory dataset or corpus binding') from None

    def source_evidence(self, id):
        """Return an eligible source from the verified snapshot, never the caller corpus."""
        c = self._citations_by_id.get(id) if isinstance(id, str) else None
        if not c or not isinstance(c.get('text'), str) or not c['text'].strip():
            raise KeyError(id)
        v = c.get('validation', {})
        if not isinstance(v, dict) or not c.get('source_id'):
            raise KeyError(id)
        if c.get('kind') == 'audio':
            eligible = bool(c.get('narrator_id')) and v.get('transcript_audio_reviewed') is True and v.get('quote_eligible') is not False
        else:
            eligible = c.get('kind') == 'book' and v.get('quote_eligible') is True
            if c.get('kind') == 'web':
                from tools.knowledge_graph.schema import eligible as source_eligible
                eligible = source_eligible(c)
        if not eligible: raise KeyError(id)
        safe = _safe_source(c)
        safe['text'] = c['text']
        return safe

    def iter_source_evidence(self):
        """Yield independent copies of private research eligible source excerpts."""
        for ident in self._citations_by_id:
            try:
                yield self.source_evidence(ident)
            except KeyError:
                continue

    def search_source_evidence(self, query, limit=12, allowed_ids=None, allowed_origins=None):
        """Rank eligible sources; origins are audio (source_id,narrator_id) or book evidence IDs."""
        from .search import rank
        from .corpus import build_audio_context
        if not isinstance(query, str) or type(limit) is not int or not 0 <= limit <= 12:
            raise ValueError('invalid source search')
        docs = []
        for row in self.iter_source_evidence():
            origin = (row['source_id'], row['narrator_id']) if row['kind'] == 'audio' else row['id']
            if allowed_ids is not None and row['id'] not in allowed_ids: continue
            if allowed_origins is not None and origin not in allowed_origins: continue
            docs.append(row)
        return copy.deepcopy(rank(docs, query, limit, context=build_audio_context([d for d in docs if d['kind']=='audio'])))

    @property
    def dataset_sha256(self):
        return self._data_pin

    @property
    def source_corpus_manifest_sha256(self):
        return self._pin

    @property
    def memories(self):
        return copy.deepcopy(list(self._records.values()))

    def get(self, id):
        return copy.deepcopy(self._records[id])

    def reviewed_story(self,id):
        return copy.deepcopy(self._reviewed_stories[id])

    def topics(self):
        counts={}
        for r in self._records.values():
            for label in r['topics']: counts[label]=counts.get(label,0)+1
        return [{'id':_topic_id(label),'label':label,'count':count} for label,count in sorted(counts.items())]

    def for_topic(self, topic_id, offset=0, limit=20):
        if type(offset) is not int or type(limit) is not int or offset<0 or not 1<=limit<=100:
            raise ValueError('invalid pagination')
        records=[r for r in self._records.values() if any(_topic_id(t)==topic_id for t in r['topics'])]
        return {'records':copy.deepcopy(records[offset:offset+limit]),'total':len(records)}

    def query_text(self, id):
        r=self._records[id]
        attribution=[]
        for evidence in r['evidence']:
            for key,value in book_attribution(evidence).items():
                label=('자료 저자: ' if key=='author' else '책: ')+value
                if label not in attribution:attribution.append(label)
        return '\n'.join([r['title'],r['reported_summary'],*r['topics'],
                          *[self._records[i]['title'] for i in r.get('member_card_ids',[])],*attribution])

    def export_graph(self, destination: Path):
        destination=Path(destination); destination.mkdir(parents=True,exist_ok=False)
        nodes={}; edges=[]
        def add(id,typ,**fields):
            if id in nodes: raise ValueError('duplicate graph node')
            nodes[id]={'id':id,'node_type':typ,**fields}
        def edge(a,b,relation): edges.append({'from':a,'to':b,'relation':relation})
        for ident,gender in [('doyun','male'),('seoyeon','female')]:
            add('persona:'+ident,'fictionalPersona',gender=gender,fictional=True)
        source_ids=set()
        source_narrators={c['id']:c.get('narrator_id') for c in self._citations if c.get('kind')=='audio'}
        searchable_ids={c['id'] for c in self._citations if c.get('kind')!='figure' and c.get('validation',{}).get('quote_eligible',True) is True}
        for item in self._nodes.values():
            if item.get('node_type')!='evidence': continue
            sid=item.get('source_id'); eid=item['id']
            if not sid: continue
            source_key='source:'+sid
            if source_key not in source_ids:
                add(source_key,'originalSource',source_id=sid); source_ids.add(source_key)
            safe={k:copy.deepcopy(item[k]) for k in ('kind','source_id','locator','media','validation') if k in item}
            if source_narrators.get(eid):safe['narrator_id']=source_narrators[eid]
            safe['searchable']=eid in searchable_ids
            add('evidence:'+eid,'sourceEvidence',evidence_id=eid,**safe); edge('evidence:'+eid,source_key,'fromOriginalSource')
        for topic in self.topics(): add(topic['id'],'topic',label=topic['label'],same_event_asserted=False)
        for r in self._records.values():
            mid='memory:'+r['id']; add(mid,'semanticMemoryCandidate',record=copy.deepcopy(r),same_event_asserted=False)
            for member in r.get('member_card_ids',[]):edge(mid,'memory:'+member,'topicIncludesMemory')
            for eid in dict.fromkeys(e['id'] for e in r['evidence']): edge(mid,'evidence:'+eid,'supportEvidence')
            for f in r['figure_refs']: edge(mid,'evidence:'+f['id'],'samePageFigure')
            for t in r['topics']: edge(mid,_topic_id(t),'aboutTopic')
            if r['narrator_id']:
                nid='narrator:'+r['narrator_id']
                if nid not in nodes: add(nid,'sourceNarrator',source_narrator_id=r['narrator_id'],biography_merge_asserted=False)
                edge(mid,nid,'reportedByNarrator')
            for speaker in r.get('narrator_ids',[]):
                nid='narrator:'+speaker
                if nid not in nodes:add(nid,'sourceNarrator',source_narrator_id=speaker,biography_merge_asserted=False)
                edge(mid,nid,'contextContainsNarrator')
            for p in ('doyun','seoyeon'): edge(mid,'persona:'+p,'introducedBy')
        if any(e['from'] not in nodes or e['to'] not in nodes for e in edges): raise ValueError('invalid graph references')
        for filename,values in [('nodes.jsonl',nodes.values()),('edges.jsonl',edges)]:
            with (destination/filename).open('w',encoding='utf-8') as f:
                for v in values: f.write(json.dumps(v,ensure_ascii=False,sort_keys=True)+'\n')
        with sqlite3.connect(destination/'graph.sqlite3') as db:
            db.executescript('CREATE TABLE nodes (id TEXT PRIMARY KEY, json TEXT NOT NULL); CREATE TABLE edges (source TEXT NOT NULL, target TEXT NOT NULL, relation TEXT NOT NULL, FOREIGN KEY(source) REFERENCES nodes(id), FOREIGN KEY(target) REFERENCES nodes(id));')
            db.executemany('INSERT INTO nodes VALUES (?,?)',[(n['id'],json.dumps(n,ensure_ascii=False,sort_keys=True)) for n in nodes.values()])
            db.executemany('INSERT INTO edges VALUES (?,?,?)',[(e['from'],e['to'],e['relation']) for e in edges])
        manifest={'schema_version':1,'dataset_id':self._dataset_id,'dataset_sha256':self._data_pin,'source_corpus_manifest_sha256':self._pin,'research_private':True,'human_validated':False,'same_event_or_identity_inferred':False,'counts':{'nodes':len(nodes),'edges':len(edges),'memories':len(self._records),'source_evidence':sum(n['node_type']=='sourceEvidence' for n in nodes.values())},'outputs':{name:_sha((destination/name).read_bytes()) for name in ('nodes.jsonl','edges.jsonl','graph.sqlite3')}}
        (destination/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return manifest
