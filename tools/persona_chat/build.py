"""Build a checksummed immutable research graph from pinned source snapshots."""
import hashlib, json, mimetypes, sqlite3
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def build_corpus(root:Path, output:Path, *, ocr_export:Path, dataset_root:Path)->dict:
    root,output,ocr_export,dataset_root=map(Path,(root,output,ocr_export,dataset_root))
    output.mkdir(parents=True,exist_ok=False)
    config=read(root/'config/active-transcription-dataset.json'); transcript=root/config['accepted_transcripts_path']; dataset_path=dataset_root/'dataset.json'; dataset=read(dataset_path); export=read(ocr_export)
    if sha(transcript)!=config['accepted_transcripts_sha256']: raise ValueError('transcript sha256 mismatch')
    if sha(dataset_path)!=export['source_dataset_sha256']: raise ValueError('dataset sha256 mismatch')
    registry={}; asset_ids={}
    for name, meta in dataset['assets'].items():
        if Path(name).name!=name: raise ValueError('unsafe asset name')
        path=dataset_root/'media'/name
        if sha(path)!=meta['sha256']: raise ValueError('asset sha256 mismatch: '+name)
        key='media-'+meta['sha256']; asset_ids[name]=key
        registry[key]={'sha256':meta['sha256'],'mime':meta.get('mime') or mimetypes.guess_type(name)[0], 'path':str(path.resolve())}
    nodes={}; edges=[]; citations=[]
    def node(id,node_type,**kw):
        if id in nodes: raise ValueError('duplicate node '+id)
        nodes[id]={'id':id,'node_type':node_type,**kw}
    def edge(a,b,relation): edges.append({'from':a,'to':b,'relation':relation})
    def source(id,kind):
        if id not in nodes: node(id,'source',kind=kind)
    groups={}
    lexicon=('은행나무','방앗간','학교','아산향교','여민루','영인산','농사','농업','벼','쌀','논','밭','복숭아','마을','시장','우물','샘','교회','도로','다리','축제','부녀회','새마을','전쟁','일제','사진','가족','기름','장터','결혼')
    def topics(text): return [term for term in lexicon if term in text]
    def link_topics(eid,text):
        matched=topics(text)
        for label in matched:
            tid='topic:'+label
            if tid not in nodes: node(tid,'topic',label=label,method='literal_lexicon')
            edge(tid,eid,'mentions_topic')
        return matched
    def add_statement(eid,cite):
        sid='statement:'+eid; narrator=cite.get('narrator_id')
        node(sid,'statement',evidence_id=eid,text=cite['text'],narrator_id=narrator)
        edge(eid,sid,'supports'); citations.append(cite)
        for topic in (cite['topics'] or ['미분류']):
            group=(narrator or 'book:'+cite['source_id'],topic,sid if topic=='미분류' else '')
            groups.setdefault(group,[]).append(sid)
    for pid in ('persona:doyun','persona:seoyeon'): node(pid,'persona',fictional=True)
    rows=[json.loads(line) for line in transcript.read_text(encoding='utf-8').splitlines() if line.strip()]
    audio_media={}
    for row in rows:
        src=row['source_id']; identity=row['source_identity']
        if src in audio_media:
            if audio_media[src][1]!=identity['wav_sha256']: raise ValueError('inconsistent audio identity '+src)
            continue
        candidate=Path(row.get('collection_root',root))/'data'/'pcm'/(src+'.wav')
        if not candidate.is_file(): raise FileNotFoundError('missing audio '+src)
        if candidate.is_file():
            checksum=sha(candidate)
            if checksum!=identity['wav_sha256']: raise ValueError('audio sha256 mismatch '+src)
            key='media-'+checksum; registry[key]={'sha256':checksum,'mime':'audio/wav','path':str(candidate.resolve())}
            audio_media[src]=(key,checksum)
    for row in rows:
        src=row['source_id']; eid=row['segment_id']; source(src,'audio'); identity=row['source_identity']; start=row['start_sample']; end=row['end_sample']; rate=row['sample_rate']
        if not (0<=start<end<=identity['num_samples'] and rate>0): raise ValueError('invalid sample bounds '+eid)
        validation={'transcript_audio_reviewed':bool((row.get('review_record') or {}).get('payload',{}).get('transcript_audio_reviewed',bool(row.get('public_saved_review')))), 'semantic_reviewed':False,'resident_confirmed':row.get('resident_confirmed',False),'public_allowed':row.get('public_allowed',False),'chatbot_eligible':row.get('chatbot_eligible',False)}
        loc={'start_sample':start,'end_sample':end,'sample_rate':rate}; cite={'id':eid,'kind':'audio','text':row['verbatim_reviewed'],'title':eid,'source_id':src,'narrator_id':row['person_id'],'locator':loc,'validation':validation,'topics':[]}
        if src in audio_media: cite['media']={'audio':audio_media[src][0]}
        node(eid,'evidence',kind='audio',source_id=src,locator=loc,media=cite.get('media',{}),validation=validation,raw=row); edge(src,eid,'contains'); cite['topics']=link_topics(eid,cite['text']); narrator='narrator:'+row['person_id'];
        if narrator not in nodes: node(narrator,'narrator',source_person_id=row['person_id'])
        edge(narrator,eid,'spoke'); add_statement(eid,cite)
    pages={p['parent_id']:p for p in export['pages']}; items=dataset['items']; bysrc={x['source_id']:x['id'] for x in items if x['kind']=='text'}
    for item in items:
        eid=item['id']; src=item['source_id']; source(src,'book_page'); evidence=item['evidence']; locator={'page':item['title']}
        if item['kind']=='figure': locator['bbox']=evidence.get('bbox')
        media={k:asset_ids[evidence[k]] for k in ('image','original','crop') if evidence.get(k) in asset_ids}
        validation={'human_validated':False,'resident_confirmed':False,'public_allowed':False,'chatbot_eligible':False,'machine_generated':True}
        page=pages.get(eid); text=(page or {}).get('text',item.get('initial',{}).get('text',''))
        node(eid,'evidence',kind='book' if item['kind']=='text' else 'figure',source_id=src,locator=locator,media=media,validation=validation,raw=item,ocr_review=page); edge(src,eid,'contains')
        if item['kind']=='figure' and src in bysrc: edge(bysrc[src],eid,'illustrated_by')
        # Clean assembled OCR is research-only; unresolved pages never become quotes.
        clean=bool(page and type(page.get('page_human_approved')) is bool and type(page.get('text')) is str and type(page.get('assembly_has_conflicts')) is bool and page['assembly_has_conflicts'] is False and all(type(page.get(k)) is list and not page[k] for k in ('human_conflicts','machine_human_conflicts','human_work_pending','remaining_uncertainty_ranges')))
        if item['kind']=='text' and clean and text:
            state={**validation,'human_validated':bool(page.get('page_human_approved',False)), 'research_only':True,'quote_eligible':True}
            add_statement(eid,{'id':eid,'kind':'book','text':text,'title':item['title'],'source_id':src,'locator':locator,'media':media,'validation':state,'topics':link_topics(eid,text)})
        if item['kind']=='figure':
            captions=item.get('baseline',{}).get('captions',[])
            caption_text='\n'.join(c.get('text','') for c in captions if c.get('text'))
            if caption_text:
                citations.append({'id':eid,'kind':'figure','text':caption_text,'title':item['title'],'source_id':src,'locator':locator,'media':media,'validation':{**validation,'research_only':True,'quote_eligible':False,'caption_unverified':True},'topics':link_topics(eid,caption_text)})
    for index,candidate in enumerate(export.get('page_ocr_candidates',[])):
        src=candidate['source_id']; source(src,'book_page'); eid='ocr-candidate:'+hashlib.sha256(json.dumps(candidate,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if eid in nodes: eid+=':'+str(index)
        node(eid,'evidence',kind='ocr_candidate',source_id=src,validation={'human_validated':False,'public_allowed':False,'chatbot_eligible':False},raw=candidate); edge(src,eid,'contains')
    for (owner,topic,discriminator),statement_ids in sorted(groups.items()):
        mid='memory:'+hashlib.sha256((owner+'\0'+topic+'\0'+discriminator).encode()).hexdigest()
        narrator=owner if not owner.startswith('book:') else None
        node(mid,'memory',statement_ids=statement_ids,topics=[topic],narrator_id=narrator,grouping='unclassified_atomic' if discriminator else 'literal_topic_candidate',same_event_asserted=False,human_confirmed=False)
        for sid in statement_ids: edge(sid,mid,'groups')
        if narrator: edge('narrator:'+narrator,mid,'narrates')
        if topic!='미분류': edge('topic:'+topic,mid,'groups_by_topic')
        for pid in ('persona:doyun','persona:seoyeon'): edge(mid,pid,'presented_by')
    if any(e['from'] not in nodes or e['to'] not in nodes for e in edges): raise ValueError('dangling graph reference')
    for name,values in [('nodes.jsonl',nodes.values()),('edges.jsonl',edges),('citations.jsonl',citations)]:
        with (output/name).open('w',encoding='utf-8') as f:
            for value in values: f.write(json.dumps(value,ensure_ascii=False,sort_keys=True)+'\n')
    db=sqlite3.connect(output/'corpus.sqlite3'); db.executescript('DROP TABLE IF EXISTS nodes; DROP TABLE IF EXISTS edges; DROP TABLE IF EXISTS citations; CREATE TABLE nodes (id TEXT PRIMARY KEY, json TEXT NOT NULL); CREATE TABLE edges (source TEXT, target TEXT, relation TEXT); CREATE TABLE citations (id TEXT PRIMARY KEY, json TEXT NOT NULL);')
    db.executemany('INSERT INTO nodes VALUES (?,?)',[(k,json.dumps(v,ensure_ascii=False)) for k,v in nodes.items()]); db.executemany('INSERT INTO edges VALUES (?,?,?)',[(e['from'],e['to'],e['relation']) for e in edges]); db.executemany('INSERT INTO citations VALUES (?,?)',[(c['id'],json.dumps(c,ensure_ascii=False)) for c in citations]); db.commit(); db.close()
    manifest={'schema_version':1,'inputs':{'transcripts_sha256':sha(transcript),'dataset_sha256':sha(dataset_path),'ocr_export_sha256':sha(ocr_export)},'counts':{'nodes':len(nodes),'edges':len(edges),'citations':len(citations),'transcripts':len(rows),'pages':sum(i['kind']=='text' for i in items),'figures':sum(i['kind']=='figure' for i in items),'ocr_candidates':len(export.get('page_ocr_candidates',[]))},'media':registry,'outputs':{name:sha(output/name) for name in ('nodes.jsonl','edges.jsonl','citations.jsonl','corpus.sqlite3')}}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); return manifest
