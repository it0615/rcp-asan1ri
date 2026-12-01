"""Build a new private release; inputs and running services are never mutated."""
import copy
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from .bundle import FLAGS,H,J,decode_json,jsonl,read_regular,require,validate_bundle
from .adapter import (prepare_bundle,validate_reviews,canonical_citation,memory_row,
                      admission_reasons)


def write_json(path,obj):
    path.write_bytes(J(obj)+b'\n')


def write_lines(path,items):
    path.write_bytes(b''.join(J(item)+b'\n' for item in items))


def read_lines(path):
    return jsonl(path.read_bytes())


def _corpus_db(path,nodes,edges,citations):
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE nodes(id TEXT PRIMARY KEY,json TEXT NOT NULL); CREATE TABLE edges(source TEXT,target TEXT,relation TEXT); CREATE TABLE citations(id TEXT PRIMARY KEY,json TEXT NOT NULL);')
        db.executemany('INSERT INTO nodes VALUES(?,?)',[(n['id'],J(n).decode()) for n in nodes])
        db.executemany('INSERT INTO edges VALUES(?,?,?)',[(e['from'],e['to'],e['relation']) for e in edges])
        db.executemany('INSERT INTO citations VALUES(?,?)',[(c['id'],J(c).decode()) for c in citations])


def _typed_db(path,nodes,edges):
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE nodes(id TEXT PRIMARY KEY,type TEXT,payload TEXT); CREATE TABLE edges(source TEXT,target TEXT,relation TEXT,nature TEXT); CREATE INDEX edge_source ON edges(source); CREATE INDEX edge_target ON edges(target); CREATE INDEX edge_relation ON edges(relation); CREATE INDEX node_type ON nodes(type); CREATE TABLE statements(id TEXT PRIMARY KEY,status TEXT,predicate TEXT,subject_label TEXT,object_label TEXT,subject_kind TEXT,object_kind TEXT,payload TEXT); CREATE TABLE qualifiers(statement_id TEXT,category TEXT,kind TEXT,raw TEXT,scope TEXT); CREATE INDEX q_stmt ON qualifiers(statement_id);')
        db.executemany('INSERT INTO nodes VALUES(?,?,?)',[(n['id'],n['type'],J(n).decode()) for n in nodes])
        db.executemany('INSERT INTO edges VALUES(?,?,?,?)',[(e['from'],e['to'],e['relation'],e['nature']) for e in edges])
        for s in (n for n in nodes if n['type']=='Statement'):
            a=s['assertion'] if isinstance(s['assertion'],dict) else {};sub=a.get('subject',{});obj=a.get('object',{})
            val=lambda ent,key:ent.get(key) if isinstance(ent,dict) and isinstance(ent.get(key),str) else None
            db.execute('INSERT INTO statements VALUES(?,?,?,?,?,?,?,?)',(s['id'],s['status'],val(a,'predicate'),val(sub,'label'),val(obj,'label'),val(sub,'kind'),val(obj,'kind'),J(s).decode()))
            for field in ('times','values'):
                for q in a.get(field,[]) if isinstance(a.get(field),list) else []:
                    if isinstance(q,dict):db.execute('INSERT INTO qualifiers VALUES(?,?,?,?,?)',(s['id'],field,val(q,'kind'),val(q,'raw'),val(q,'applies_to')))
            for place in a.get('places',[]) if isinstance(a.get('places'),list) else []:
                if isinstance(place,str):db.execute('INSERT INTO qualifiers VALUES(?,?,?,?,?)',(s['id'],'places','Place',place,'statement'))


def _load_base(base,graph):
    from tools.persona_chat.corpus import Corpus
    from tools.persona_chat.memory_store import MemoryStore
    from tools.persona_chat.graphrag import GraphRAGRetriever
    from tools.knowledge_graph import KnowledgeGraph,load_inputs
    corpus=Corpus(base/'corpus-v3');raw=read_regular(base,'memory-data-v1.json');data=decode_json(raw)
    store=MemoryStore(corpus,base/'memory-data-v1.json',H(raw))
    GraphRAGRetriever(store,None,base/'memory-graph-v1',H(read_regular(base,'memory-graph-v1/manifest.json')))
    inputs=load_inputs(base)
    kg=KnowledgeGraph(graph)
    try:
        nodes=read_lines(graph/'nodes.jsonl');edges=read_lines(graph/'edges.jsonl')
        by_id={n['id']:n for n in nodes}
        require(len(nodes)==len(by_id), 'duplicate baseline KG nodes')
        require(all(by_id['memory:'+r['id']]['record']==r for r in store.memories), 'baseline graph does not match memories')
        db_nodes={i:decode_json(payload.encode()) for i,payload in kg.db.execute('SELECT id,payload FROM nodes')}
        require(db_nodes==by_id, 'baseline KG SQLite nodes differ')
    finally:kg.close()
    pins={str(base/name):pin for name,pin in inputs['pins'].items()}
    for name,pin in kg.manifest['outputs'].items():pins[str(graph/name)]=pin
    pins[str(graph/'manifest.json')]=H((graph/'manifest.json').read_bytes())
    pins[str(base/'corpus-v3/manifest.json')]=H((base/'corpus-v3/manifest.json').read_bytes())
    for name,pin in corpus.manifest['outputs'].items():pins[str(base/'corpus-v3'/name)]=pin
    runtime_manifest=decode_json((base/'memory-graph-v1/manifest.json').read_bytes())
    for name,pin in runtime_manifest['outputs'].items():pins[str(base/'memory-graph-v1'/name)]=pin
    for pin,batch in store._web_bundles.items():
        for name,raw in batch.files.items():pins[str(base/'corpus-v3/web-batches'/pin/name)]=H(raw)
    if (base/'integration-manifest.json').is_file():
        raw_manifest=read_regular(base,'integration-manifest.json');integration=decode_json(raw_manifest)
        if integration.get('method')=='web-adapter-literal-v1':
            for name,pin in integration['outputs'].items():
                require(H(read_regular(base,name))==pin, 'baseline integration pin mismatch: '+name)
                pins[str(base/name)]=pin
            pins[str(base/'integration-manifest.json')]=H(raw_manifest)
    return corpus,store,data,nodes,edges,pins


def _build_typed(work,base_nodes,base_edges,bundle,packets,decisions,store):
    from tools.knowledge_graph.build import compile_graph
    accepted={r['id']:r for r in store.memories};records={};ex=[];reviews=[]
    eligible_ids={e['evidence_id'] for p in packets if p['candidate']['id'] in accepted for e in p['evidence']}
    evs={e['evidence_id']:canonical_citation(bundle,e,eligible=e['evidence_id'] in eligible_ids) for e in bundle.evidence}
    for p in packets:
        c=p['candidate'];ident=c['id'];r=accepted.get(ident)
        if r is None:
            r={k:copy.deepcopy(c[k]) for k in ('id','title','reported_summary','topics','narrator_id','source_kind','source_revision_id','uncertainty','story_scope')}
            r.update(evidence=[{**copy.deepcopy(evs[e['evidence_id']]),'quote':e['quote']} for e in p['evidence']],figure_refs=[],ai_reviewed=False,**FLAGS)
        records[ident]=r;claim=p['claim']
        ex.append({'memory_id':ident,'assertions':[claim['assertion']] if claim else [],'unresolved':[]})
        approved=ident in accepted
        reviews.append({'memory_id':ident,'decisions':[{'index':0,'verdict':'supported' if approved else 'uncertain','reason':decisions[ident]['reason']}] if claim else []})
    partial=work/'web-graph'
    compile_graph({'pins':{},'memories':records,'evidence':evs,'classifications':{},'atomic_ids':list(records),'topic_ids':[]},ex,reviews,partial)
    new_nodes=read_lines(partial/'nodes.jsonl');new_edges=read_lines(partial/'edges.jsonl')
    collection='collection:web:'+bundle.manifest_sha256
    for n in new_nodes:
        if n['id']=='collection:s054':n.update(id=collection,label='Web staging batch '+bundle.manifest_sha256)
    for e in new_edges:
        if e['from']=='collection:s054':e['from']=collection
    ids={n['id'] for n in new_nodes}
    for source in bundle.sources:
        sid='source:'+source['source_revision_id']
        if sid not in ids:
            new_nodes.append({'id':sid,'type':'Source','source_id':source['source_revision_id'],**FLAGS});ids.add(sid)
            new_edges.append({'from':collection,'to':sid,'relation':'containsSource','nature':'literal'})
        next(n for n in new_nodes if n['id']==sid)['web_source']=copy.deepcopy(source)
    combined={n['id']:n for n in base_nodes}
    for n in new_nodes:
        require(n['id'] not in combined or combined[n['id']]==n, 'typed node ID collision: '+n['id'])
        combined[n['id']]=n
    nodes=list(combined.values());edges=base_edges+new_edges
    require(all(e['from'] in combined and e['to'] in combined for e in edges), 'dangling typed edge')
    dest=work/'knowledge-graph';dest.mkdir()
    write_lines(dest/'nodes.jsonl',nodes);write_lines(dest/'edges.jsonl',edges)
    _typed_db(dest/'graph.sqlite3',nodes,edges)
    statements=[n for n in nodes if n['type']=='Statement']
    counts={'memories':sum(n['type']=='Memory' for n in nodes),'node_count':len(nodes),'edge_count':len(edges),'statements':len(statements),'supported':sum(s['status']=='supported' for s in statements),'held_statements':sum(s['status']=='held' for s in statements),'node_type_counts':dict(Counter(n['type'] for n in nodes))}
    write_json(dest/'coverage.json',counts)
    write_lines(dest/'held.jsonl',[n for n in statements if n['status']=='held'])
    write_lines(dest/'web-decisions.jsonl',list(decisions.values()))
    write_json(dest/'manifest.json',{'schema_version':1,'outputs':{p.name:H(p.read_bytes()) for p in dest.iterdir()},'coverage':counts,'lineage':{'method':'preserve baseline graph and append reviewed web batch','batch_manifest_sha256':bundle.manifest_sha256},**FLAGS})
    shutil.rmtree(partial)
    require(all(combined[n['id']]==n for n in base_nodes), 'baseline node preservation failed')
    require(edges[:len(base_edges)]==base_edges, 'baseline edge preservation failed')
    return counts


def import_bundle(bundle_path,base_release,base_graph,reviews_path,output):
    paths=[Path(p).resolve() for p in (bundle_path,base_release,base_graph,reviews_path)]
    out=Path(output).absolute()
    require(not out.is_symlink() and not out.exists(), 'output already exists')
    out=out.resolve()
    require(not any(out==p or out.is_relative_to(p) or p.is_relative_to(out) for p in paths), 'output overlaps an input')
    batch,base,graph,review_path=paths
    b=validate_bundle(batch);packets=prepare_bundle(b)
    review_raw=read_regular(review_path.parent,review_path.name);reviews=validate_reviews(packets,jsonl(review_raw))
    corpus,old_store,data,base_nodes,base_edges,pins=_load_base(base,graph)
    require(b.manifest_sha256 not in old_store._web_bundles, 'batch already imported')
    old_revisions={c['source_id'] for c in corpus.citations if c.get('kind')=='web'}
    require(not old_revisions & {s['source_revision_id'] for s in b.sources}, 'duplicate source revision already imported')
    require(not set(corpus.nodes) & {e['evidence_id'] for e in b.evidence}, 'evidence ID collision')
    decisions={};accepted=[];held=[]
    for p in packets:
        ident=p['candidate']['id'];r=reviews.get(ident);reasons=admission_reasons(p)
        if r is None:reasons.append('review_missing')
        elif r['verdict']!='supported':reasons.append('review_'+r['verdict'])
        decision={'memory_id':ident,'status':'held' if reasons else 'supported','reasons':reasons,'reason':'; '.join(reasons) if reasons else r['reason'],'packet_sha256':p['packet_sha256'],'review':r,**FLAGS}
        decisions[ident]=decision
        if reasons:held.append({'packet':p,'decision':decision})
        else:accepted.append(memory_row(p,r))
    out.parent.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='.'+out.name+'-building-',dir=out.parent));reserved=False
    try:
        croot=work/'corpus-v3';croot.mkdir();batches={**old_store._web_bundles,b.manifest_sha256:b}
        for pin,batch_snapshot in batches.items():
            for name,raw in batch_snapshot.files.items():
                target=croot/'web-batches'/pin/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        eligible_ids={e['id'] for row in accepted for e in row['candidate']['evidence']}
        citations=[canonical_citation(b,e,eligible=e['evidence_id'] in eligible_ids) for e in b.evidence]
        new_citations=corpus.citations+citations
        new_nodes=list(corpus.nodes.values())+[{**c,'node_type':'evidence'} for c in citations]
        for source in b.sources:
            ident='web-source:'+source['source_revision_id'];require(ident not in corpus.nodes, 'source node ID collision')
            new_nodes.append({'id':ident,'node_type':'source','kind':'web','source_id':source['source_revision_id'],'web_source':source,**FLAGS})
        new_edges=corpus.edges+[{'from':'web-source:'+c['source_id'],'to':c['id'],'relation':'contains'} for c in citations]
        for name,rows in (('nodes.jsonl',new_nodes),('edges.jsonl',new_edges),('citations.jsonl',new_citations)):write_lines(croot/name,rows)
        _corpus_db(croot/'corpus.sqlite3',new_nodes,new_edges,new_citations)
        cm=copy.deepcopy(corpus.manifest)
        cm.update(web_batches={pin:'web-batches/'+pin for pin in batches},outputs={name:H((croot/name).read_bytes()) for name in ('nodes.jsonl','edges.jsonl','citations.jsonl','corpus.sqlite3')})
        cm['counts']={**cm.get('counts',{}),'nodes':len(new_nodes),'edges':len(new_edges),'citations':len(new_citations),'web_sources':sum(len(x.sources) for x in batches.values()),'web_evidence':sum(c.get('kind')=='web' for c in new_citations)}
        write_json(croot/'manifest.json',cm)
        require({n['id']:n for n in new_nodes if n['id'] in corpus.nodes}==corpus.nodes and new_citations[:len(corpus.citations)]==corpus.citations, 'corpus preservation failed')
        new_data=copy.deepcopy(data);new_data.update(schema_version=3,dataset_id=data['dataset_id']+'+web-'+b.manifest_sha256[:12],source_corpus_manifest_sha256=H((croot/'manifest.json').read_bytes()),records=data['records']+accepted)
        new_data['review_meaning']='Original audio/book review provenance is preserved. Web summaries are deterministic copies with independent source review; web character voices are not included. No human, resident, public, or chatbot approval is granted.'
        write_json(work/'memory-data-v1.json',new_data)
        from tools.persona_chat.corpus import Corpus
        from tools.persona_chat.memory_store import MemoryStore
        from tools.persona_chat.graphrag import GraphRAGRetriever
        from tools.knowledge_graph import load_inputs
        store=MemoryStore(Corpus(croot),work/'memory-data-v1.json',H((work/'memory-data-v1.json').read_bytes()))
        require(all(store.get(r['id'])==r for r in old_store.memories), 'existing memory changed')
        store.export_graph(work/'memory-graph-v1')
        GraphRAGRetriever(store,None,work/'memory-graph-v1',H((work/'memory-graph-v1/manifest.json').read_bytes()))
        classes=decode_json((base/'source-classifications.json').read_bytes())
        classes['source_corpus_manifest_sha256']=new_data['source_corpus_manifest_sha256']
        classes['records'] += [{'id':c['id'],'status':'factual' if c['id'] in eligible_ids else 'unresolved','method':'web-independent-review'} for c in citations]
        write_json(work/'source-classifications.json',classes)
        sm=decode_json((base/'source-manifest.json').read_bytes())
        sm.update(canonical_manifest_sha256=new_data['source_corpus_manifest_sha256'],memory_data_sha256=H((work/'memory-data-v1.json').read_bytes()),memory_graph_manifest_sha256=H((work/'memory-graph-v1/manifest.json').read_bytes()),source_classifications_sha256=H((work/'source-classifications.json').read_bytes()))
        write_json(work/'source-manifest.json',sm)
        load_inputs(work)
        kg_counts=_build_typed(work,base_nodes,base_edges,b,packets,decisions,store)
        write_lines(work/'web-packets.jsonl',packets);write_lines(work/'web-reviews.jsonl',list(reviews.values()));write_lines(work/'web-held.jsonl',held)
        # Preserve non-Statement hold/error lineage from the previous typed graph too.
        audit=work/'baseline-kg-audit';audit.mkdir()
        gm=decode_json((graph/'manifest.json').read_bytes())
        for name in gm['outputs']:
            if name not in {'nodes.jsonl','edges.jsonl','graph.sqlite3'}:(audit/name).write_bytes((graph/name).read_bytes())
        for name in ('web-packets.jsonl','web-reviews.jsonl','web-held.jsonl','web-import-report.json'):
            if (base/name).is_file():(audit/('baseline-'+name)).write_bytes((base/name).read_bytes())
        previous=base/'baseline-kg-audit'
        if previous.exists():
            require(not previous.is_symlink(), 'baseline audit is symlink')
            for path in sorted(previous.rglob('*')):
                require(not path.is_symlink(), 'baseline audit contains symlink')
                if path.is_dir():continue
                name=path.relative_to(base).as_posix()
                raw_audit=read_regular(base,name)
                target=audit/'previous'/path.relative_to(previous)
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw_audit)
                pins[str(path)]=H(raw_audit)
        report={'schema_version':1,'batch_manifest_sha256':b.manifest_sha256,'requested_memories':len(packets),'reviewed_memories':len(reviews),'accepted_memories':len(accepted),'held_memories':len(held),'missing_reviews':sum(p['candidate']['id'] not in reviews for p in packets),'review_verdicts':dict(Counter(r['verdict'] for r in reviews.values())),'memory_count':len(store.memories),'knowledge_graph':kg_counts,'baseline_nodes_preserved':len(base_nodes),'baseline_edges_preserved':len(base_edges),'baseline_memories_preserved':len(old_store.memories),'embedding_index_rebuild_required':True,'reviewed_character_voices_rebuild_required':True,'deployed':False,'input_pins':pins,'reviews_sha256':H(review_raw),**FLAGS}
        write_json(work/'web-import-report.json',report)
        require(validate_bundle(batch).manifest_sha256==b.manifest_sha256 and read_regular(review_path.parent,review_path.name)==review_raw, 'web inputs changed during build')
        for name,pin in pins.items():require(H(Path(name).read_bytes())==pin, 'baseline changed during build')
        write_json(work/'integration-manifest.json',{'schema_version':1,'method':'web-adapter-literal-v1','inputs':pins,'web_batch_manifest_sha256':b.manifest_sha256,'reviews_sha256':H(review_raw),'outputs':{p.relative_to(work).as_posix():H(p.read_bytes()) for p in sorted(work.rglob('*')) if p.is_file()},**FLAGS})
        for p in work.rglob('*'):p.chmod(0o700 if p.is_dir() else 0o600)
        out.mkdir(mode=0o700);reserved=True
        os.replace(work,out)
        return report
    finally:
        if work.exists():shutil.rmtree(work)
        if reserved and out.is_dir() and not any(out.iterdir()):out.rmdir()
