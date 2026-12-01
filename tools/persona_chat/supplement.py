"""Extend a pinned research corpus with independently reviewed source material."""
import copy
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from .build import sha
from .corpus import Corpus
from .memory_store import MemoryStore
from .reviewed_story_store import ReviewedStoryStore, digest

_FLAGS = {'human_validated', 'resident_confirmed', 'public_allowed', 'chatbot_eligible'}
_OUTPUTS = ('nodes.jsonl', 'edges.jsonl', 'citations.jsonl', 'corpus.sqlite3')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def _check_flags(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _FLAGS and item is not False:
                raise ValueError('approval flag must be false: ' + key)
            _check_flags(item)
    elif isinstance(value, list):
        for item in value:
            _check_flags(item)


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def build_supplement(base_release: Path, supplement: Path, destination: Path) -> dict:
    base, source, destination = map(Path, (base_release, supplement, destination))
    base, source, destination = base.resolve(), source.resolve(), destination.resolve()
    if destination.exists() or destination == base or base in destination.parents or destination in base.parents or destination == source or destination in source.parents:
        raise ValueError('destination must be a new independent directory')
    incoming = _read(source)
    if type(incoming.get('schema_version')) is not int or incoming['schema_version'] != 1:
        raise ValueError('invalid supplement schema')
    _check_flags(incoming)
    for key in ('pages', 'figures', 'records', 'classifications'):
        if not isinstance(incoming.get(key), list): raise ValueError('invalid ' + key)
    document = incoming['document']
    if any(not isinstance(document.get(k), str) or not document[k].strip() for k in ('id','title','author','input_root')):
        raise ValueError('invalid document')
    corpus = Corpus(base/'corpus-v3')
    memory_path = base/'memory-data-v1.json'; voices_path = base/'reviewed-stories.json'
    old_store = MemoryStore(corpus, memory_path, sha(memory_path))
    ReviewedStoryStore(old_store, voices_path, sha(voices_path))
    data = _read(memory_path); voices = _read(voices_path); classifications = _read(base/'source-classifications.json')
    old_pin = sha(base/'corpus-v3/manifest.json')
    if classifications.get('source_corpus_manifest_sha256') != old_pin or not isinstance(classifications.get('records'), list):
        raise ValueError('invalid classifications pin')
    nodes = _lines(base/'corpus-v3/nodes.jsonl'); edges = _lines(base/'corpus-v3/edges.jsonl'); citations = _lines(base/'corpus-v3/citations.jsonl')
    node_ids = {n['id'] for n in nodes}; citation_ids = {c['id'] for c in citations}
    if len(node_ids) != len(nodes) or len(citation_ids) != len(citations): raise ValueError('duplicate base id')
    media = copy.deepcopy(corpus.manifest.get('media', {}))
    original_ids = set(node_ids); new_sources = set()
    # Original page bytes, not figure crops or page renderings, define duplication.
    original_page_hashes = set()
    for node in nodes:
        if node.get('node_type') != 'evidence' or node.get('kind') != 'book': continue
        original = node.get('media', {}).get('original')
        if original is not None:
            if original not in media or not isinstance(media[original].get('sha256'), str):
                raise ValueError('invalid base original media')
            original_page_hashes.add(media[original]['sha256'])
    def add_node(node):
        ident = node['id']
        if not isinstance(ident, str) or not ident or ident in node_ids: raise ValueError('duplicate node id')
        nodes.append(node); node_ids.add(ident)
    def add_source(ident):
        if not isinstance(ident, str) or not ident: raise ValueError('invalid source id')
        if ident in original_ids: raise ValueError('source id collision')
        if ident not in new_sources:
            add_node({'id':ident, 'node_type':'source', 'kind':'book_page'}); new_sources.add(ident)
    def media_refs(mapping):
        if not isinstance(mapping, dict): raise ValueError('invalid media')
        result = {}
        for kind, meta in mapping.items():
            path = Path(meta['path'])
            if not path.is_absolute() or not path.is_file() or sha(path) != meta['sha256'] or not isinstance(meta['mime'], str) or not meta['mime']:
                raise ValueError('media mismatch')
            ident = 'media-' + meta['sha256']; normalized = {'path':str(path.resolve()), 'sha256':meta['sha256'], 'mime':meta['mime']}
            if ident in media and media[ident] != normalized: raise ValueError('media id collision')
            media[ident] = normalized; result[kind] = ident
        return result
    for page in incoming['pages']:
        ident, sid = page['id'], page['source_id']; add_source(sid)
        validation = copy.deepcopy(page['validation']); refs = media_refs(page['media'])
        if not isinstance(validation, dict) or type(validation.get('quote_eligible')) is not bool or any(validation.get(k) is not False for k in _FLAGS) or not isinstance(page['text'], str) or not isinstance(page['locator'], dict): raise ValueError('invalid page')
        if 'original' not in refs: raise ValueError('page original media required')
        original_hash = media[refs['original']]['sha256']
        if original_hash in original_page_hashes: raise ValueError('duplicate original page media')
        original_page_hashes.add(original_hash)
        add_node({'id':ident,'node_type':'evidence','kind':'book','source_id':sid,'locator':copy.deepcopy(page['locator']),'media':refs,'validation':validation,'raw':copy.deepcopy(page['raw'])})
        edges.append({'from':sid,'to':ident,'relation':'contains'})
        if ident in citation_ids: raise ValueError('duplicate citation')
        citations.append({'id':ident,'kind':'book','source_id':sid,'title':page['title'],'text':page['text'],'locator':copy.deepcopy(page['locator']),'media':refs,'validation':validation,'topics':[]}); citation_ids.add(ident)
    for fig in incoming['figures']:
        ident, sid = fig['id'], fig['source_id']; add_source(sid)
        if fig.get('kind') != 'figure' or not isinstance(fig.get('validation'),dict) or any(fig['validation'].get(k) is not False for k in _FLAGS) or fig['validation'].get('quote_eligible') is not False: raise ValueError('invalid figure')
        refs = media_refs(fig['media']); loc = copy.deepcopy(fig['locator']); validation = copy.deepcopy(fig['validation'])
        add_node({'id':ident,'node_type':'evidence','kind':'figure','source_id':sid,'locator':loc,'media':refs,'validation':validation,'raw':copy.deepcopy(fig.get('raw',{}))})
        edges.append({'from':sid,'to':ident,'relation':'contains'})
        if ident in citation_ids: raise ValueError('duplicate citation')
        citations.append({'id':ident,'kind':'figure','source_id':sid,'title':fig['title'],'text':fig['text'],'locator':loc,'media':refs,'validation':validation,'topics':copy.deepcopy(fig.get('topics',[]))}); citation_ids.add(ident)
    if any(e['from'] not in node_ids or e['to'] not in node_ids for e in edges): raise ValueError('dangling edge')
    citation_by_id = {c['id']:c for c in citations}
    for row in incoming['records']:
        for ref in row['candidate']['evidence']:
            if 'start' in ref or 'end' in ref:
                start, end = ref.get('start'), ref.get('end')
                text = citation_by_id[ref['id']]['text']
                if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text) or text[start:end] != ref['quote']:
                    raise ValueError('invalid quote span')
    class_ids = [r['id'] for r in classifications['records'] + incoming['classifications']]
    if len(class_ids) != len(set(class_ids)) or any(r['id'] not in citation_ids for r in incoming['classifications']): raise ValueError('invalid classification ids')
    incoming_cards = {r['candidate']['id']:r['candidate'] for r in incoming['records']}
    new_page_ids = {p['id'] for p in incoming['pages']}
    for row in incoming['classifications']:
        refs=row.get('card_ids')
        if (row['id'] not in new_page_ids or row.get('kind') != 'book' or row.get('status') not in ('factual','paratext','uncertain') or not isinstance(row.get('reason'),str) or (row['status'] != 'factual' and not row['reason'].strip()) or not isinstance(row.get('packet'),str) or not row['packet'].strip() or not isinstance(refs,list) or len(refs) != len(set(refs)) or any(ref not in incoming_cards or row['id'] not in {e['id'] for e in incoming_cards[ref]['evidence']} for ref in refs)):
            raise ValueError('invalid classification')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.supplement-', dir=destination.parent) as temp:
        out=Path(temp)/'release'; out.mkdir(mode=0o700); target=out/'corpus-v3'; target.mkdir()
        for name, rows in (('nodes.jsonl',nodes), ('edges.jsonl',edges), ('citations.jsonl',citations)):
            with (target/name).open('w', encoding='utf-8') as f:
                for row in rows: f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
        with sqlite3.connect(target/'corpus.sqlite3') as db:
            db.executescript('CREATE TABLE nodes (id TEXT PRIMARY KEY, json TEXT NOT NULL); CREATE TABLE edges (source TEXT, target TEXT, relation TEXT); CREATE TABLE citations (id TEXT PRIMARY KEY, json TEXT NOT NULL);')
            db.executemany('INSERT INTO nodes VALUES (?,?)',[(r['id'],json.dumps(r,ensure_ascii=False)) for r in nodes])
            db.executemany('INSERT INTO edges VALUES (?,?,?)',[(r['from'],r['to'],r['relation']) for r in edges])
            db.executemany('INSERT INTO citations VALUES (?,?)',[(r['id'],json.dumps(r,ensure_ascii=False)) for r in citations])
        manifest=copy.deepcopy(corpus.manifest); manifest['media']=media; manifest['outputs']={n:sha(target/n) for n in _OUTPUTS}
        manifest['counts'].update(nodes=len(nodes),edges=len(edges),citations=len(citations)) if 'counts' in manifest else manifest.update(counts={'nodes':len(nodes),'edges':len(edges),'citations':len(citations)})
        if 'pages' in manifest['counts']: manifest['counts']['pages'] += len(incoming['pages'])
        if 'figures' in manifest['counts']: manifest['counts']['figures'] += len(incoming['figures'])
        _write(target/'manifest.json',manifest); pin=sha(target/'manifest.json'); combined=Corpus(target)
        data['source_corpus_manifest_sha256']=pin; data['records'].extend(copy.deepcopy(incoming['records']))
        _write(out/'memory-data-v1.json',data); dataset_pin=sha(out/'memory-data-v1.json')
        store=MemoryStore(combined,out/'memory-data-v1.json',dataset_pin)
        voices['memory_dataset_sha256']=dataset_pin; voices['source_corpus_manifest_sha256']=pin
        for row in incoming['records']:
            ident=row['candidate']['id']; proof=store.reviewed_story(ident); card=proof['card']; v=copy.deepcopy(card['voices'])
            voices['records'].append({'id':ident,'canonical_memory_sha256':digest(store.get(ident)), 'voices':v,'voices_sha256':digest(v), 'author_context':proof['builder_context'],'reviewer_context':proof['reviewer_context'], 'review':{'verdict':proof['review']['verdict'],'card_sha256':proof['review']['reviewed_card_sha256'],'voices_sha256':digest(v),'ai_reviewer_model':proof['review']['ai_reviewer_model']}, **{k:False for k in _FLAGS}})
        _write(out/'reviewed-stories.json',voices); ReviewedStoryStore(store,out/'reviewed-stories.json',sha(out/'reviewed-stories.json'))
        classifications['source_corpus_manifest_sha256']=pin; classifications['records'].extend(copy.deepcopy(incoming['classifications']))
        _write(out/'source-classifications.json',classifications); store.export_graph(out/'memory-graph-v1')
        _write(out/'source-manifest.json', {'canonical_manifest_sha256':pin, 'memory_data_sha256':dataset_pin, 'memory_graph_manifest_sha256':sha(out/'memory-graph-v1/manifest.json'), 'source_classifications_sha256':sha(out/'source-classifications.json')})
        from tools.knowledge_graph.build import load_inputs
        load_inputs(out)
        receipt={'schema_version':1,'base_corpus_manifest_sha256':old_pin,'supplement_sha256':sha(source),'source_corpus_manifest_sha256':pin,'base_files_sha256':{name:sha(base/name) for name in ('memory-data-v1.json','reviewed-stories.json','source-classifications.json')},'old_counts':{'nodes':len(original_ids),'citations':len(corpus.citations),'records':len(old_store.memories)},'outputs':{name:sha(out/name) for name in ('memory-data-v1.json','reviewed-stories.json','source-classifications.json','memory-graph-v1/manifest.json')},'document':copy.deepcopy(document),'provenance':copy.deepcopy(incoming['provenance'])}
        _write(out/'integration-manifest.json',receipt)
        os.rename(out,destination)
    return receipt
