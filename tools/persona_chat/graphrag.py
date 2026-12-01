"""Bounded traversal over a pin-verified, source-backed memory graph."""
import copy
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from .memory_store import _topic_id


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class GraphRAGRetriever:
    def __init__(self, store, search, graph_path, expected_manifest_sha256):
        self.store, self.search = store, search
        path = Path(graph_path)
        try:
            raw = (path / 'manifest.json').read_bytes()
            self.graph_manifest_sha256 = _sha(raw)
            if self.graph_manifest_sha256 != expected_manifest_sha256:
                raise ValueError('manifest pin')
            manifest = json.loads(raw)
            if (manifest['schema_version'] != 1 or manifest['dataset_id'] != store._dataset_id or manifest['dataset_sha256'] != store.dataset_sha256 or
                manifest['source_corpus_manifest_sha256'] != store.source_corpus_manifest_sha256 or
                manifest['research_private'] is not True or manifest['human_validated'] is not False or
                manifest['same_event_or_identity_inferred'] is not False or
                set(manifest['outputs']) != {'nodes.jsonl', 'edges.jsonl', 'graph.sqlite3'}):
                raise ValueError('graph binding')
            blobs = {name: (path/name).read_bytes() for name in manifest['outputs']}
            if any(_sha(blob) != manifest['outputs'][name] for name,blob in blobs.items()):
                raise ValueError('graph output pin')
            nodes = [json.loads(line) for line in blobs['nodes.jsonl'].splitlines() if line.strip()]
            edges = [json.loads(line) for line in blobs['edges.jsonl'].splitlines() if line.strip()]
            with sqlite3.connect(':memory:') as db:
                db.deserialize(blobs['graph.sqlite3'])
                db_nodes = {ident: json.loads(value) for ident,value in db.execute('SELECT id, json FROM nodes')}
                db_edges = list(db.execute('SELECT source, target, relation FROM edges'))
            if db_nodes != {n['id']: n for n in nodes} or sorted(db_edges) != sorted((e['from'],e['to'],e['relation']) for e in edges): raise ValueError('sqlite graph mismatch')
            self.nodes = {n['id']: n for n in nodes}
            self.records = {r['id']: r for r in store.memories}
            if len(self.nodes) != len(nodes) or len(self.records) != len(store.memories): raise ValueError('duplicate node')
            memory_nodes = {n['id'][7:]: n for n in nodes if n['node_type'] == 'semanticMemoryCandidate' and n['id'].startswith('memory:')}
            if set(memory_nodes) != set(self.records) or any(n['record'] != self.records[i] for i,n in memory_nodes.items()): raise ValueError('canonical memory')
            counts=manifest['counts']
            if (counts['nodes'] != len(nodes) or counts['edges'] != len(edges) or counts['memories'] != len(self.records) or counts['source_evidence'] != sum(n['node_type']=='sourceEvidence' for n in nodes)):
                raise ValueError('counts')
            self.adj = defaultdict(list)
            seen=set()
            for edge in edges:
                if set(edge) != {'from','to','relation'}: raise ValueError('edge shape')
                a,b,rel=edge['from'],edge['to'],edge['relation']
                key=(a,b,rel)
                if key in seen or a not in self.nodes or b not in self.nodes: raise ValueError('edge reference')
                seen.add(key)
                na,nb=self.nodes[a],self.nodes[b]
                if not self._valid_edge(na,nb,rel): raise ValueError('unsupported edge')
                if rel in ('topicIncludesMemory','supportEvidence','aboutTopic'):
                    self.adj[a].append((b,edge)); self.adj[b].append((a,edge))
            self.degree={k:len(v) for k,v in self.adj.items()}
            self.edges=seen
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, UnicodeError, sqlite3.Error):
            raise ValueError('invalid pinned memory graph') from None

    def _valid_edge(self, a, b, rel):
        at,bt=a['node_type'],b['node_type']
        if rel == 'fromOriginalSource': return at=='sourceEvidence' and bt=='originalSource' and a.get('source_id')==b.get('source_id') and b['id']=='source:'+a.get('source_id','')
        if at != 'semanticMemoryCandidate': return False
        record=self.records.get(a['id'][7:]) if a['id'].startswith('memory:') else None
        if record is None: return False
        if rel=='topicIncludesMemory': return bt=='semanticMemoryCandidate' and b['id'].startswith('memory:') and b['id'][7:] in record.get('member_card_ids',[])
        if rel=='supportEvidence':
            return (bt=='sourceEvidence' and b['id']=='evidence:'+b.get('evidence_id','') and b.get('searchable') is True and any(e['id']==b.get('evidence_id') and all(b.get(k)==e[k] for k in ('kind','source_id','narrator_id','locator','media') if k in e) for e in record['evidence']))
        if rel=='samePageFigure': return bt=='sourceEvidence' and b['id']=='evidence:'+b.get('evidence_id','') and any(e['id']==b.get('evidence_id') for e in record['figure_refs'])
        if rel=='aboutTopic': return bt=='topic' and b.get('label') in record['topics'] and b['id']==_topic_id(b['label'])
        if rel=='reportedByNarrator': return bt=='sourceNarrator' and record.get('narrator_id') is not None and b['id']=='narrator:'+record['narrator_id']
        if rel=='contextContainsNarrator': return bt=='sourceNarrator' and b['id'] in {'narrator:'+n for n in record.get('narrator_ids',[])}
        if rel=='introducedBy': return bt=='fictionalPersona' and b['id'] in ('persona:doyun','persona:seoyeon') and b.get('fictional') is True
        return False

    def retrieve(self, current, history, prior_memory_ids=None, limit=6):
        from .rag_trace import emit, observe_retrieval
        emit('searching')
        if not isinstance(current,str) or not current.strip() or not isinstance(history,list) or any(not isinstance(h,str) for h in history) or type(limit) is not int or not 0<=limit<=6: raise ValueError('invalid retrieval arguments')
        if prior_memory_ids is not None:
            self._validate_prior(prior_memory_ids)
            if len(prior_memory_ids)>limit: raise ValueError('limit smaller than prior memories')
        result={'records':[],'seed_ids':[],'paths':[],'graph_manifest_sha256':self.graph_manifest_sha256}
        if not limit: return result
        rows=([self.store.get(i) for i in prior_memory_ids] if prior_memory_ids is not None else
              self.search.search(current,history,limit=min(limit,3),prior_memory_ids=None))
        seeds=[]
        for row in rows:
            row=copy.deepcopy(row); row.pop('heuristic_retrieval_score',None)
            ident=row.get('id')
            if ident not in self.records or row!=self.records[ident] or ident in seeds: raise ValueError('noncanonical search result')
            if prior_memory_ids is not None and ident not in prior_memory_ids: raise ValueError('search outside prior scope')
            if self._eligible(ident): seeds.append(ident)
        author_scope=(self.search.book_author_scope(current) if prior_memory_ids is None and hasattr(self.search,'book_author_scope') else None)
        if author_scope is not None: seeds=[i for i in seeds if i in author_scope]
        all_seeds=seeds[:]
        result['seed_ids']=seeds
        candidates={}
        def neighbors(seed):
            start='memory:'+seed
            frontier=[(start,[start],[])]
            for depth in range(2):
                next_frontier=[]
                for node,nodes,edges in frontier:
                    if self.nodes[node]['node_type'] in ('topic','sourceEvidence') and self.degree.get(node,0)>64: continue
                    for neighbor,edge in self.adj.get(node,[]):
                        if neighbor in nodes: continue
                        newnodes=nodes+[neighbor]; newedges=edges+[edge]
                        if self.nodes[neighbor]['node_type']=='semanticMemoryCandidate':
                            target=neighbor[7:]
                            concrete=any(e['relation'] in ('topicIncludesMemory','supportEvidence') for e in newedges)
                            if (target not in seeds and (author_scope is None or (target in author_scope and concrete)) and
                                self._eligible(target) and self._within_scope(seed,target,prior_memory_ids,newedges)):
                                yield target,{'seed_id':seed,'target_id':target,'nodes':newnodes,'edges':copy.deepcopy(newedges)}
                        elif depth==0 and self.nodes[neighbor]['node_type'] in ('topic','sourceEvidence'):
                            next_frontier.append((neighbor,newnodes,newedges))
                frontier=next_frontier
        # Share the bounded candidate pool across seeds, skipping duplicate paths.
        active=[iter(neighbors(seed)) for seed in seeds]
        while active and len(candidates)<32:
            remaining=[]
            for iterator in active:
                for target,path in iterator:
                    if target not in candidates:
                        candidates[target]=path
                        remaining.append(iterator)
                        break
                if len(candidates)>=32: break
            active=remaining
        words=set(re.findall(r'[\w가-힣]+',current.lower()))
        def bigrams(text):
            return {text[i:i+2] for i in range(len(text)-1) if text[i].isalnum() and text[i+1].isalnum()}
        query_grams=bigrams(current.lower())
        def score(ident):
            rec=self.records[ident]; text=' '.join([rec['title'],rec['reported_summary'],*rec['topics']]).lower()
            return (-len(query_grams & bigrams(text)),-sum(w in text for w in words),ident)
        def path_priority(ident):
            relations={e['relation'] for e in candidates[ident]['edges']}
            return 0 if 'topicIncludesMemory' in relations else 1 if 'supportEvidence' in relations else 2
        def source_distance(ident):
            distances=[]
            for target_e in self.records[ident]['evidence']:
                target_spans=target_e.get('quote_spans',[])
                if len(target_spans)!=1: continue
                for seed_index,seed in enumerate(seeds):
                    for seed_e in self.records[seed]['evidence']:
                        seed_spans=seed_e.get('quote_spans',[])
                        if target_e['id']!=seed_e['id'] or len(seed_spans)!=1: continue
                        a,b=target_spans[0],seed_spans[0]
                        distances.append((max(0,a['start']-b['end'],b['start']-a['end']),seed_index))
            return min(distances,default=(float('inf'),float('inf')))
        chosen=sorted(candidates,key=lambda i:((source_distance(i) if author_scope is not None else (0,0)),*score(i)[:2],path_priority(i),i))
        selected=seeds[:]
        selected += chosen[:max(0,limit-len(selected))]
        selected += [i for i in all_seeds if i not in selected][:max(0,limit-len(selected))]
        result['records']=[copy.deepcopy(self.records[i]) for i in selected]
        result['seed_ids']=[i for i in selected if i in seeds or i not in candidates]
        result['paths']=[candidates[i] for i in selected if i in candidates]
        self.validate_context(result, prior_memory_ids)
        observe_retrieval(self, result, candidates)
        return result

    def empty_context(self):
        context={'records':[],'seed_ids':[],'paths':[],
                 'graph_manifest_sha256':self.graph_manifest_sha256}
        self.validate_context(context)
        return context

    def _eligible(self, ident):
        try:
            for evidence in self.records[ident]['evidence']:
                self.store.source_evidence(evidence['id'])
            return True
        except (KeyError, ValueError):
            return False

    def _validate_prior(self, prior):
        if (not isinstance(prior,list) or not 1<=len(prior)<=4 or
            any(not isinstance(i,str) or i not in self.records for i in prior) or
            len(set(prior))!=len(prior) or any(not self._eligible(i) for i in prior)):
            raise ValueError('invalid prior memories')

    def validate_context(self, context, prior_memory_ids=None):
        try:
            if set(context) != {'records','seed_ids','paths','graph_manifest_sha256'} or context['graph_manifest_sha256'] != self.graph_manifest_sha256: raise ValueError()
            records=context['records']; seeds=context['seed_ids']; paths=context['paths']
            if not isinstance(records,list) or len(records)>6 or not isinstance(seeds,list) or not isinstance(paths,list): raise ValueError()
            ids=[r['id'] for r in records]
            if len(ids)!=len(set(ids)) or len(seeds)!=len(set(seeds)) or any(i not in self.records or not self._eligible(i) for i in seeds): raise ValueError()
            if prior_memory_ids is not None:
                self._validate_prior(prior_memory_ids)
                if seeds != prior_memory_ids: raise ValueError()
            for r in records:
                if r != self.records[r['id']] or not self._eligible(r['id']): raise ValueError()
            targets=[]
            for path in paths:
                if set(path)!={'seed_id','target_id','nodes','edges'}: raise ValueError()
                seed,target=path['seed_id'],path['target_id']; nodes=path['nodes']; edges=path['edges']
                if seed not in seeds or target not in ids or target in seeds or not 1<=len(edges)<=2 or len(nodes)!=len(edges)+1 or nodes[0]!='memory:'+seed or nodes[-1]!='memory:'+target or len(nodes)!=len(set(nodes)): raise ValueError()
                for index,e in enumerate(edges):
                    if set(e)!={'from','to','relation'} or (e['from'],e['to'],e['relation']) not in self.edges or e['relation'] not in ('topicIncludesMemory','supportEvidence','aboutTopic') or {e['from'],e['to']} != {nodes[index],nodes[index+1]}: raise ValueError()
                if len(edges)==2 and (self.nodes[nodes[1]]['node_type'] not in ('topic','sourceEvidence') or self.degree.get(nodes[1],0)>64): raise ValueError()
                if not self._within_scope(seed,target,prior_memory_ids,edges): raise ValueError()
                targets.append(target)
            if len(targets)!=len(set(targets)) or set(targets)!=set(ids)-set(seeds): raise ValueError()
            return True
        except (KeyError,TypeError,ValueError):
            raise ValueError('invalid graph context') from None

    def _within_scope(self, seed, target, prior, edges):
        if prior is None: return True
        if any(e['relation']=='topicIncludesMemory' for e in edges): return True
        a,b=self.records[seed],self.records[target]
        if a.get('source_kind') != b.get('source_kind'): return False
        if a['source_kind'] in ('book','web'):
            return bool({e.get('source_id') for e in a['evidence']} & {e.get('source_id') for e in b['evidence']})
        origins=lambda r: {(e.get('source_id'),e.get('narrator_id')) for e in r['evidence'] if e.get('source_id') and e.get('narrator_id')}
        return bool(origins(a) & origins(b))
