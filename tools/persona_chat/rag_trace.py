"""Request-scoped, read-only observations of retrieval; never generation evidence."""
import copy
from contextlib import contextmanager
from contextvars import ContextVar

_sink = ContextVar('rag_demo_sink', default=None)


@contextmanager
def capture_trace(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


def publish(event):
    callback = _sink.get()
    if callback is not None:
        callback(copy.deepcopy(event))


def emit(stage, *, context_memory_ids=None):
    event = {'type': 'stage', 'stage': stage}
    if context_memory_ids is not None:
        event['context_memory_ids'] = list(context_memory_ids)
    publish(event)


def quote_projection(source):
    item = {k: copy.deepcopy(source[k]) for k in ('id', 'quote', 'kind', 'source_id', 'narrator_id') if k in source}
    locator = source.get('locator')
    if isinstance(locator, dict):
        allowed = ('page', 'page_number', 'printed_page', 'start_sample', 'end_sample', 'sample_rate',
                   'author', 'book_title', 'document_id', 'publisher', 'published_at', 'modified_at', 'url')
        item['locator'] = {k: locator[k] for k in allowed if k in locator and isinstance(locator[k], (str, int, float, bool))}
        for key in ('bbox', 'caption_bbox'):
            values = locator.get(key)
            if isinstance(values, list) and all(type(v) in (int, float) for v in values):
                item['locator'][key] = values[:]
    return item


def observe_retrieval(retriever, context, candidates):
    if _sink.get() is None:
        return
    paths = list(candidates.values())
    nodes = dict.fromkeys('memory:' + i for i in context['seed_ids'])
    edges = {}
    for path in paths:
        nodes.update(dict.fromkeys(path['nodes']))
        for edge in path['edges']:
            edges[(edge['from'], edge['to'], edge['relation'])] = {**edge, 'traversed': True}
    retrieved = {r['id'] for r in context['records']}
    # Source links give seeds content even when no neighbor was selected. They are
    # explicitly provenance, not an assertion that the retriever traversed them.
    for ident in retrieved:
        nodes['memory:' + ident] = None
        for neighbor, edge in retriever.adj.get('memory:' + ident, []):
            if edge['relation'] == 'supportEvidence':
                nodes[neighbor] = None
                edges.setdefault((edge['from'], edge['to'], edge['relation']), {**edge, 'traversed': False})
    sources = {}
    for ident in nodes:
        if ident.startswith('memory:'):
            for source in retriever.records[ident[7:]].get('evidence', []):
                item = quote_projection(source)
                if item not in sources.setdefault(source['id'], []):
                    sources[source['id']].append(item)
    projected = []
    for ident in nodes:
        node = retriever.nodes[ident]
        memory_id = ident[7:] if ident.startswith('memory:') else None
        record = retriever.records.get(memory_id, {})
        quotes = [q for source in record.get('evidence', []) for q in sources.get(source['id'], []) if q.get('quote') == source.get('quote')]
        if node['node_type'] == 'sourceEvidence':
            quotes = sources.get(node.get('evidence_id'), [])
        projected.append({'id': ident, 'type': node['node_type'],
                          'label': record.get('title') or node.get('label') or node.get('evidence_id') or ident,
                          'summary': record.get('reported_summary', ''),
                          'quotes': quotes, 'uncertainty': copy.deepcopy(record.get('uncertainty', [])),
                          'state': ('seed' if memory_id in context['seed_ids'] else 'retrieved' if memory_id in retrieved else 'candidate')})
    navigation = None
    if hasattr(retriever, 'navigation_snapshot'):
        reached = [i[7:] for i in nodes if i.startswith('memory:')]
        annotation = retriever.navigation_snapshot(reached)
        by_id = {n['id']: n for n in projected}
        for n in annotation['nodes']:
            safe = {k: copy.deepcopy(n[k]) for k in ('id', 'label', 'parent', 'member_ids', 'member_count', 'atomic_count', 'bucket_id') if k in n}
            safe.update(type=n.get('type', n.get('node_type', 'Navigation')), summary='', quotes=[], uncertainty=[], state='navigation', navigation_only=True)
            if n['id'] in by_id:
                by_id[n['id']].update({k:v for k,v in safe.items() if k not in ('state',)})
            else:
                projected.append(safe); by_id[n['id']]=safe
        for e in annotation['edges']:
            key=(e['from'],e['to'],e['relation'])
            edges.setdefault(key, {'from':e['from'],'to':e['to'],'relation':e['relation'],'traversed':False,'navigation_only':True})
        navigation={'overlay_manifest_sha256':annotation['overlay_manifest_sha256'], 'mode':getattr(retriever,'mode','existing')}
    event={'type': 'retrieval', 'nodes': projected, 'edges': list(edges.values()),
             'paths': copy.deepcopy(paths), 'seed_ids': context['seed_ids'],
             'retrieved_ids': [r['id'] for r in context['records']],
             'candidate_ids': list(candidates), 'graph_manifest_sha256': context['graph_manifest_sha256']}
    if navigation is not None:event['navigation']=navigation
    publish(event)
