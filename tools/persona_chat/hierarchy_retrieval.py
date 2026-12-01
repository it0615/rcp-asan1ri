"""Pinned navigation annotations and bounded semantic-cluster graph retrieval.

Clusters describe similarity, never identity, source facts, or source approval. Only
original atomic records contribute vectors. Original groups inherit navigation
membership through their stored member_card_ids without contributing a vector.
"""
import copy
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from tools.knowledge_graph.build import FLAGS, jdump
from tools.knowledge_graph.navigation import build_navigation, load_config, retrieve_navigation
from tools.knowledge_graph.obsidian import build_memory_model
from .graphrag import GraphRAGRetriever
from .search import frequencies, rank, terms


CLUSTER_POLICY = {
    'algorithm': 'cosine_average_linkage',
    'distance_threshold': .30,
    'max_atomic_members': 12,
    'oversized_split': 'recursive_largest_linkage_branch_then_sorted_ids',
    'bucket': 'deepest_categories_and_confirmed_targets_and_exact_event_occurrence',
    'held_identity_candidates': 'isolated_singletons',
    'group_membership': 'inherit_original_member_card_ids_no_vector_contribution',
    'centroids': 'mean_normalized_asymmetric_retrieval_document_vectors',
    'cluster_vectors': 'symmetric_embeddings_only_for_clustering',
    'seed_limit': 3,
    'candidate_pool_limit': 32,
    'context_limit': 6,
    'candidate_selection': 'round_robin_seed_legacy_and_query_centroid_ranked_clusters',
    'candidate_ranking': 'query_bigrams_then_query_words_then_document_cosine_then_path_priority_then_id',
    'navigation_only': True,
    'same_event_or_identity_inferred': False,
}

_CONTEXT_BUNDLE_RELATION = 'memberOfContextBundle'
_CONTEXT_BUNDLE_RANK_LIMIT = 12


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value):
    return (jdump(value) + '\n').encode()


def _matrix(value, count=None, dimension=None):
    matrix = np.asarray(value, dtype=np.float32)
    if (matrix.ndim != 2 or not matrix.shape[1] or
            (count is not None and matrix.shape[0] != count) or
            (dimension is not None and matrix.shape[1] != dimension) or
            not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) < 1e-8)):
        raise ValueError('invalid embedding vectors')
    return matrix


def _search_binding(store, search):
    ids = [d['id'] for d in search.docs]
    records = {r['id']: r for r in store.memories}
    atomic = {i for i, r in records.items() if r.get('story_scope', 'atomic') == 'atomic'}
    cluster_ids = list(search.cluster_ids)
    if (len(ids) != len(set(ids)) or set(ids) != set(records) or
            len(cluster_ids) != len(set(cluster_ids)) or set(cluster_ids) != atomic):
        raise ValueError('embedding inventory mismatch')
    vectors = _matrix(search.vectors, len(ids))
    symmetric = _matrix(search.cluster_vectors, len(cluster_ids), vectors.shape[1])
    manifest = copy.deepcopy(search.manifest)
    binding = {
        'index_sha256': search.index_sha256,
        'embedding_manifest_sha256': _sha(_json_bytes(manifest)),
        'retrieval_vectors_sha256': _sha(vectors.tobytes(order='C')),
        'symmetric_cluster_vectors_sha256': _sha(symmetric.tobytes(order='C')),
        'document_ids_sha256': _sha(_json_bytes(ids)),
        'atomic_ids_sha256': _sha(_json_bytes(cluster_ids)),
        'dimension': vectors.shape[1],
    }
    if not isinstance(binding['index_sha256'], str) or not binding['index_sha256']:
        raise ValueError('missing index pin')
    return binding, ids, vectors, cluster_ids, symmetric


def _cluster_members(ids, vectors):
    """Deterministic average-linkage cut with a hard leaf-count cap."""
    if len(ids) == 1:
        return [ids]
    distances = np.clip(pdist(vectors.astype(np.float64), metric='cosine'), 0., 2.)
    tree = linkage(distances, method='average')
    labels = fcluster(tree, CLUSTER_POLICY['distance_threshold'], criterion='distance')
    children = {len(ids) + i: (int(row[0]), int(row[1])) for i, row in enumerate(tree)}
    leaves = {i: [ids[i]] for i in range(len(ids))}
    for node, (a, b) in children.items():
        leaves[node] = sorted(leaves[a] + leaves[b])
    groups = defaultdict(list)
    for ident, label in zip(ids, labels):
        groups[int(label)].append(ident)

    def cap(members):
        if len(members) <= CLUSTER_POLICY['max_atomic_members']:
            return [sorted(members)]
        member_set = set(members)
        node = next((n for n in reversed(children) if set(leaves[n]) == member_set), None)
        if node is None:
            # Defensive fallback; fcluster partitions are linkage subtrees.
            ordered = sorted(members)
            return [ordered[i:i + 12] for i in range(0, len(ordered), 12)]
        a, b = children[node]
        return cap(leaves[a]) + cap(leaves[b])

    return sorted((g for members in groups.values() for g in cap(members)), key=lambda g: tuple(g))


def _prepare_overlay(store, search, typed_graph_path, config):
    model = build_memory_model(Path(typed_graph_path))
    records = {r['id']: r for r in store.memories}
    typed = {i: item['node']['record'] for i, item in model['memories'].items()}
    if any(i not in typed or typed[i] != row for i, row in records.items()):
        raise ValueError('typed graph changed canonical memory')
    nav = build_navigation(model, config)
    navigation_targets = {
        target['id']: [item['memory_id'] for item in retrieve_navigation(
            model, nav, target['id'], include_held=False, limit=10000)
            if item['memory_id'] in records]
        for target in config['targets']
    }
    search_binding, ids, vectors, atomic_ids, symmetric = _search_binding(store, search)
    nav_lookup = {n['id']: n for n in nav['nodes']}
    typed_lookup = {n['id']: n for n in model['nodes']}
    categories = defaultdict(set)
    targets = defaultdict(set)
    held = defaultdict(list)
    annotations = []
    for e in nav['edges']:
        if e['from'].startswith('memory:') and e['from'][7:] in records:
            if e['relation'] == 'classifiedUnder':
                categories[e['from'][7:]].add(e['to'])
            elif e['relation'] in ('aboutCanonical', 'recordOf'):
                targets[e['from'][7:]].add(e['to'])
    # Preserve candidate identity evidence as a visible annotation, never a route
    # used by the retriever or a confirmed canonical membership.
    for adjudication in nav['adjudications']:
        if adjudication['decision'] != 'candidate':
            continue
        memory_ids = set()
        node_id = adjudication['node_id']
        if node_id.startswith('memory:'):
            memory_ids.add(node_id[7:])
        for sid in adjudication.get('statement_ids', []):
            st = typed_lookup[sid]
            memory_ids.add(st['memory_id'])
        for mid in sorted(memory_ids & set(records)):
            held[mid].append(adjudication['target_id'])
            if not node_id.startswith('memory:'):
                annotations.append({'from': 'memory:' + mid, 'to': node_id,
                    'relation': 'navigationOwnedEntity', 'nature': 'navigation',
                    'navigation_only': True, 'basis_statement_ids': adjudication.get('statement_ids', [])})
    depth = {}
    def nav_depth(ident):
        if ident not in depth:
            parent = nav_lookup[ident].get('parent')
            depth[ident] = 0 if parent is None else nav_depth(parent) + 1
        return depth[ident]
    buckets = defaultdict(list)
    for index, mid in enumerate(atomic_ids):
        cats = categories[mid]
        deepest = tuple(sorted(c for c in cats if nav_depth(c) == max(map(nav_depth, cats), default=0)))
        key = (deepest, tuple(sorted(targets[mid])), mid if mid in held else '')
        buckets[key].append((mid, index))
    nodes = copy.deepcopy(nav['nodes'])
    edges = copy.deepcopy(nav['edges']) + annotations
    clusters, centroids = [], []
    document_vectors = {ident: vectors[i] for i, ident in enumerate(ids)}
    member_cluster = {}
    for key in sorted(buckets):
        bucket = sorted(buckets[key])
        mids = [m for m, _ in bucket]
        positions = [i for _, i in bucket]
        for members in _cluster_members(mids, symmetric[positions]):
            ident = 'cluster:' + _sha(_json_bytes([nav['config_sha256'], search_binding, key, members]))[:24]
            centroid = np.mean([document_vectors[i] for i in members], axis=0, dtype=np.float64)
            norm = np.linalg.norm(centroid)
            # Antipodal asymmetric vectors retain a deterministic valid member
            # centroid; symmetric clusters can differ from retrieval geometry.
            if norm < 1e-8:
                centroid = document_vectors[members[0]].astype(np.float64)
                norm = np.linalg.norm(centroid)
            centroids.append((centroid / norm).astype(np.float32))
            cluster = {'id': ident, 'type': 'SemanticCluster', 'node_type': 'semanticCluster',
                'label': '유사 기억 ' + str(len(clusters) + 1), 'navigation_only': True,
                'same_event_or_identity_inferred': False, 'member_ids': members,
                'category_ids': list(key[0]), 'confirmed_target_ids': list(key[1]),
                'held_identity_candidate': bool(key[2]), 'inherited_group_ids': [], **FLAGS}
            clusters.append(cluster)
            for mid in members:
                member_cluster[mid] = cluster
                edges.append({'from': 'memory:' + mid, 'to': ident,
                    'relation': 'memberOfCluster', 'nature': 'navigation', 'navigation_only': True,
                    'basis': 'symmetric_embedding_similarity', 'same_event_or_identity_inferred': False})
            for category in key[0]:
                edges.append({'from': ident, 'to': category, 'relation': 'clusterUnder',
                              'nature': 'navigation', 'navigation_only': True})
    for mid, row in sorted(records.items()):
        if row.get('story_scope', 'atomic') == 'atomic':
            continue
        grouped = defaultdict(list)
        for member in row.get('member_card_ids', []):
            if member not in member_cluster:
                raise ValueError('group references non-atomic or missing record')
            grouped[member_cluster[member]['id']].append(member)
        for cluster_id, members in sorted(grouped.items()):
            member_cluster[members[0]]['inherited_group_ids'].append(mid)
            edges.append({'from': 'memory:' + mid, 'to': cluster_id,
                'relation': 'memberOfCluster', 'nature': 'navigation', 'navigation_only': True,
                'basis': 'original_member_card_ids', 'basis_member_card_ids': sorted(members),
                'same_event_or_identity_inferred': False})
    nodes += clusters
    sizes = Counter(len(n['member_ids']) for n in clusters)
    payload = {'schema_version': 1, 'navigation_only': True,
        'cluster_policy': copy.deepcopy(CLUSTER_POLICY), 'nodes': nodes, 'edges': edges,
        'adjudications': nav['adjudications'], 'classification_reviews': nav['classification_reviews'],
        'navigation_targets': navigation_targets,
        'typed_source_outputs': nav['source_outputs'], 'config_sha256': nav['config_sha256'],
        'search_binding': search_binding,
        'held_identity_memory_ids': sorted(held),
        'excluded_typed_memory_ids': sorted(set(typed) - set(records)),
        'counts': {'memories': len(records), 'atomic_inputs': len(atomic_ids),
            'retained_groups': len(records) - len(atomic_ids),
            'classifications': sum(n['type'] == 'Classification' for n in nodes),
            'representative_series_occurrences': len(nav['nodes']) - sum(n['type'] == 'Classification' for n in nav['nodes']),
            'clusters': len(clusters), 'singletons': sizes[1],
            'cluster_size_distribution': {str(k): v for k, v in sorted(sizes.items())},
            'inherited_group_memberships': sum(e.get('basis') == 'original_member_card_ids' for e in edges),
            'held_identity_candidates': len(held), 'excluded_typed_memories': len(set(typed) - set(records))}}
    return payload, np.stack(centroids) if centroids else np.empty((0, vectors.shape[1]), dtype=np.float32), model, nav


def build_cluster_overlay(store, search, typed_graph_path, navigation_config, destination):
    """Write a separate reproducible overlay; never modify memory/source files."""
    config = load_config(navigation_config)
    payload, centroids, model, _ = _prepare_overlay(store, search, typed_graph_path, config)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    centroid_file = io.BytesIO()
    np.save(centroid_file, centroids, allow_pickle=False)
    outputs = {'overlay.json': _json_bytes(payload), 'centroids.npy': centroid_file.getvalue(),
               'navigation-config.json': _json_bytes(config)}
    for name, raw in outputs.items():
        (destination / name).write_bytes(raw)
    manifest = {'schema_version': 1, 'dataset_id': store._dataset_id,
        'dataset_sha256': store.dataset_sha256,
        'source_corpus_manifest_sha256': store.source_corpus_manifest_sha256,
        'typed_graph_path': str(Path(typed_graph_path).resolve()),
        'typed_graph_manifest_sha256': model['graph_manifest_sha256'],
        'navigation_config_path': str(Path(navigation_config).resolve()) if isinstance(navigation_config, (str, Path)) else None,
        'navigation_config_sha256': payload['config_sha256'],
        'search_binding': payload['search_binding'], 'cluster_policy': copy.deepcopy(CLUSTER_POLICY),
        'counts': payload['counts'], 'navigation_only': True,
        'same_event_or_identity_inferred': False,
        'outputs': {name: _sha(raw) for name, raw in outputs.items()}}
    (destination / 'manifest.json').write_bytes(_json_bytes(manifest))
    return manifest


class HierarchyGraphRetriever(GraphRAGRetriever):
    def __init__(self, store, search, graph_path, expected_graph_sha256,
                 overlay_path, expected_overlay_sha256, mode='existing', *,
                 context_bundle_index=None):
        super().__init__(store, search, graph_path, expected_graph_sha256)
        try:
            if mode not in ('existing', 'cluster'):
                raise ValueError('unsupported retrieval mode')
            path = Path(overlay_path)
            raw = (path / 'manifest.json').read_bytes()
            self.overlay_manifest_sha256 = _sha(raw)
            if self.overlay_manifest_sha256 != expected_overlay_sha256:
                raise ValueError('overlay manifest pin')
            manifest = json.loads(raw)
            required = {'overlay.json', 'centroids.npy', 'navigation-config.json'}
            if (manifest['schema_version'] != 1 or set(manifest['outputs']) != required or
                    manifest['dataset_id'] != store._dataset_id or
                    manifest['dataset_sha256'] != store.dataset_sha256 or
                    manifest['source_corpus_manifest_sha256'] != store.source_corpus_manifest_sha256 or
                    manifest['cluster_policy'] != CLUSTER_POLICY or
                    manifest['navigation_only'] is not True or manifest['same_event_or_identity_inferred'] is not False):
                raise ValueError('overlay binding')
            blobs = {name: (path / name).read_bytes() for name in required}
            if any(_sha(blob) != manifest['outputs'][name] for name, blob in blobs.items()):
                raise ValueError('overlay output pin')
            config = json.loads(blobs['navigation-config.json'])
            if manifest.get('navigation_config_path') and load_config(manifest['navigation_config_path']) != config:
                raise ValueError('original config changed')
            payload, expected_centroids, model, nav = _prepare_overlay(store, search, manifest['typed_graph_path'], config)
            loaded = json.loads(blobs['overlay.json'])
            centroids = np.load(io.BytesIO(blobs['centroids.npy']), allow_pickle=False)
            if (payload != loaded or not np.array_equal(centroids, expected_centroids) or
                    model['graph_manifest_sha256'] != manifest['typed_graph_manifest_sha256'] or
                    manifest['navigation_config_sha256'] != payload['config_sha256'] or
                    manifest['search_binding'] != payload['search_binding'] or manifest['counts'] != payload['counts']):
                raise ValueError('overlay semantic mismatch')
            self.mode = mode
            self._overlay = payload
            self._typed_model, self._navigation = model, nav
            self._centroids = centroids
            self._clusters = [n for n in payload['nodes'] if n['type'] == 'SemanticCluster']
            self._cluster_members = {n['id']: tuple(n['member_ids']) for n in self._clusters}
            self._cluster_positions = {n['id']: i for i, n in enumerate(self._clusters)}
            self._membership = defaultdict(list)
            self._membership_edges = {}
            for e in payload['edges']:
                if e['relation'] == 'memberOfCluster':
                    self._membership[e['from'][7:]].append(e['to'])
                    self._membership_edges[(e['from'], e['to'])] = e
            self._doc_positions = {d['id']: i for i, d in enumerate(search.docs)}
            # Display totals are derived only after all persisted inputs pass
            # validation. Sets prevent a group inherited through several
            # clusters, or a memory with several classification routes, from
            # counting more than once. Candidate identities never contribute
            # to confirmed canonical membership totals.
            members = defaultdict(set, {'memory:' + i: {i} for i in self.records})
            count_relations = {'classifiedUnder', 'aboutCanonical', 'recordOf',
                               'memberOfCluster', 'narrowerThan', 'clusterUnder',
                               'navigationOwnedEntity'}
            count_edges = [e for e in payload['edges'] if e['relation'] in count_relations]
            changed = True
            while changed:
                changed = False
                for edge in count_edges:
                    source_members = members[edge['from']]
                    target_members = members[edge['to']]
                    before = len(target_members)
                    target_members.update(source_members)
                    changed |= len(target_members) != before
            self._navigation_member_counts = {ident: len(values) for ident, values in members.items()}
            # Trace projection can inspect a traversed cluster without weakening
            # the baseline adjacency or its stored-edge validator.
            self.nodes.update({n['id']: copy.deepcopy(n) for n in self._clusters})
        except (OSError, KeyError, TypeError, ValueError, UnicodeError, json.JSONDecodeError):
            raise ValueError('invalid pinned hierarchy overlay') from None
        self._context_bundle_members = {}
        self._context_bundle_edges = {}
        self.context_bundle_count = 0
        if context_bundle_index is not None:
            self._install_context_bundles(context_bundle_index)

    def _install_context_bundles(self, index):
        if self.mode != 'cluster':
            raise ValueError('context bundles require cluster retrieval')
        self._context_bundle_docs = tuple(copy.deepcopy(index.docs))
        self._context_bundle_vectors = _matrix(index.vectors, len(self._context_bundle_docs),
                                               self._centroids.shape[1])
        self._context_bundle_pin = index.manifest_sha256
        for document in self._context_bundle_docs:
            ident = document['id']
            members = tuple(document['member_ids'])
            if (not ident.startswith('context-bundle:') or ident in self.nodes or len(members) < 2
                    or len(members) != len(set(members)) or
                    any(member not in self.records or self.records[member].get('story_scope', 'atomic') != 'atomic'
                        for member in members)):
                raise ValueError('invalid context bundle membership')
            self._context_bundle_members[ident] = members
            self.nodes[ident] = {'id': ident, 'node_type': 'contextBundle', 'label': '구술 문맥 묶음',
                                 'member_ids': list(members), 'member_count': len(members),
                                 'navigation_only': True}
            for member in members:
                self._context_bundle_edges[(member, ident)] = {
                    'from': 'memory:' + member, 'to': ident, 'relation': _CONTEXT_BUNDLE_RELATION,
                    'nature': 'navigation', 'navigation_only': True,
                }
        self.context_bundle_count = len(self._context_bundle_docs)
        self._context_bundle_df = frequencies(self._context_bundle_docs)
        self._context_bundle_terms = {doc['id']: set(terms(doc['text'])) for doc in self._context_bundle_docs}

    def _rank_context_bundles(self, current, lexical_query, query, prior):
        """Retrieve bundle documents independently of the individual-memory hits."""
        documents = self._context_bundle_docs
        scores = self._context_bundle_vectors @ query
        allowed = {doc['id']: i for i, doc in enumerate(documents)
                   if prior is None or any(member in prior for member in doc['member_ids'])}
        if not allowed:
            return []
        eligible = [documents[index] for index in allowed.values()]
        dense = sorted(allowed, key=lambda ident: (-float(scores[allowed[ident]]), ident))[:_CONTEXT_BUNDLE_RANK_LIMIT]
        df = self._context_bundle_df if prior is None else frequencies(eligible)
        lexical = {}
        for wording in dict.fromkeys([current, lexical_query or current]):
            words = set(terms(wording))
            hits = rank(eligible, wording, limit=_CONTEXT_BUNDLE_RANK_LIMIT, df=df)
            for position, doc in enumerate(hits):
                ident = doc['id']
                if len(words & self._context_bundle_terms[ident]) >= 2:
                    lexical[ident] = max(lexical.get(ident, 0), 1 / (61 + position))
        # A bundle needs lexical and dense agreement to spend space in the
        # planner. Broad semantic matches alone can attach an unrelated scene.
        fused = {ident: lexical[ident] + 1 / (61 + position) for position, ident in enumerate(dense)
                 if ident in lexical and scores[allowed[ident]] > 0}
        return sorted(fused, key=lambda ident: (-fused[ident], ident))

    def _context_bundle_candidates(self, current, lexical_query, query, seeds, prior, author_scope, limit):
        if author_scope is not None:
            return seeds, [], None, {}
        ranked = self._rank_context_bundles(current, lexical_query, query, prior)
        query_terms = set(terms(current + ' ' + (lexical_query or '')))
        for bundle_id in ranked:
            members = self._context_bundle_members[bundle_id]
            if not all(self._eligible(i) for i in members):
                continue
            def member_rank(ident):
                evidence = self.records[ident]['evidence']
                excerpt_terms = set(terms(' '.join(e['quote'] for e in evidence)))
                relevance = len(query_terms & excerpt_terms)
                return (-relevance, -float(self.search.vectors[self._doc_positions[ident]] @ query), ident)

            ordered = sorted(members, key=member_rank)
            anchored = [ident for ident in ordered if ident in seeds]
            if not anchored:
                if prior is not None or (limit == 1 and seeds):
                    continue
                keep = min(2, limit - 1)
                seeds = seeds[:keep] + ordered[:1]
                anchored = ordered[:1]
            seed = anchored[0]
            paths = {}
            for target in ordered:
                if target in seeds or len(seeds) >= limit:
                    continue
                edges = [self._context_bundle_edges[(ident, bundle_id)] for ident in (seed, target)]
                if self._within_scope(seed, target, prior, edges):
                    paths[target] = {'seed_id': seed, 'target_id': target,
                                     'nodes': ['memory:' + seed, bundle_id, 'memory:' + target],
                                     'edges': copy.deepcopy(edges)}
                    break
            return seeds, ranked, bundle_id, paths
        return seeds, ranked, None, {}

    @property
    def overlay_public(self):
        return copy.deepcopy(self._overlay)

    def navigation_snapshot(self, memory_ids):
        if not isinstance(memory_ids, (list, tuple, set)) or any(i not in self.records for i in memory_ids):
            raise ValueError('invalid navigation memory ids')
        wanted = {'memory:' + i for i in memory_ids}
        nav = {n['id']: n for n in self._overlay['nodes']}
        typed = {n['id']: n for n in self._typed_model['nodes']}
        edges, included = [], set()
        # Include only source-owned annotations for the reached memory IDs.
        for e in self._overlay['edges']:
            if e['from'] in wanted:
                edges.append(copy.deepcopy(e)); included.add(e['to'])
        for e in self._overlay['edges']:
            if e['from'] in included and e['relation'] in ('candidateForCanonical', 'memberOfCanonical'):
                edges.append(copy.deepcopy(e)); included.add(e['to'])
        changed = True
        while changed:
            changed = False
            for e in self._overlay['edges']:
                if e['from'] in included and e['relation'] in ('narrowerThan', 'clusterUnder') and e not in edges:
                    edges.append(copy.deepcopy(e)); included.add(e['to']); changed = True
        nodes = []
        for ident in sorted(included):
            n = copy.deepcopy(nav.get(ident) or typed[ident])
            n.pop('record', None)
            n['navigation_only'] = True
            n.setdefault('node_type', n['type'])
            n['member_count'] = self._navigation_member_counts.get(ident, 0)
            if n['type'] == 'SemanticCluster':
                n['atomic_count'] = len(n['member_ids'])
            nodes.append(n)
        reached = set(memory_ids)
        for ident, members in self._context_bundle_members.items():
            observed = [member for member in members if member in reached]
            if len(observed) >= 2:
                nodes.append(copy.deepcopy(self.nodes[ident]))
                edges.extend(copy.deepcopy(self._context_bundle_edges[(member, ident)]) for member in observed)
        return {'nodes': nodes, 'edges': [{**e, 'navigation_only': True} for e in edges],
                'overlay_manifest_sha256': self.overlay_manifest_sha256,
                'navigation_only': True}

    def _legacy_neighbors(self, seed, seeds, prior, author_scope):
        start = 'memory:' + seed
        frontier = [(start, [start], [])]
        for depth in range(2):
            next_frontier = []
            for node, nodes, edges in frontier:
                if self.nodes[node]['node_type'] in ('topic', 'sourceEvidence') and self.degree.get(node, 0) > 64:
                    continue
                for neighbor, edge in self.adj.get(node, []):
                    if neighbor in nodes:
                        continue
                    nn, ee = nodes + [neighbor], edges + [edge]
                    if self.nodes[neighbor]['node_type'] == 'semanticMemoryCandidate':
                        target = neighbor[7:]
                        concrete = any(e['relation'] in ('topicIncludesMemory', 'supportEvidence') for e in ee)
                        if (target not in seeds and (author_scope is None or (target in author_scope and concrete)) and
                                self._eligible(target) and self._within_scope(seed, target, prior, ee)):
                            yield target, {'seed_id': seed, 'target_id': target, 'nodes': nn, 'edges': copy.deepcopy(ee)}
                    elif depth == 0 and self.nodes[neighbor]['node_type'] in ('topic', 'sourceEvidence'):
                        next_frontier.append((neighbor, nn, ee))
            frontier = next_frontier

    def _cluster_neighbors(self, seed, seeds, prior, author_scope, query, centroid_scores):
        clusters = sorted(self._membership.get(seed, []),
                          key=lambda c: (-float(centroid_scores[self._cluster_positions[c]]), c))
        for cluster in clusters:
            members = sorted(self._cluster_members[cluster],
                key=lambda i: (-float(self.search.vectors[self._doc_positions[i]] @ query), i))
            for target in members:
                if target in seeds or (author_scope is not None and target not in author_scope) or not self._eligible(target):
                    continue
                edges = [copy.deepcopy(self._membership_edges[('memory:' + i, cluster)]) for i in (seed, target)]
                if self._within_scope(seed, target, prior, edges):
                    yield target, {'seed_id': seed, 'target_id': target,
                        'nodes': ['memory:' + seed, cluster, 'memory:' + target], 'edges': edges}

    def retrieve_conversation(self, rewritten, original, limit):
        from .search import retrieval_query

        query=retrieval_query(rewritten,original)
        if self.mode=='existing':
            return self.retrieve(query,[],limit=limit)
        return self.retrieve(query,[],limit=limit,lexical_query=original)

    def retrieve(self, current, history, prior_memory_ids=None, limit=6, *, lexical_query=None):
        if self.mode == 'existing':
            return super().retrieve(current, history, prior_memory_ids, limit)
        from .rag_trace import emit, observe_retrieval, publish
        emit('searching')
        if (not isinstance(current, str) or not current.strip() or not isinstance(history, list) or
                any(not isinstance(h, str) for h in history) or type(limit) is not int or not 0 <= limit <= 6):
            raise ValueError('invalid retrieval arguments')
        if prior_memory_ids is not None:
            self._validate_prior(prior_memory_ids)
            if len(prior_memory_ids) > limit:
                raise ValueError('limit smaller than prior memories')
        result = self.empty_context()
        if not limit:
            return result
        query = np.asarray(self.search.query_vector(current), dtype=np.float32)
        if (query.ndim != 1 or query.shape != (self._centroids.shape[1],) or
                not np.isfinite(query).all() or np.linalg.norm(query) < 1e-8):
            raise ValueError('invalid query embedding')
        query = query / np.linalg.norm(query)
        centroid_scores = self._centroids @ query
        options={'lexical_query':lexical_query} if lexical_query is not None else {}
        rows = ([self.store.get(i) for i in prior_memory_ids] if prior_memory_ids is not None else
                self.search.search(current, history, limit=min(limit, 3), prior_memory_ids=None, **options))
        seeds = []
        for row in rows:
            row = copy.deepcopy(row); row.pop('heuristic_retrieval_score', None)
            ident = row.get('id')
            if ident not in self.records or row != self.records[ident] or ident in seeds:
                raise ValueError('noncanonical search result')
            if prior_memory_ids is not None and ident not in prior_memory_ids:
                raise ValueError('search outside prior scope')
            if self._eligible(ident):
                seeds.append(ident)
        author_scope = (self.search.book_author_scope(current) if prior_memory_ids is None and hasattr(self.search, 'book_author_scope') else None)
        if author_scope is not None:
            seeds = [i for i in seeds if i in author_scope]
        candidates = {}
        if self.context_bundle_count:
            baseline_seeds = list(seeds)
            seeds, ranked_bundles, selected_bundle, bundle_paths = self._context_bundle_candidates(
                current, lexical_query, query, seeds, prior_memory_ids, author_scope, limit)
            candidates.update(bundle_paths)
        active = []
        for seed in seeds:
            active.extend([iter(self._legacy_neighbors(seed, seeds, prior_memory_ids, author_scope)),
                           iter(self._cluster_neighbors(seed, seeds, prior_memory_ids, author_scope, query, centroid_scores))])
        while active and len(candidates) < CLUSTER_POLICY['candidate_pool_limit']:
            remaining = []
            for iterator in active:
                for target, path in iterator:
                    if target not in candidates:
                        candidates[target] = path; remaining.append(iterator); break
                if len(candidates) >= CLUSTER_POLICY['candidate_pool_limit']:
                    break
            active = remaining
        words = set(re.findall(r'[\w가-힣]+', current.lower()))
        def bigrams(text):
            return {text[i:i + 2] for i in range(len(text) - 1) if text[i].isalnum() and text[i + 1].isalnum()}
        grams = bigrams(current.lower())
        def score(ident):
            rec = self.records[ident]
            text = ' '.join([rec['title'], rec['reported_summary'], *rec['topics']]).lower()
            relations = {e['relation'] for e in candidates[ident]['edges']}
            priority = 0 if 'topicIncludesMemory' in relations else 1 if 'supportEvidence' in relations else 2
            dense = float(self.search.vectors[self._doc_positions[ident]] @ query)
            return (-len(grams & bigrams(text)), -sum(w in text for w in words), -dense, priority, ident)
        chosen = sorted(candidates, key=score)
        if self.context_bundle_count and bundle_paths:
            chosen = list(bundle_paths) + [ident for ident in chosen if ident not in bundle_paths]
        selected = seeds + chosen[:max(0, limit - len(seeds))]
        result['records'] = [copy.deepcopy(self.records[i]) for i in selected]
        result['seed_ids'] = seeds
        result['paths'] = [candidates[i] for i in selected if i in candidates]
        self.validate_context(result, prior_memory_ids)
        if self.context_bundle_count:
            publish({'type': 'context_bundle_search', 'bundle_index_sha256': self._context_bundle_pin,
                     'ranked_bundle_ids': ranked_bundles, 'selected_bundle_id': selected_bundle,
                     'baseline_seed_ids': baseline_seeds, 'seed_ids': seeds,
                     'added_member_ids': [ident for ident in seeds if ident not in baseline_seeds],
                     'selected_member_ids': [ident for ident in selected
                                             if ident in self._context_bundle_members.get(selected_bundle, ())]})
        observe_retrieval(self, result, candidates)
        return result

    def validate_context(self, context, prior_memory_ids=None):
        try:
            if (set(context) != {'records', 'seed_ids', 'paths', 'graph_manifest_sha256'} or
                    context['graph_manifest_sha256'] != self.graph_manifest_sha256):
                raise ValueError()
            records, seeds, paths = context['records'], context['seed_ids'], context['paths']
            if not isinstance(records, list) or len(records) > 6 or not isinstance(seeds, list) or not isinstance(paths, list):
                raise ValueError()
            ids = [r['id'] for r in records]
            if (len(ids) != len(set(ids)) or len(seeds) != len(set(seeds)) or
                    any(r != self.records[r['id']] or not self._eligible(r['id']) for r in records)):
                raise ValueError()
            group_paths = [p for p in paths if any(e.get('relation') in ('memberOfCluster', _CONTEXT_BUNDLE_RELATION)
                                                   for e in p['edges'])]
            group_targets = set()
            for p in group_paths:
                if self.mode != 'cluster' or set(p) != {'seed_id', 'target_id', 'nodes', 'edges'}:
                    raise ValueError()
                seed, target, nodes, edges = p['seed_id'], p['target_id'], p['nodes'], p['edges']
                if (seed not in seeds or target not in ids or target in seeds or target in group_targets or
                        len(nodes) != 3 or len(edges) != 2 or nodes[0] != 'memory:' + seed or
                        nodes[-1] != 'memory:' + target or len(set(nodes)) != 3):
                    raise ValueError()
                if edges[0].get('relation') == _CONTEXT_BUNDLE_RELATION:
                    members, stored_edges = self._context_bundle_members, self._context_bundle_edges
                    expected_key = (seed, target)
                else:
                    members, stored_edges = self._cluster_members, self._membership_edges
                    expected_key = ('memory:' + seed, 'memory:' + target)
                if target not in members.get(nodes[1], ()):
                    raise ValueError()
                for i, ident in enumerate(expected_key):
                    expected = stored_edges.get((ident, nodes[1]))
                    if expected is None or edges[i] != expected:
                        raise ValueError()
                if not self._within_scope(seed, target, prior_memory_ids, edges):
                    raise ValueError()
                group_targets.add(target)
            baseline = copy.deepcopy(context)
            baseline['records'] = [r for r in records if r['id'] not in group_targets]
            baseline['paths'] = [p for p in paths if p not in group_paths]
            super().validate_context(baseline, prior_memory_ids)
            targets = [p['target_id'] for p in paths]
            if len(targets) != len(set(targets)) or set(targets) != set(ids) - set(seeds):
                raise ValueError()
            return True
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError('invalid graph context') from None
