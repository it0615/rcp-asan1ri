"""Independent pinned text embeddings for the frozen four-way comparison.

Clustering represents semantic navigation only. Original rows and the legacy
lexical/dense reciprocal-rank fusion remain the source of retrieval behavior.
"""
import copy
import io
import importlib.metadata
import platform
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .memory_index import (
    MODEL_TREE_SHA256, POLICY, REVISION, MemorySearch, check_vectors, digest,
    model_hash,
)
from .semantic import GPU_LOCK, fingerprint


MODEL_PINS = {
    'qwen': {
        'model_id': 'Qwen/Qwen3-Embedding-0.6B',
        'revision': REVISION,
        'model_tree_sha256': MODEL_TREE_SHA256,
        'dimension': 1024,
    },
    'gemma2': {
        'model_id': 'google/embeddinggemma-2',
        'revision': 'f9972ac22e696a105c482202646979e33e4b5a1e',
        'model_tree_sha256': 'b0ce02e4ec16a4ee39b7e40b0c902b388a08028c9b5c5e11f739fb29db221517',
        'dimension': 768,
    },
}
QWEN_CLUSTER_INSTRUCTION = 'Identify the main category or theme of the text.'
INDEX_FILES = ('documents.jsonl', 'vectors.npy', 'cluster_ids.json', 'cluster_vectors.npy')


def _policy(model_key):
    if model_key == 'qwen':
        return {
            **POLICY,
            'document_prefix': '',
            'query_prefix': 'Instruct: ' + POLICY['query_instruction'] + '\nQuery: ',
            'cluster_prefix': 'Instruct: ' + QWEN_CLUSTER_INSTRUCTION + '\nQuery: ',
            'cluster_task': 'symmetric_topic_clustering',
            'output_dtype': 'float32',
        }
    return {
        'origin': 'production-pinned-embeddinggemma2-text-native',
        'document_prefix': 'title: none | text: ',
        'query_prefix': 'task: search result | query: ',
        'cluster_prefix': 'task: clustering | query: ',
        'document_prompt_name': 'Document',
        'query_prompt_name': 'SearchQuery',
        'cluster_prompt_name': 'Clustering',
        'cluster_task': 'symmetric_topic_clustering',
        'modalities': ['text'], 'vision_config': None, 'audio_config': None,
        'pooling': 'masked_mean', 'include_prompt': True,
        'projection': 'native_text_embedding_projection_512_to_768',
        'normalization': 'l2', 'padding': 'right', 'max_tokens': 8192,
        'truncation': False, 'batch_max': 8, 'dtype': 'float32',
        'output_dtype': 'float32', 'device': 'mps',
    }


def runtime_versions():
    return {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'torch': importlib.metadata.version('torch'),
        'transformers': importlib.metadata.version('transformers'),
    }


class EmbeddingBackend:
    """Offline-only native Transformers encoder; pins never depend on caller trust."""

    def __init__(self, model_key, model_path, revision, *, query_device=None):
        if model_key not in MODEL_PINS:
            raise ValueError('unknown embedding backend')
        if query_device not in (None,'cpu') or (query_device is not None and model_key!='gemma2'):
            raise ValueError('unsupported query execution device')
        self._query_device=query_device
        self.model_key = model_key
        self.model_path = Path(model_path)
        self.revision = revision
        self._pin = copy.deepcopy(MODEL_PINS[model_key])
        if revision != self._pin['revision'] or self.model_path.name != revision:
            raise ValueError('model pin mismatch')
        self._files = fingerprint(self.model_path)
        self._runtime_versions = runtime_versions()
        self.verify_model()
        self._policy = _policy(model_key)
        self.model = None
        self.tokenizer = None
        self._snapshot = None
        self.batch_metrics = []
        self._active_task = None

    @property
    def execution_device(self):
        return self._query_device or self._policy['device']

    def verify_model(self):
        if runtime_versions() != self._runtime_versions:
            raise ValueError('encoder runtime version mismatch')
        if model_hash(self.model_path) != self._pin['model_tree_sha256']:
            raise ValueError('model pin mismatch')

    @property
    def metadata(self):
        return copy.deepcopy({
            'model_key': self.model_key, **self._pin,
            'model_files': self._files, 'encoding_policy': self._policy,
            'runtime_versions': self._runtime_versions,
        })

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.verify_model()
        snapshot = tempfile.TemporaryDirectory(prefix='comparison-embedding-model-')
        target = Path(snapshot.name)
        for source in sorted(self.model_path.rglob('*')):
            if source.is_file():
                out = target / source.relative_to(self.model_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, out)
        if model_hash(target) != self._pin['model_tree_sha256']:
            raise ValueError('model snapshot mismatch')
        tokenizer = AutoTokenizer.from_pretrained(
            target, local_files_only=True, trust_remote_code=False,
            padding_side=self._policy['padding'],
        )
        config = AutoConfig.from_pretrained(target, local_files_only=True, trust_remote_code=False)
        if self.model_key == 'gemma2':
            if config.model_type != 'embedding_gemma2':
                raise ValueError('model architecture mismatch')
            config.vision_config = None
            config.audio_config = None
        dtype = torch.float16 if self.model_key == 'qwen' else torch.float32
        model = AutoModel.from_pretrained(
            target, config=config, local_files_only=True,
            trust_remote_code=False, dtype=dtype,
        ).to(self.execution_device).eval()
        if model_hash(target) != self._pin['model_tree_sha256']:
            raise ValueError('model snapshot changed during load')
        self._snapshot = snapshot
        self.tokenizer = tokenizer
        self.model = model

    def _encode_texts(self, texts):
        import torch

        with GPU_LOCK:
            self._load()
            batches = []
            for start in range(0, len(texts), self._policy['batch_max']):
                clock = time.monotonic()
                batch = texts[start:start + self._policy['batch_max']]
                tokens = self.tokenizer(batch, padding=True, truncation=False, return_tensors='pt')
                token_count = int(tokens['input_ids'].shape[1])
                if token_count > self._policy['max_tokens']:
                    raise ValueError('document or query exceeds token bound; no truncation')
                tokens = tokens.to(self.execution_device)
                with torch.inference_mode():
                    hidden = self.model(**tokens).last_hidden_state
                    mask = tokens['attention_mask']
                    if self.model_key == 'qwen':
                        indices = mask.shape[1] - 1 - mask.flip(1).argmax(1)
                        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices].float()
                    else:
                        mask = mask.unsqueeze(-1).float()
                        pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                    vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
                value = np.array(vectors.cpu().numpy(), copy=True)
                check_vectors(value, len(batch), self._pin['dimension'])
                batches.append(value)
                metric = {
                    'model_key': self.model_key, 'task': self._active_task,
                    'completed': start + len(batch), 'total': len(texts),
                    'batch_rows': len(batch), 'max_padded_tokens': token_count,
                    'elapsed_seconds': round(time.monotonic() - clock, 6),
                }
                self.batch_metrics.append(metric)
                print(json.dumps({'embedding_batch': metric}, sort_keys=True), flush=True)
            return np.concatenate(batches)

    def _encode(self, texts, task):
        if self._query_device is not None and task!='query':
            raise ValueError('query-only runtime cannot build document or cluster vectors')
        if not isinstance(texts, (list, tuple)) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('invalid embedding texts')
        with GPU_LOCK:
            self.verify_model()
            self._active_task = task
            prepared = [self._policy[task + '_prefix'] + text for text in texts]
            vectors = check_vectors(self._encode_texts(prepared), len(texts), self._pin['dimension'])
            self.verify_model()
            return vectors

    def encode_documents(self, texts):
        return self._encode(texts, 'document')

    def encode_queries(self, texts):
        return self._encode(texts, 'query')

    def encode_clusters(self, texts):
        return self._encode(texts, 'cluster')


def _documents(store):
    docs = [{'id': row['id'], 'text': store.query_text(row['id'])}
            for row in sorted(store.memories, key=lambda row: row['id'])]
    if not docs or len({row['id'] for row in docs}) != len(docs):
        raise ValueError('invalid documents')
    return docs


def _atomic_ids(store, docs):
    ids = [doc['id'] for doc in docs if store.get(doc['id']).get('story_scope', 'atomic') == 'atomic']
    if not ids:
        raise ValueError('no atomic clustering documents')
    return ids


def build_comparison_index(store, destination, backend):
    """Write a separate, immutable full retrieval plus atomic clustering index."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    backend.verify_model()
    docs = _documents(store)
    cluster_ids = _atomic_ids(store, docs)
    texts = {doc['id']: doc['text'] for doc in docs}
    metric_start = len(backend.batch_metrics)
    vectors = backend.encode_documents([doc['text'] for doc in docs])
    cluster_vectors = backend.encode_clusters([texts[ident] for ident in cluster_ids])
    check_vectors(vectors, len(docs), backend.metadata['dimension'])
    check_vectors(cluster_vectors, len(cluster_ids), backend.metadata['dimension'])
    (dest / 'documents.jsonl').write_text(''.join(json.dumps(doc, ensure_ascii=False, sort_keys=True) + '\n' for doc in docs), encoding='utf-8')
    (dest / 'cluster_ids.json').write_text(json.dumps(cluster_ids, ensure_ascii=False) + '\n', encoding='utf-8')
    np.save(dest / 'vectors.npy', vectors, allow_pickle=False)
    np.save(dest / 'cluster_vectors.npy', cluster_vectors, allow_pickle=False)
    backend.verify_model()
    receipt = {
        'version': 1, 'kind': 'fourway-comparison-memory-index',
        'dataset_sha256': store.dataset_sha256,
        'source_corpus_manifest_sha256': store.source_corpus_manifest_sha256,
        'backend': backend.metadata, 'row_count': len(docs),
        'cluster_row_count': len(cluster_ids), 'dimension': int(vectors.shape[1]),
        'clustering_inputs': 'atomic-only; topic/group rows excluded',
        'retrieval_policy': 'legacy-MemorySearch-dense-lexical-RRF-k60',
        'files': {name: digest((dest / name).read_bytes()) for name in INDEX_FILES},
        'elapsed_seconds': round(time.monotonic() - start, 6),
        'batch_metrics': backend.batch_metrics[metric_start:],
    }
    (dest / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return receipt


class ComparisonMemorySearch(MemorySearch):
    """Use unchanged legacy ranking, with separate model/task-aware query vectors."""

    def __init__(self, store, index_path, expected_index_sha256, backend):
        try:
            path = Path(index_path)
            raw = (path / 'receipt.json').read_bytes()
            if digest(raw) != expected_index_sha256:
                raise ValueError('receipt mismatch')
            receipt = json.loads(raw)
            backend.verify_model()
            files = {name: (path / name).read_bytes() for name in INDEX_FILES}
            if (receipt['version'] != 1 or receipt['kind'] != 'fourway-comparison-memory-index'
                    or receipt['dataset_sha256'] != store.dataset_sha256
                    or receipt['source_corpus_manifest_sha256'] != store.source_corpus_manifest_sha256
                    or receipt['backend'] != backend.metadata
                    or receipt['dimension'] != backend.metadata['dimension']
                    or receipt['clustering_inputs'] != 'atomic-only; topic/group rows excluded'
                    or receipt['retrieval_policy'] != 'legacy-MemorySearch-dense-lexical-RRF-k60'
                    or receipt['files'] != {name: digest(content) for name, content in files.items()}):
                raise ValueError('pin mismatch')
            docs = [json.loads(line) for line in files['documents.jsonl'].splitlines()]
            cluster_ids = json.loads(files['cluster_ids.json'])
            if docs != _documents(store) or len(docs) != receipt['row_count']:
                raise ValueError('documents mismatch')
            if cluster_ids != _atomic_ids(store, docs) or len(cluster_ids) != receipt['cluster_row_count']:
                raise ValueError('atomic clustering documents mismatch')
            vectors = check_vectors(np.load(io.BytesIO(files['vectors.npy']), allow_pickle=False), len(docs), receipt['dimension'])
            clusters = check_vectors(np.load(io.BytesIO(files['cluster_vectors.npy']), allow_pickle=False), len(cluster_ids), receipt['dimension'])
            self._vectors = np.frombuffer(vectors.tobytes(), dtype=vectors.dtype).reshape(vectors.shape)
            self._cluster_vectors = np.frombuffer(clusters.tobytes(), dtype=clusters.dtype).reshape(clusters.shape)
            self._cluster_ids = tuple(cluster_ids)
            self._docs = tuple((doc['id'], doc['text']) for doc in docs)
            self._lexical_docs = tuple({'id': doc['id'], 'text': doc['text'] + '\n' + '\n'.join(e.get('quote', '') for e in store.get(doc['id'])['evidence'])} for doc in docs)
            self._receipt = receipt
            self.index_sha256 = expected_index_sha256
            self.store = store
            self.backend = backend
            self._model_path = backend.model_path
            self._model_hash = backend.metadata['model_tree_sha256']
            self.embedder = self.query_vector
            self.encoder = backend.encode_queries
        except (OSError, KeyError, TypeError, ValueError, UnicodeError) as exc:
            raise ValueError('invalid comparison memory index') from exc

    @property
    def cluster_ids(self):
        return self._cluster_ids

    @property
    def cluster_vectors(self):
        return self._cluster_vectors

    @property
    def manifest(self):
        return copy.deepcopy(self._receipt)

    @property
    def receipt(self):
        return self.manifest

    def query_vector(self, query):
        return self.backend.encode_queries([query])[0]
