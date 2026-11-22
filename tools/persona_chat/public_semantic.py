"""Dense retrieval alongside the public guide's approved lexical and graph candidates."""

from hashlib import sha256
import http.client
import json
from pathlib import Path
import re
import urllib.error
import urllib.request
from zipfile import BadZipFile

import numpy as np

from .llama_cpp_generation import REQUEST_DISCONNECTED, RequestDisconnected, _loopback_transport
from .openai_generation import _unique


MODEL_ALIAS = 'qwen3-embedding-0.6b-q8-0'
MODEL_REVISION = '370f27d7550e0def9b39c1f16d3fbaa13aa67728'
MODEL_SHA256 = '06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439'
QUERY_PREFIX = ('Instruct: Given a search query, retrieve passages that provide evidence to answer it.\n'
                'Query: ')
_MAX_BATCH = 8
_MAX_DOCUMENTS = 12000
_MAX_INDEX_BYTES = 64 * 1024 * 1024
_MIN_SIMILARITY = 0.25


def public_documents(catalog, archive=None):
    """Take rows from the already validated public read models."""
    return [*catalog.documents, *(archive.records.values() if archive else ())]


def _document_text(row):
    fields = [row.get('title'), row.get('place'), *row.get('places', ()),
              *row.get('topics', ()), row['text']]
    return '\n'.join(dict.fromkeys(value for value in fields if value))


def _projection(documents):
    rows = sorted(documents, key=lambda row: row['id'])
    ids = [row['id'] for row in rows]
    if not 1 <= len(ids) <= _MAX_DOCUMENTS or len(set(ids)) != len(ids) or any(
            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', ident) for ident in ids):
        raise ValueError('invalid public semantic projection identifiers')
    texts = [_document_text(row) for row in rows]
    payload = json.dumps(list(zip(ids, texts)), ensure_ascii=False, separators=(',', ':')).encode()
    return rows, ids, texts, sha256(payload).hexdigest()


def _normalized(vectors, rows, dimension):
    array = np.asarray(vectors, dtype=np.float32)
    if array.shape != (rows, dimension) or not np.isfinite(array).all():
        raise ValueError('invalid embedding dimensions or values')
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-6).any():
        raise ValueError('invalid embedding norm')
    return array / norms


class LlamaCppEmbedding:
    """Run query embeddings on the local, separately pinned llama-server."""

    dimension = 1024
    profile = 'llama-cpp-qwen3-last-l2:' + MODEL_SHA256

    def __init__(self, port, *, timeout=3, transport=None):
        if type(port) is not int or not 1 <= port <= 65535 or not 0 < timeout <= 45:
            raise ValueError('invalid local embedding endpoint')
        self.port = port
        self.timeout = timeout
        self.transport = transport or _loopback_transport

    def _vectors(self, texts):
        disconnected = REQUEST_DISCONNECTED.get()
        if disconnected is not None and disconnected.is_set():
            raise RequestDisconnected()
        data = json.dumps({'model': MODEL_ALIAS, 'input': texts}, ensure_ascii=False).encode()
        if not 1 <= len(texts) <= _MAX_BATCH or len(data) > 64000:
            raise ValueError('embedding input exceeds batch bounds')
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/embeddings', data=data,
                                         headers={'Content-Type': 'application/json'}, method='POST')
        try:
            with self.transport(request, self.timeout) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError('oversized embedding response')
            body = json.loads(raw, object_pairs_hook=_unique)
            rows = body['data']
            if body['model'] != MODEL_ALIAS or not isinstance(rows, list) or len(rows) != len(texts):
                raise ValueError('invalid embedding response')
            indices = [row['index'] for row in rows]
            if any(type(ident) is not int for ident in indices) or sorted(indices) != list(range(len(texts))):
                raise ValueError('invalid embedding positions')
            return _normalized([row['embedding'] for row in sorted(rows, key=lambda row: row['index'])],
                               len(texts), self.dimension)
        except urllib.error.HTTPError as exc:
            exc.close()
            raise ValueError('local embedding unavailable') from None
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            raise ValueError('local embedding unavailable') from None

    def encode_documents(self, texts):
        return np.concatenate([self._vectors(texts[start:start + _MAX_BATCH])
                               for start in range(0, len(texts), _MAX_BATCH)])

    def encode_query(self, question):
        return self._vectors([QUERY_PREFIX + question])[0]


class PublicSemanticIndex:
    """Only rank eligible IDs; final claims still require normal evidence checks."""

    def __init__(self, rows, ids, vectors, encoder):
        self._positions = {ident: i for i, ident in enumerate(ids)}
        self._excerpts = {row['id']: row['text'] for row in rows}
        self._vectors = vectors
        self._vectors.setflags(write=False)
        self._encoder = encoder

    @property
    def row_count(self):
        return len(self._positions)

    @classmethod
    def build(cls, path, documents, encoder):
        _, ids, texts, digest = _projection(documents)
        vectors = _normalized(encoder.encode_documents(texts), len(ids), encoder.dimension)
        with Path(path).open('xb') as target:
            np.savez_compressed(target, profile=encoder.profile, digest=digest, ids=ids, vectors=vectors)

    @classmethod
    def load(cls, path, documents, encoder):
        rows, ids, _, digest = _projection(documents)
        source = Path(path)
        try:
            if source.stat().st_size > _MAX_INDEX_BYTES:
                raise ValueError('oversized index')
            with np.load(source, allow_pickle=False) as index:
                if (set(index.files) != {'profile', 'digest', 'ids', 'vectors'}
                        or index['profile'].item() != encoder.profile or index['digest'].item() != digest
                        or index['ids'].tolist() != ids):
                    raise ValueError('index does not match projection')
                vectors = _normalized(index['vectors'], len(ids), encoder.dimension)
        except (BadZipFile, EOFError, OSError, ValueError, TypeError, KeyError, OverflowError):
            raise ValueError('public semantic index does not match its approved projection') from None
        return cls(rows, ids, vectors, encoder)

    def fuse(self, query, eligible_documents, lexical_rows, *, limit):
        """Retain leading lexical evidence and add distinct semantic candidates."""
        if limit <= 0:
            return []
        eligible = {row['id']: row for row in eligible_documents
                    if self._excerpts.get(row['id']) == row['text']}
        lexical = list(dict.fromkeys(row['id'] for row in lexical_rows if row['id'] in eligible))
        if not eligible or not query.strip() or len(query) > 1200 or len(lexical) >= limit == 1:
            return [eligible[ident] for ident in lexical[:limit]]
        try:
            vector = _normalized([self._encoder.encode_query(query)], 1, self._encoder.dimension)[0]
        except (OSError, http.client.HTTPException, ValueError):
            return [eligible[ident] for ident in lexical[:limit]]

        indices = [self._positions[ident] for ident in eligible]
        scores = self._vectors[indices] @ vector
        ranked = sorted(zip(eligible, scores), key=lambda item: (-item[1], item[0]))
        dense = [ident for ident, score in ranked[:8] if score >= _MIN_SIMILARITY]
        # Early lexical rows retain source-precise names and quantities. Dense evidence
        # gets two positions before the remaining exact-text candidates are appended.
        pinned_count = min(2, max(1, limit - 1))
        pinned = lexical[:pinned_count]
        order = pinned + [ident for ident in dense if ident not in pinned][:2]
        order += lexical[pinned_count:] + dense
        return [eligible[ident] for ident in list(dict.fromkeys(order))[:limit]]


def main():
    import argparse

    from .public_archive import ResidentArchive
    from .public_guide import PublicCatalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--resident-archive', type=Path)
    parser.add_argument('--port', type=int, default=8818)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalog = PublicCatalog(args.catalog)
    archive = ResidentArchive(args.resident_archive) if args.resident_archive else None
    documents = public_documents(catalog, archive)
    PublicSemanticIndex.build(args.output, documents, LlamaCppEmbedding(args.port, timeout=30))
    print(json.dumps({'rows': len(documents), 'bytes': args.output.stat().st_size}))


if __name__ == '__main__':
    main()
