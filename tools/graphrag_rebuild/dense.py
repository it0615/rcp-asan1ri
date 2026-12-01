"""A local, version-pinned embedding index for the research comparison."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from tools.persona_chat.public_semantic import LlamaCppEmbedding

from .retrieval import ResearchGuide


KINDS = {"audio", "book", "web", "web_capture", "public_catalog"}


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class DenseIndex:
    def __init__(self, path, encoder, *, db):
        self.encoder = encoder
        with np.load(path, allow_pickle=False) as data:
            self.ids = data["ids"].tolist()
            self.vectors = data["vectors"]
            self.receipt = json.loads(data["receipt"].item())
        if (self.receipt["db_sha256"] != _file_sha(db) or self.receipt["profile"] != encoder.profile
                or len(set(self.ids)) != len(self.ids) or not all(isinstance(i, str) for i in self.ids)
                or self.vectors.shape != (len(self.ids), encoder.dimension)
                or not np.isfinite(self.vectors).all()):
            raise ValueError("embedding index does not match the candidate corpus or model")

    def search(self, text, *, limit):
        vector = self.encoder.encode_query(text)
        scores = self.vectors @ vector
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > .20]


def load_dense_index(path, port, db):
    return DenseIndex(path, LlamaCppEmbedding(port, timeout=30), db=db)


def build_dense_index(db, output, port):
    output = Path(output)
    encoder = LlamaCppEmbedding(port, timeout=45)
    db_sha = _file_sha(db)
    with ResearchGuide(db, use_graph=False) as guide:
        rows = sorted((r.id, (r.title + "\n" + r.search_text)[:1050])
                      for r in guide.evidence.values()
                      if r.kind in KINDS and r.text and (r.kind != "audio" or r.role == "resident"))
    texts = [text for _, text in rows]
    vectors = []
    for start in range(0, len(texts), 128):
        vectors.append(encoder.encode_documents(texts[start:start + 128]))
        print(f"embedded {min(start + 128, len(texts))}/{len(texts)}", flush=True)
    if db_sha != _file_sha(db):
        raise ValueError("candidate changed during indexing")
    receipt = {"db_sha256": db_sha, "profile": encoder.profile, "rows": len(rows),
               "texts_sha256": sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()}
    with output.open("xb") as stream:
        np.savez_compressed(stream, ids=np.asarray([ident for ident, _ in rows]),
                            vectors=np.concatenate(vectors), receipt=json.dumps(receipt, sort_keys=True))
    output.chmod(0o600)
    return receipt
