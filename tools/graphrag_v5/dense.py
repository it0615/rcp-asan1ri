"""Encode interview scenes once and bind the vectors to the actual scene database."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from tools.graphrag_rebuild.dense import DenseIndex, _file_sha
from tools.persona_chat.public_semantic import LlamaCppEmbedding


def scene_search_text(scene):
    if scene.question_text:
        return f"진행자 질문 후보: {scene.question_text}\n주민 발화: {scene.text}"
    return scene.text


def _projection(scenes):
    return sorted((s.id, scene_search_text(s)) for s in scenes.scenes.values())


def _digest(rows):
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def load_scene_dense(path, scenes_db, scenes, port, *, encoder=None):
    encoder = encoder or LlamaCppEmbedding(port, timeout=45)
    index = DenseIndex(path, encoder, db=scenes_db)
    rows = _projection(scenes)
    if (index.ids != [i for i, _ in rows] or index.receipt.get("texts_sha256") != _digest(rows)
            or not np.allclose(np.linalg.norm(index.vectors, axis=1), 1, atol=1e-3)):
        raise ValueError("Scene index and interview scene texts do not match.")
    return index


def build_scene_dense(scenes_db, scenes, output, port, *, encoder=None):
    encoder = encoder or LlamaCppEmbedding(port, timeout=45)
    output = Path(output)
    if output.exists():
        return load_scene_dense(output, scenes_db, scenes, port, encoder=encoder).receipt
    rows = _projection(scenes)
    if not rows:
        raise ValueError("No interview scenes to index.")
    db_digest = _file_sha(scenes_db)
    vectors = []
    for start in range(0, len(rows), 64):
        texts = [s for _, s in rows[start:start + 64]]
        vectors.append(encoder.encode_documents(texts))
    vectors = np.concatenate(vectors)
    if (vectors.shape != (len(rows), encoder.dimension) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)
            or db_digest != _file_sha(scenes_db)):
        raise ValueError("Invalid scene embeddings or changed source.")
    receipt = {"db_sha256": db_digest, "profile": encoder.profile, "rows": len(rows), "texts_sha256": _digest(rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        with staging.open("wb") as file:
            np.savez_compressed(file, ids=np.asarray([i for i, _ in rows]), vectors=vectors,
                                receipt=json.dumps(receipt, sort_keys=True))
        try:
            os.link(staging, output)
        except FileExistsError:
            return load_scene_dense(output, scenes_db, scenes, port, encoder=encoder).receipt
    finally:
        staging.unlink(missing_ok=True)
    return receipt
