"""Persist the pinned Qwen3 passage vectors in an isolated loopback Qdrant collection."""

from contextlib import closing
from hashlib import sha256
import argparse
import http.client
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .retrieval_index import OUT, digest, json_text, ro

PORT = 19976
RECEIPT = "qdrant-receipt.json"
VERSION = 1


class QdrantError(RuntimeError):
    pass


class LoopbackQdrant:
    def __init__(self, port=PORT):
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("Invalid loopback Qdrant port")
        self.port = port

    def request(self, method, path, body=None, *, allowed=(200,)):
        # http.client connects directly to the loopback interface without proxies or redirects.
        client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() if body is not None else None
            client.request(method, path, body=encoded, headers={"Content-Type": "application/json"})
            response = client.getresponse()
            raw = response.read()
            if response.status not in allowed:
                details = raw.decode(errors="replace")[:180]
                raise QdrantError(f"Local Qdrant {method} {path}: {response.status} {details}")
            if path == "/healthz":
                return response.status, raw
            return response.status, json.loads(raw) if raw else {}
        except (OSError, http.client.HTTPException) as exc:
            raise QdrantError(f"Local Qdrant on 127.0.0.1:{self.port} is unavailable") from exc
        finally:
            client.close()


def identity(index_dir):
    manifest = json.loads((Path(index_dir) / "retrieval-receipt.json").read_bytes())
    key = sha256(json_text([VERSION, manifest["encoder"], manifest["files"], manifest["passages"]]).encode()).hexdigest()
    return manifest, key, "asan_ontology_v1_" + key[:24]


def _check_collection(client, collection, dimension):
    status, obj = client.request("GET", "/collections/" + collection, allowed=(200, 404))
    if status == 404:
        return False
    params = obj["result"]["config"]["params"]["vectors"]
    if params.get("size") != dimension or params.get("distance") != "Dot":
        raise QdrantError("Collection vector configuration differs from its immutable source")
    return True


def ensure_available(index_dir=OUT, port=PORT):
    folder = Path(index_dir)
    manifest, key, coll = identity(folder)
    if not (folder / RECEIPT).is_file():
        raise QdrantError("Run python -m tools.asan_ontology.qdrant_index to populate the local passage collection")
    receipt = json.loads((folder / RECEIPT).read_bytes())
    client = LoopbackQdrant(port)
    client.request("GET", "/healthz")
    if not _check_collection(client, coll, manifest["dimension"]):
        raise QdrantError("Pinned passage collection is missing; rerun the local Qdrant index builder")
    _, count = client.request("POST", f"/collections/{coll}/points/count", {"exact": True})
    if (receipt.get("fingerprint") != key or receipt.get("collection") != coll
            or receipt.get("points") != manifest["passages"] or count["result"]["count"] != manifest["passages"]):
        raise QdrantError("Pin or exact count differs from the published local search receipt")
    return receipt


def _rows(db, vector_hashes, fingerprint):
    sql = """SELECT p.pid,p.rid,p.start,p.end,p.vector_row,r.revision,r.source,r.kind,r.role,r.status,r.layer,r.policy,
                    json_extract(r.locator,'$.speaker_id') AS speaker,
                    json_extract(r.locator,'$.external_speaker_id') AS unknown_speaker
             FROM passage p JOIN record r ON r.id=p.rid ORDER BY p.pid"""
    for row in db.execute(sql):
        d = {"evidence_id": row["rid"], "source_id": row["source"], "revision_id": row["revision"],
             "source_kind": row["kind"], "role": row["role"], "speaker_id": row["speaker"] or row["unknown_speaker"],
             "status": row["status"], "text_layer": row["layer"], "citation_status": row["policy"],
             "start": row["start"], "end": row["end"], "vector_row": row["vector_row"],
             "vector_sha256": vector_hashes[row["vector_row"]], "fingerprint": fingerprint}
        yield row["pid"], d


def _scroll(client, path, expected, *, require_all=False):
    offset = None
    seen = set()
    while True:
        options = {"limit": 512, "with_payload": True, "with_vector": False}
        if offset is not None:
            options["offset"] = offset
        _, body = client.request("POST", path + "/scroll", options)
        page = body["result"]
        for point in page["points"]:
            pid = point["id"]
            if pid not in expected or point.get("payload") != expected[pid] or pid in seen:
                raise QdrantError("Unexpected or conflicting point in digest-named collection; no overwrite performed")
            seen.add(pid)
        offset = page["next_page_offset"]
        if offset is None:
            break
    if require_all and len(seen) != len(expected):
        raise QdrantError("Incomplete Qdrant passage collection after upload")
    return seen


def build(index_dir=OUT, port=PORT):
    folder = Path(index_dir)
    manifest, key, coll = identity(folder)
    if any(digest(folder / name) != pin for name, pin in manifest["files"].items()):
        raise ValueError("Local passage files differ from the source receipt")
    client = LoopbackQdrant(port)
    client.request("GET", "/healthz")
    _, server = client.request("GET", "/")
    if not _check_collection(client, coll, manifest["dimension"]):
        client.request("PUT", "/collections/" + coll, {
            "vectors": {"size": manifest["dimension"], "distance": "Dot", "on_disk": True},
            "optimizers_config": {"indexing_threshold": 0},
        }, allowed=(200, 409))
        if not _check_collection(client, coll, manifest["dimension"]):
            raise QdrantError("Failed to create the isolated local collection")
    points = f"/collections/{coll}/points"
    matrix = np.load(folder / "retrieval-vectors.npy", allow_pickle=False, mmap_mode="r")
    vector_hashes = [sha256(row.tobytes()).hexdigest() for row in matrix]
    with closing(ro(folder / "retrieval.sqlite3")) as db:
        expected = dict(_rows(db, vector_hashes, key))
    seen = _scroll(client, points, expected)
    missing = sorted(expected.keys() - seen)
    print(f"{coll}: {len(seen)} exact existing points, {len(missing)} missing", flush=True)
    for start in range(0, len(missing), 128):
        ids = missing[start:start + 128]
        batch = [{"id": pid, "vector": matrix[expected[pid]["vector_row"]].tolist(), "payload": expected[pid]}
                 for pid in ids]
        _, applied = client.request("PUT", points + "?wait=true", {"points": batch})
        if applied["result"].get("status") != "completed":
            raise QdrantError("Qdrant did not confirm the batch")
        if start % 2048 == 0:
            print(f"Qdrant persisted {len(seen)+start+len(ids)}/{len(expected)}", flush=True)
    _scroll(client, points, expected, require_all=True)
    _, count = client.request("POST", points + "/count", {"exact": True})
    if count["result"]["count"] != len(expected):
        raise QdrantError("Qdrant exact count differs from source count")
    representatives = sorted(set(np.linspace(1, len(expected), 17, dtype=int).tolist()))
    _, sampled = client.request("POST", points, {"ids": representatives, "with_vector": True, "with_payload": True})
    sampled_ids = set()
    for point in sampled["result"]:
        pid, vector = point["id"], np.asarray(point["vector"], dtype=np.float32)
        if (point["payload"] != expected[pid] or vector.shape != (manifest["dimension"],)
                or not np.array_equal(vector, matrix[expected[pid]["vector_row"]].astype(np.float32))):
            raise QdrantError("Returned Qdrant vector does not equal the pinned local embedding")
        sampled_ids.add(pid)
    if sampled_ids != set(representatives):
        raise QdrantError("Qdrant failed to return every verification vector")
    checksum = sha256()
    for item in expected.items():
        checksum.update((json_text(item) + "\n").encode())
    receipt = {"version": VERSION, "collection": coll, "fingerprint": key,
               "points": len(expected), "payloads_checked": len(expected),
               "payload_manifest_sha256": checksum.hexdigest(), "vector_samples_checked": len(representatives),
               "distance": "Dot", "query": "exact", "server_version": server.get("version"), "loopback_port": port}
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as stream:
        stream.write(json_text(receipt) + "\n")
        name = stream.name
    os.replace(name, folder / RECEIPT)
    return ensure_available(folder, port)


class PassageCollection:
    def __init__(self, folder, port):
        self.receipt = ensure_available(folder, port)
        self.client = LoopbackQdrant(port)
        self.collection = self.receipt["collection"]

    def query(self, vector, limit):
        # Qdrant returns one independently attributable point per source interval, including identical vectors.
        _, obj = self.client.request("POST", f"/collections/{self.collection}/points/query", {
            "query": vector.tolist(), "limit": limit, "params": {"exact": True},
            "with_payload": ["evidence_id", "revision_id", "role", "start", "end", "vector_row", "fingerprint"],
            "with_vector": False,
        })
        return sorted(obj["result"]["points"], key=lambda r: (-r["score"], r["id"]))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--index-dir", type=Path, default=OUT)
    args.add_argument("--port", type=int, default=PORT)
    opts = args.parse_args()
    print(json_text(build(opts.index_dir, opts.port)))
