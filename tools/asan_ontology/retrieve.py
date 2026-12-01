"""Local hybrid retrieval. A returned interval always belongs to one source and one role."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re

import numpy as np

from tools.graphrag_rebuild.dense import DenseIndex
from tools.graphrag_v5.__main__ import DOCUMENT_INDEX
from tools.persona_chat.public_semantic import LlamaCppEmbedding
from .qdrant_index import PORT, PassageCollection, QdrantError
from .retrieval_index import ACCESSIONS, FORMAT, LEDGER, OUT, SCENE_INDEX, SCENES, digest, ro, split_tokens


_RELATIONAL = re.compile(r"관계|연결|대조|비교|같은\s*(사람|장면|화자|쪽)|직전|직후|이어[서지]|전후|누가\s*(대답|질문)")
_ORAL = re.compile(r"어르신|주민.{0,9}(말[씀했한]|기억|회상|증언|들려)|인터뷰.{0,9}(말|기억|생활)|구술|녹취|화자|누가\s*말")
_DOCUMENT = re.compile(r"몇\s*쪽|책자|책[의에속]|기록집|원고|지면|문헌|문서|기사|공고|출판|시집|수필|장부")
_TEMPLATE = re.compile(r"질문지|동의서|설문지|양식")
_EDITOR = re.compile(r"편집|원고|캡션|작업\s*기록|검수\s*(과정|현황)")
_PHOTO = re.compile(r"사진|촬영|캡션")
_AUDIT_SOURCE = re.compile(r"ASR|OCR\s*(후보|엔진|결과)|자동\s*전사|외부\s*전사|화자\s*미확인|진행자.{0,8}질문|면담자.{0,8}질문", re.I)


def _unique(values):
    return list(dict.fromkeys(values))


def _history_text(history):
    questions = []
    for turn in history or ():
        if isinstance(turn, str):
            questions.append(turn)
        elif isinstance(turn, dict) and turn.get("role") == "user":
            questions.append(str(turn.get("content", "")))
        elif isinstance(turn, dict) and "question" in turn:
            questions.append(str(turn["question"]))
    return [s.strip()[:330] for s in questions[-2:] if s.strip()]


def _medium_factor(policy, kind, question):
    if policy == "context_only":
        return .99 if _AUDIT_SOURCE.search(question) else .41
    if policy == "instrument_only":
        return 1.55 if _TEMPLATE.search(question) else .50
    if policy == "editorial_only":
        return 1.28 if _EDITOR.search(question) else .61
    if policy == "caption_only":
        return 1.35 if _PHOTO.search(question) else .66
    if _ORAL.search(question) and not _DOCUMENT.search(question):
        return 1.55 if policy == "reviewed_resident" else .83
    if _DOCUMENT.search(question):
        return 1.16 if kind in {"book", "web", "web_capture", "public_catalog"} else .90
    return 1.0


def _top(array, limit):
    if not len(array):
        return []
    pick = np.argpartition(-array, min(len(array), limit) - 1)[:limit]
    return sorted(pick, key=lambda i: (-float(array[i]), int(i)))


class Retriever:
    def __init__(self, graph_path=None, embedding_port=19974, *, index_dir=OUT, ledger_path=LEDGER,
                 document_index=DOCUMENT_INDEX, scenes_db=SCENES, scene_index=SCENE_INDEX, accessions=ACCESSIONS,
                 dense_backend="qdrant", qdrant_port=PORT):
        from .build import open_ontology
        self.db = open_ontology(graph_path)
        self.ledger = ro(ledger_path)
        self.index = None
        try:
            self._load(index_dir, ledger_path, document_index, scenes_db, scene_index, accessions, embedding_port)
            if dense_backend not in {"qdrant", "numpy"}:
                raise ValueError("Select qdrant or numpy as the dense backend")
            self.dense_backend = dense_backend
            self.collection = PassageCollection(index_dir, qdrant_port) if dense_backend == "qdrant" else None
        except BaseException:
            self.close()
            raise

    def _load(self, folder, ledger_path, document_index, scenes_db, scene_index, accessions, port):
        folder = Path(folder)
        manifest = json.loads((folder / "retrieval-receipt.json").read_bytes())
        self.encoder = LlamaCppEmbedding(port, timeout=45)
        if (manifest["version"] != FORMAT or manifest["encoder"] != self.encoder.profile
                or manifest["ledger_sha256"] != digest(ledger_path) or manifest["accessions_sha256"] != digest(accessions)
                or any(digest(folder / n) != pin for n, pin in manifest["files"].items())):
            raise ValueError("Source search index does not match its corpus or encoder")
        graph_pins = dict(self.db.execute("SELECT name,sha256 FROM input_file"))
        if (graph_pins.get("ledger") != manifest["ledger_sha256"]
                or graph_pins.get("accessions") != manifest["accessions_sha256"]
                or graph_pins.get("scenes") != digest(scenes_db)):
            raise ValueError("Ontology graph and retrieval corpus differ")
        for path, seal_name in ((document_index, "baseline.sha256.json"), (scene_index, "candidate.sha256.json")):
            pins = json.loads((SCENES.parent / seal_name).read_bytes())
            pins = pins.get("files", pins)
            matches = [value for name, value in pins.items() if name.endswith("/" + Path(path).name)]
            if matches != [digest(path)]:
                raise ValueError("Official embedding index differs from its archived SHA-256")
        self.manifest = manifest
        self.index = ro(folder / "retrieval.sqlite3")
        self.matrix = np.load(folder / "retrieval-vectors.npy", allow_pickle=False).astype(np.float32)
        if self.matrix.shape != (manifest["unique_dense_vectors"], self.encoder.dimension):
            raise ValueError("Unexpected corpus embedding dimensions")
        self.docs = DenseIndex(document_index, self.encoder, db=ledger_path)
        self.scenes = DenseIndex(scene_index, self.encoder, db=scenes_db)
        with closing(ro(scenes_db)) as scenes:
            metadata = scenes.execute("SELECT value FROM metadata WHERE key='ledger_sha256'").fetchone()
            if not metadata or metadata[0] != manifest["ledger_sha256"]:
                raise ValueError("Oral scene index is on a different ledger")
            self.members = defaultdict(list)
            for scene, eid in scenes.execute("SELECT scene_id,evidence_id FROM member ORDER BY scene_id,position"):
                self.members[scene].append(eid)
        self.metadata = {r[0]: tuple(r[1:]) for r in self.index.execute(
            "SELECT id,kind,policy,source,title,parent_id FROM record")}
        self.identities = {r[0]: (r[1], r[2]) for r in self.index.execute("SELECT id,revision,role FROM record")}
        self.by_id = defaultdict(list)
        self.pids = [None]
        vi = []
        for pid, rid, start, end, vector in self.index.execute("SELECT * FROM passage ORDER BY pid"):
            if pid != len(self.pids):
                raise ValueError("Unexpected passage identifier")
            self.pids.append((rid, start, end, vector))
            self.by_id[rid].append(pid)
            vi.append(vector)
        self.vector_ix = np.asarray(vi, dtype=np.int32)
        self.accessions = {("accession:" + p["id"]): p["text"]
                           for r in json.loads(Path(accessions).read_bytes())["records"] for p in r.get("passages", ())}
        self.revision_details = {}
        for revision, encoded in self.ledger.execute("SELECT id,metadata_json FROM source_revision"):
            meta = json.loads(encoded)
            self.revision_details[revision] = {
                k: meta[k] for k in ("publisher", "published_at", "modified_at", "fetched_at", "verified_on",
                                     "recording_date", "final_url", "url") if meta.get(k)
            }

    def close(self):
        for db in (self.db, self.ledger, self.index):
            if db is not None:
                db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def writer_packet(self, rows):
        from .episode import expand_episodes
        return expand_episodes(self, rows)

    def _source_text(self, rid, layer):
        if layer == "accession_passage":
            return self.accessions.get(rid)
        if layer == "context_transcript":
            stmt = "SELECT text FROM context_transcript WHERE segment_id=?"
        elif layer == "context_interviewer_turn":
            stmt = "SELECT text FROM context_interviewer_turn WHERE turn_id=?"
        else:
            stmt = "SELECT text FROM evidence_span WHERE id=?"
        row = self.ledger.execute(stmt, (rid,)).fetchone()
        return row[0] if row else None

    def resolve(self, evidence_id, start, end):
        row = self.index.execute("SELECT * FROM record WHERE id=?", (evidence_id,)).fetchone()
        if row is None:
            raise ValueError("Evidence is unavailable")
        text = self._source_text(evidence_id, row["layer"])
        if (text != row["text"] or not all(isinstance(n, int) and not isinstance(n, bool) for n in (start, end))
                or not 0 <= start < end <= len(text)):
            raise ValueError("Evidence interval does not match the pinned text layer")
        loc = json.loads(row["locator"])
        speaker = loc.get("speaker_id") or loc.get("external_speaker_id") or None
        start_unit = loc.get("start_sample", loc.get("start_hint_sample", loc.get("start")))
        end_unit = loc.get("end_sample", loc.get("end_hint_sample", loc.get("end")))
        position = loc.get("text_position", {})
        if start_unit is None and isinstance(position, dict):
            start_unit, end_unit = position.get("start"), position.get("end")
        # Snapshot positions are character selectors. Audio time/sample positions
        # apply to the entire recorded segment, even when quoting part of its text.
        snapshot_offsets = None
        if (row["kind"] in {"web", "web_capture"} and isinstance(start_unit, int)
                and end_unit == start_unit + len(text)):
            snapshot_offsets = [start_unit + start, start_unit + end]
        return {"id": evidence_id, "evidence_id": evidence_id, "source_id": row["source"],
                "revision_id": row["revision"], "source_revision": row["revision"], "source_kind": row["kind"],
                "kind": row["kind"], "family": row["kind"], "role": row["role"], "status": row["status"],
                "speaker": speaker, "speaker_id": speaker, "person_id": loc.get("person_id"), "text": text[start:end],
                "start": start, "end": end, "span_start": start, "span_end": end,
                "offset_in_evidence": [start, end], "offset_unit": "unicode_codepoint",
                "offset_in_text_snapshot": snapshot_offsets,
                "unit_start": start_unit, "unit_end": end_unit, "locator": loc, "title": row["title"],
                "uri": row["uri"], "source_metadata": self.revision_details.get(row["revision"], {}),
                "text_layer": row["layer"], "parent_evidence_id": row["parent_id"],
                "citation_status": row["policy"], "channels": [], "score": 0.0}

    def _lexical(self, query, limit):
        words, grams = split_tokens(query)
        terms = _unique(words.split())[:24]
        grams = _unique(grams.split())[:38]
        pieces = [f'{{words title}} : "{term}"' for term in terms] + [f'grams : "{g}"' for g in grams]
        if not pieces:
            return []
        return [r[0] for r in self.index.execute(
            "SELECT rowid FROM lookup WHERE lookup MATCH ? ORDER BY bm25(lookup,3.6,0.8,0.8),rowid LIMIT ?",
            (" OR ".join(pieces), limit))]

    def _anchors(self, history):
        anchors = []
        for turn in (history or ())[-2:]:
            if not isinstance(turn, dict):
                continue
            for item in (turn.get("citations") or turn.get("quotes") or ())[:6]:
                if not isinstance(item, dict):
                    continue
                eid = item.get("evidence_id", item.get("id"))
                bounds = item.get("offset_in_evidence") or [item.get("start"), item.get("end")]
                if not eid or not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                    continue
                try:
                    rebound = self.resolve(eid, *bounds)
                except ValueError:
                    continue
                if (item.get("revision_id", item.get("source_revision")) == rebound["revision_id"]
                        and item.get("quote", item.get("text")) == rebound["text"]):
                    anchors.append((eid, bounds))
        return anchors

    def _dense_passages(self, vector, trace):
        if self.collection is None:
            similarity = (self.matrix @ vector)[self.vector_ix]
            return [n + 1 for n in _top(similarity, 1200)], similarity, "numpy_dense_passage"
        points = self.collection.query(vector, min(1600, len(self.vector_ix)))
        similarity = np.full(len(self.vector_ix), -np.inf, dtype=np.float32)
        ordered = []
        for point in points:
            pid = point["id"]
            if not isinstance(pid, int) or not 0 < pid < len(self.pids):
                raise QdrantError("Unknown passage in the local Qdrant result")
            rid, start, end, idx = self.pids[pid]
            rev, role = self.identities[rid]
            p = point["payload"]
            if (p.get("fingerprint") != self.collection.receipt["fingerprint"]
                    or (p.get("evidence_id"), p.get("revision_id"), p.get("role"),
                        p.get("start"), p.get("end"), p.get("vector_row")) != (rid, rev, role, start, end, idx)):
                raise QdrantError("Qdrant passage payload differs from the current record")
            ordered.append(pid)
            similarity[pid - 1] = point["score"]
        trace["qdrant_hits"] = len(ordered)
        return ordered[:1200], similarity, "qdrant_dense_passage"

    def search(self, question, history=(), context=False, limit=8, *, graph=True):
        if not isinstance(question, str) or not question.strip() or len(question) > 2400:
            raise ValueError("Provide a nonempty question of up to 2400 characters")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
            raise ValueError("Retrieval limit must be between 1 and 100")
        question = question.strip()
        older = [s for s in _history_text(history) if s != question] if context else []
        anchors = self._anchors(history) if context else []
        query = question if not older else question + "\n앞선 질문: " + " / ".join(older)
        trace = {"query": question, "search_text": query, "context": bool(context), "history_questions": older,
                 "verified_anchor_ids": [a for a, _ in anchors], "channels": [], "graph_requested": bool(graph),
                 "graph_expanded": False, "graph_edges": [], "lexical_records": self.manifest["lexical_records"],
                 "dense_passages": self.manifest["passages"], "official_source_vectors": len(self.docs.ids),
                 "official_oral_scene_vectors": len(self.scenes.ids)}
        trace["dense_backend"] = self.dense_backend
        if self.collection is not None:
            trace.update(qdrant_collection=self.collection.collection, qdrant_fingerprint=self.collection.receipt["fingerprint"],
                         qdrant_hits=0)
        scores = Counter()
        channels = defaultdict(list)
        passage_ranks = defaultdict(float)

        def vote(ranking, name, weight, passage=False):
            seen = set()
            for entry in ranking:
                rid = self.pids[entry][0] if passage else entry
                if rid not in self.by_id:
                    continue
                if passage:
                    passage_ranks[entry] += weight / (18 + len(seen))
                if rid in seen:
                    continue
                if len(seen) >= 128:
                    break
                scores[rid] += weight / (18 + len(seen))
                seen.add(rid)
                channels[rid].append(name)
            if seen:
                trace["channels"].append(name)

        vote(self._lexical(query, 800), "lexical", 1.6, True)
        if older:
            vote(self._lexical(question, 450), "current_lexical", .35, True)
        try:
            vec = self.encoder.encode_query(query)
        except (ValueError, OSError):
            similarity = np.zeros(len(self.vector_ix), dtype=np.float32)
            trace["dense_error"] = "local_embedding_unavailable"
        else:
            dense_passages, similarity, channel = self._dense_passages(vec, trace)
            vote(dense_passages, channel, 1.6, True)
            doc_scores = self.docs.vectors @ vec
            vote((self.docs.ids[n] for n in _top(doc_scores, 150)), "dense_source", 1.3)
            scene_scores = self.scenes.vectors @ vec
            vote((r for n in _top(scene_scores, 90) for r in self.members[self.scenes.ids[n]]),
                 "dense_oral_scene", .90 if _ORAL.search(question) else .63)
        if context and anchors:
            vote([ident for ident, bounds in anchors], "verified_history", .65)
        scores = Counter({k: v * _medium_factor(self.metadata[k][1], self.metadata[k][0], question)
                          for k, v in scores.items()})
        graph_edges = defaultdict(list)
        if graph and (context or _RELATIONAL.search(question)):
            from .build import graph_neighbors
            seeds = _unique([ident for ident, _ in anchors] + [k for k, _ in scores.most_common(4)])
            for seed in seeds[:6]:
                for edge in graph_neighbors(self.db, seed, limit=6):
                    rid = edge["evidence_id"]
                    if rid not in self.by_id or rid == seed:
                        continue
                    provenance = {"from": seed, "to": rid, "relation": edge["relation"], "via": edge["via"]}
                    graph_edges[rid].append(provenance)
                    if rid in channels and "graph" in channels[rid]:
                        continue
                    scores[rid] += min(.026, .24 * scores.get(seed, 0))
                    channels[rid].append("graph")
            trace["graph_expanded"] = bool(graph_edges)
            if graph_edges:
                trace["channels"].append("graph")

        results, texts, canonical = [], set(), set()
        for rid in sorted(scores, key=lambda k: (-scores[k], k)):
            # Rank the few intervals of a lexical/official-source hit locally if
            # that record fell outside Qdrant's corpus-wide returned intervals.
            if self.collection is not None and np.isneginf(similarity[self.by_id[rid][0]-1]):
                for p in self.by_id[rid]:
                    if np.isneginf(similarity[p-1]):
                        similarity[p-1] = self.matrix[self.pids[p][3]] @ vec
            best = max(self.by_id[rid], key=lambda p: (passage_ranks[p], similarity[p - 1], -p))
            _, a, b, _ = self.pids[best]
            row = self.resolve(rid, a, b)
            group = row["parent_evidence_id"] or rid
            fingerprint = (row["revision_id"], " ".join(row["text"].split()))
            if group in canonical or fingerprint in texts:
                continue
            texts.add(fingerprint)
            canonical.add(group)
            row.update(score=round(scores[rid], 7), channels=_unique(channels[rid]))
            if rid in graph_edges:
                row["graph_paths"] = graph_edges[rid]
                trace["graph_edges"].extend(graph_edges[rid])
            results.append(row)
            if len(results) == limit:
                break
        trace["candidate_records"] = len(scores)
        trace["returned_ids"] = [r["evidence_id"] for r in results]
        return results, trace
