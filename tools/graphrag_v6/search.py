"""Hybrid retrieval of independently attributable ledger text and oral source windows."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log1p
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from tools.graphrag_v2.retrieval import _INSTRUMENT, _supportable, _terms, _words, normalized
from tools.graphrag_v2.scope import SourceScope
from tools.graphrag_v3 import ground
from tools.graphrag_v5.__main__ import BASE, CANDIDATE, LEDGER
from tools.graphrag_v5.scenes import SceneStore
from tools.persona_chat.public_semantic import LlamaCppEmbedding

INDEX_DIR = BASE / 'v6-live/index'

# Search-only aliases for native Korean numbers used with counters. The writer
# receives the untouched question and ledger text, including their original unit.
_TENS = ("", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔")
_UNITS = ("", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉")
_NATIVE = {t+u: 10*i+j for i,t in enumerate(_TENS) for j,u in enumerate(_UNITS) if i+j}
_NATIVE["스무"] = 20
_COUNTER = re.compile(r"(?<![가-힣])("+"|".join(sorted(_NATIVE,key=len,reverse=True))+
                      r")\s*(명|분|마리|곳|장|개|번|달|살|채|대|가지|권|통|벌|잔|시간|팀|회)")


def _query_text(text):
    aliases = [str(_NATIVE[m[1]])+m[2] for m in _COUNTER.finditer(text)]
    return " ".join([text, *dict.fromkeys(aliases)])


@dataclass(frozen=True)
class Window:
    id: str
    scenes: tuple
    text: str


def _windows(catalog):
    # Search over time windows, without asserting temporal continuity of the
    # reviewed fragments. The answer can cite only individual original spans.
    speakers = defaultdict(list)
    for scene in catalog.scenes.values():
        speakers[(scene.revision_id, scene.speaker_id, scene.sample_rate)].append(scene)
    windows = []
    for (_, _, rate), scenes in sorted(speakers.items()):
        scenes.sort(key=lambda s: (s.start_sample, s.id))
        start = 0
        while start < len(scenes):
            stop = start + 1
            while stop < len(scenes) and stop - start < 22:
                if (scenes[stop].start_sample - scenes[start].start_sample > 105 * rate
                        or scenes[stop].start_sample - scenes[stop - 1].end_sample > 45 * rate):
                    break
                stop += 1
            chunk = scenes[start:stop]
            text = []
            for scene in chunk:
                if scene.question_text:
                    text.append('질문: ' + scene.question_text)
                text.append(scene.text.strip())
            ident = 'window:' + chunk[0].id.removeprefix('scene:') + ':' + chunk[-1].id.removeprefix('scene:')
            windows.append(Window(ident, tuple(s.id for s in chunk), '\n'.join(text)))
            if stop == len(scenes) or scenes[stop].start_sample - scenes[stop - 1].end_sample > 45 * rate:
                start = stop
            else:
                start += max(1, len(chunk) // 2)
    return windows


def _index_windows(catalog, encoder, folder):
    windows = _windows(catalog)
    digest = sha256(json.dumps([(w.id, w.scenes, w.text) for w in windows], ensure_ascii=False).encode()).hexdigest()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'oral-windows.npz'
    if not path.exists():
        vectors = []
        for start in range(0, len(windows), 16):
            vectors.append(encoder.encode_documents([w.text for w in windows[start:start + 16]]))
        matrix = np.concatenate(vectors)
        with NamedTemporaryFile(dir=folder, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, vectors=matrix, digest=digest, profile=encoder.profile)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as index:
        matrix = index['vectors']
        if (index['digest'].item() != digest or index['profile'].item() != encoder.profile
                or matrix.shape != (len(windows), encoder.dimension)
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-3)):
            raise ValueError('Oral window index differs from the source scenes or embedding model')
    return windows, matrix


def _fuse(lexical, semantic):
    votes = Counter()
    for ranking in (lexical, semantic):
        for i, key in enumerate(ranking[:90]):
            votes[key] += 1 / (18 + i)
    return [key for key, _ in votes.most_common()]


def _interleave(rankings):
    out = []
    for i in range(max(map(len, rankings), default=0)):
        for rank in rankings:
            if i < len(rank) and rank[i] not in out:
                out.append(rank[i])
    return out


class HybridSearch:
    def __init__(self, guide, *, index_dir=INDEX_DIR):
        self.guide = guide
        if guide.dense is None:
            raise ValueError('v6 retrieval requires the document, scene, and window embeddings')
        self.encoder = guide.dense.encoder
        self.windows, self.vectors = _index_windows(guide.catalog, self.encoder, index_dir)
        self.by_window = {w.id: w for w in self.windows}
        self.scene_windows = defaultdict(list)
        self.body = {}
        self.df = Counter()
        for w in self.windows:
            for sid in w.scenes:
                self.scene_windows[sid].append(w.id)
            body = Counter(_terms(normalized(w.text)))
            self.body[w.id] = body
            self.df.update(body.keys())
        self.mean_terms = sum(t.total() for t in self.body.values()) / max(1, len(self.body))
        self.docs = {i for i in guide.units if i not in guide.catalog.scenes}

    def _window_lex(self, query):
        terms = set(_terms(normalized(query)))
        score = {}
        for ident, body in self.body.items():
            norm = .5 + .5 * body.total() / max(1, self.mean_terms)
            score[ident] = sum(log1p((len(self.body)-self.df[t]+.5)/(self.df[t]+.5)) *
                               (1 if t.startswith('w:') else .4) * body[t]/(body[t]+norm)
                               for t in terms.intersection(body))
        return score

    def _ranks(self, questions, scope, ask_form):
        guide = self.guide
        allowed_docs = {i for i in self.docs if scope.allows(guide.units[i]) and _supportable(guide.units[i], False, ask_form)}
        allowed_oral = {w.id for w in self.windows if scope.allows(guide.units[w.scenes[0]])}
        rankings = []
        scene_scores = Counter()
        for question in questions:
            query = self.encoder.encode_query(question)
            question = _query_text(question)
            sim = guide.vectors @ query
            lexical = guide.lexical(question)
            doc_lex = sorted(allowed_docs.intersection(lexical), key=lambda i: (-lexical[i], i))
            doc_vec = [guide.vector_ids[j] for j in np.argsort(-sim, kind='stable')
                       if guide.vector_ids[j] in allowed_docs][:90]
            win_lex = self._window_lex(question)
            win_vec = self.vectors @ query
            window = _fuse(sorted((i for i in allowed_oral if win_lex[i]), key=lambda i: (-win_lex[i], i)),
                           [self.windows[j].id for j in np.argsort(-win_vec, kind='stable')
                            if self.windows[j].id in allowed_oral])
            rankings.append((_fuse(doc_lex, doc_vec), window))
            scene_lex = sorted((i for i in lexical if i in self.scene_windows), key=lambda i: (-lexical[i], i))
            scene_vec = [guide.vector_ids[j] for j in np.argsort(-sim, kind='stable')
                         if guide.vector_ids[j] in self.scene_windows]
            for rank in (scene_lex, scene_vec):
                for pos, sid in enumerate(rank[:120]):
                    scene_scores[sid] += 1/(12+pos)
        docs = _interleave([a for a, _ in rankings])
        windows = _interleave([b for _, b in rankings])
        return docs, windows, scene_scores

    def _prior(self, previous, scope, ask_form):
        prior = []
        for item in previous:
            for q in item.get('quotes', ()):
                row = self.guide.evidence.get(q.get('id'))
                pair = q.get('offset_in_evidence', ())
                if (not row or not scope.allows(row) or not _supportable(row, False, ask_form) or len(pair) != 2
                        or not all(type(p) is int for p in pair)):
                    continue
                a, b = pair
                if 0 <= a < b <= len(row.text) and row.citation(row.text[a:b], a, b) == q:
                    unit = self.guide._unit(row.id)
                    if unit in self.guide.units and unit not in prior:
                        prior.append(unit)
        return prior

    def retrieve(self, question, queries=(), *, scope=None, previous=(), context=False, medium='mixed'):
        guide = self.guide
        if isinstance(scope, dict):
            scope = SourceScope(**{k: v for k, v in scope.items() if k in ('families','titles','revisions','pdf_page')})
        scope = scope or SourceScope()
        if isinstance(queries, str):
            queries = [queries]
        questions = list(dict.fromkeys([question, *(q.strip() for q in queries if isinstance(q, str) and q.strip())]))[:4]
        ask_form = bool(_INSTRUMENT.search(question)) or "form" in scope.families
        docs, windows, scores = self._ranks(questions, scope, ask_form)
        prior = self._prior(previous, scope, ask_form)
        prior_docs = [i for i in prior if i in self.docs]
        docs = list(dict.fromkeys([*docs[:1], *prior_docs[:2], *docs]))
        local = list(dict.fromkeys(w for sid in prior for w in self.scene_windows.get(sid, ())))
        local.sort(key=lambda w: windows.index(w) if w in windows else len(windows))
        window_order = list(dict.fromkeys([*windows[:1], *local[:2], *windows]))
        retained = []
        covered = set()
        for ident in window_order:
            scene_ids = self.by_window[ident].scenes
            if covered.intersection(scene_ids) and len(covered.intersection(scene_ids)) > len(scene_ids) * .65:
                continue
            retained.append(ident)
            covered.update(scene_ids)
            if len(retained) == 4:
                break

        ranked_by_window = []
        for wid in retained:
            scene_ids = self.by_window[wid].scenes
            # Select each fact with its own local references. A short adjoining
            # fragment may complete a clause; proximity itself is never a citation.
            local_scores = [scores[s] + (.08 if s in prior else 0) for s in scene_ids]
            contextual = [score + .55 * max(local_scores[max(0,i-2):i+3])
                          for i, score in enumerate(local_scores)]
            ranked_by_window.append(sorted(scene_ids, key=lambda sid: -contextual[scene_ids.index(sid)]))
        scene_order = _interleave(ranked_by_window)
        first_docs = docs.copy()
        graph_units, edges = [], []
        if context:
            anchors = list(dict.fromkeys([*prior, *scene_order[:1], *docs[:1]]))
            for sid in anchors[:4]:
                for edge in guide._adjacent(sid):
                    other = edge['target']
                    if (other not in graph_units and other in guide.units and scope.allows(guide.units[other])
                            and guide._valid_sides(edge)):
                        edges.append(edge)
                        graph_units.append(other)
                        if len(graph_units) == 3:
                            break
                if len(graph_units) == 3:
                    break
        oral = list(dict.fromkeys([*(u for u in graph_units if u not in self.docs), *prior[:1], *scene_order]))
        oral = [s for s in oral if s in self.scene_windows]
        docs = list(dict.fromkeys([*(u for u in graph_units if u in self.docs), *docs]))
        # Keep space for both media when the preference is inferred. Explicit
        # source scope has already filtered every list.
        oral_max, doc_count = {'oral': (60, 2), 'document': (19, 6)}.get(medium, (48, 5))
        if not docs:
            oral_max = 65
        if not oral:
            doc_count = 7
        packet, lookup, units = self._packet(question, questions, oral, docs, oral_max, doc_count)
        edges = [edge for edge in edges if edge['target'] in units]
        trace = {'route': 'graph' if edges else 'hybrid', 'graph_used': bool(edges),
                 'search_mode':'lexical+dense', 'queries':questions, 'medium':medium,
                 'first_pass': list(dict.fromkeys([*retained, *first_docs[:doc_count]])), 'prior_units':prior,
                 'retrieved_windows':[{'id':wid, 'scenes':list(self.by_window[wid].scenes)} for wid in retained],
                 'expansion_edges':edges, 'traversal_attempted':bool(context), 'final_candidates':units,
                 'packet_rows':list(dict.fromkeys(q['id'] for q in lookup.values()))}
        return packet, lookup, trace

    def _packet(self, question, questions, oral, docs, oral_max, doc_count):
        guide = self.guide
        groups = defaultdict(list)
        terms = set(_words(' '.join(questions)))
        seen = set()
        units = []
        remaining = oral_max
        for sid in oral:
            scene = guide.catalog.scenes[sid]
            # A single group is a reviewed scene rather than a reconstructed quotation.
            pairs = []
            for row in guide._rows([sid], SourceScope(), question):
                for a,b in ground._split(row.text, 0, len(row.text)):
                    pairs.append((row,a,b))
            fresh = [x for x in pairs if (x[0].id, x[1], x[2]) not in seen]
            if len(fresh) > remaining or not fresh:
                continue
            remaining -= len(fresh)
            for row,a,b in fresh:
                seen.add((row.id,a,b))
                key = (row.revision_id,row.source_id,row.title,row.kind,row.role,row.status,row.locator.get("speaker_id"))
                groups[key].append((row,a,b,sid))
            units.append(sid)
            if not remaining:
                break
        for uid in docs[:doc_count]:
            row = guide.evidence[uid]
            ranges = ground._select_spans(row, [(0,len(row.text))], terms, 640)
            if ranges:
                units.append(uid)
            for a,b in ranges:
                key = (row.revision_id,row.source_id,row.title,row.kind,row.role,row.status,None)
                groups[key].append((row,a,b,uid))
        packet, lookup = [], {}
        for (_,source_id,title,kind,role,status,speaker), members in groups.items():
            if speaker:
                members.sort(key=lambda v: (v[0].locator['start_sample'],v[1]))
            record = {'source':source_id,'title':title,'kind':kind,'role':role,'status':status,'spans':[]}
            if speaker:
                # The compact time locators expose gaps; no dialogue or causal
                # relationship is inferred from card membership.
                record['speaker_id'] = speaker
                record['time_unit'] = '녹음 초. 서로 떨어진 시각은 별도 발췌.'
            question_contexts = {}
            for row,a,b,uid in members:
                if speaker and role == 'resident':
                    scene = guide.catalog.scenes[uid]
                    if scene.question_text and scene.question_ids and len(question_contexts) < 4:
                        question_contexts.setdefault(scene.question_ids, {
                            'at':round(scene.start_sample/scene.sample_rate,1), 'text':scene.question_text,
                        })
                n = len(lookup)+1
                lookup[n] = row.citation(row.text[a:b],a,b)
                span = {'id':n,'text':row.text[a:b]}
                if speaker:
                    span['t'] = round(row.locator['start_sample']/row.locator['sample_rate'],1)
                record['spans'].append(span)
            if question_contexts:
                record['question_context'] = {'status':'진행자 자동 전사 후보. 질문 맥락으로만 사용.',
                                              'questions':list(question_contexts.values())}
            packet.append(record)
        return packet, lookup, units
