"""An isolated village visitor guide over the frozen oral-history and document archive."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from hashlib import sha256
import json
import re
from pathlib import Path
from urllib.parse import quote, urlencode

from . import document_identity, postal, scenes, provenance, source_request, previous_quote, term_meaning, switches, scope_rules, anchor_row, writer_order, first_visit
from .book_review import BookReview
from .writer_context import CONTEXT_NOTE, compact_context
from tools.asan_ontology import chat as archive
from tools.asan_ontology.archive_path import archive_path
from tools.asan_ontology_followup.chat import GROUP_NOTE, STAGE, open_followup

CURRENT = ContextVar('visitor_turn')


def _enabled(name):
    """A switch as snapshotted at the start of this turn; the live environment only outside an ask."""
    snapshot = CURRENT.get().get('switches')
    if snapshot is None:
        return switches.enabled(name)
    if name not in switches.NAMES:
        raise ValueError('unknown visitor switch: ' + name)
    return name in snapshot
PRESENTATION = archive._object({
    'request': {'enum': ['text', 'assets_only', 'assets_with_text']},
    'map': {'enum': ['none', 'local_map', 'no_match']},
    'photo': {'type': 'integer', 'minimum': -1},
})
AREA_MAP = {'type': 'map', 'caption': '영인아산1리경로당, 여민루, 아산향교, 아산리 비석군의 위치를 표시한 주변 약도',
            'image_url': '/visitor-map', 'source_url': 'https://www.openstreetmap.org/copyright',
            'credit': '© OpenStreetMap contributors'}
PICK_MEDIA = """당신은 마을 안내 화면의 첨부파일 도구입니다. 현재 질문이 요구하는 파일만 선택하세요.
주소를 묻거나 사진이나 지도를 화제로 이야기만 하면 request=text, map=none, photo=0입니다.
지도·약도 또는 사진 자체를 보고 싶으면 assets_only, 파일과 별개의 역사·설명·주소도 질문하면 assets_with_text입니다.
현재 질문에 쓰인 그곳 등은 대화로 해석하고, 사용자가 취소·정정한 자료는 제외하세요.
map은 첨부하지 않으면 none, 약도 범위가 요청에 맞으면 local_map, 요청했지만 범위가 다르면 no_match입니다.
photo는 요청하지 않았으면 0, 요청한 피사체가 사진 목록에 없으면 -1, 있으면 가장 적합한 파일 번호입니다.
사진 번호는 요청 내용과 캡션으로만 고르세요. 도구는 목록의 파일을 화면에 실제로 표시할 수 있습니다. 파일 첨부를 청하지 않고 말로 설명이나 이야기를 원하면 text입니다."""
VISITOR_NOTE = """대화 상대는 아산1리를 궁금해하는 방문객입니다. 마지막 질문의 요청을 먼저 완결하세요.
어떤 곳이냐, 하나만 추천해 달라는 질문에는 구체적인 장소 하나와 거기서 실제로 있었던 일 하나를 짧게 연결하세요.
옛이야기·인터뷰에서는 한 장면을 들려주세요. 화자·대상·장소가 확인되지 않은 조각이나 서로 다른 시기의 장터를 한 사건으로 이어 붙이지 마세요.
마을 책의 서술과 주민이 자기 경험으로 회상한 일을 구분하세요. 풍경을 그럴듯하게 꾸미지 마세요.
당시 영인면 아산리와 오늘의 행정리 아산1리의 범위를 구별하세요. 인구·직책은 대상과 기준시점이 확인되는 기록을 우선하세요. 시설은 정식 명칭과 주소를 맞춰 주세요.
자료를 발견하지 못했을 때 마을에 그런 사건이나 사람이 없었다고 단정하지 마세요.
파일은 화면이 별도로 표시합니다. 첨부 여부에 대한 안내는 생략하고 질문에서 요구한 사실에 답하세요.
missing은 질문에서 실제로 답하지 못한 핵심을 담은 명사구이며 없으면 빈 문자열입니다. clarification은 꼭 필요한 되물음 한 문장이고 그 외에는 빈 문자열입니다."""


# The model chooses the kind of file and its subject. A display action also needs a
# request from the visitor, or an affirmative reference to media in recent dialogue.
VISUAL_REQUEST = re.compile(r'사진|이미지|지도|약도|그림|영상|모습|도면|한눈|한\s*장|보여|보고\s*싶|볼\s*수|보자|띄워|펼쳐|찍[은어]|생겼|보여주|photo|image|picture|map|show|look at', re.I)
ACCEPT_OFFER = re.compile(r'^(?:네|예|응|그래|좋아|부탁해|그거|그걸|그것|그렇게|그쪽)[요도면로해줘 ]*[.!?~]*$')


def supports_display(question, history):
    if VISUAL_REQUEST.search(question):
        return True
    return bool(ACCEPT_OFFER.fullmatch(question.strip()) and history and
                VISUAL_REQUEST.search(history[-1].get('answer','')+' '+history[-1].get('question','')))


def meaningful(value):
    return isinstance(value, str) and any(c.isalnum() for c in value)


def matches_narrator(row, relation, prior):
    speaker = row.get('speaker_id')
    return bool(prior and speaker and row['citation_status'] == 'reviewed_resident'
                and ((speaker in prior) == (relation == 'same')))


class VisitorReferences:
    """Rank by the original question within the small local reference and field-photo collections."""

    def __init__(self, engine):
        self.engine = engine
        self.db = engine.db
        rows = engine.index.execute(
            "SELECT id,kind,title,text,locator FROM record WHERE kind IN ('public_catalog','photo') AND length(trim(text))>0 ORDER BY id"
        ).fetchall()
        catalogs = {}
        self.catalog = {}
        self.rows = []
        self.photo_files = {}
        documents = []
        for row in rows:
            label = row['title'] or ''
            if row['kind'] == 'public_catalog':
                loc = json.loads(row['locator'])
                if loc['catalog_sha256'] not in catalogs:
                    data = archive_path(loc['catalog_path']).read_bytes()
                    if sha256(data).hexdigest() != loc['catalog_sha256']:
                        raise ValueError('Reference catalog differs from the ledger')
                    catalogs[loc['catalog_sha256']] = {r['id']:r for r in json.loads(data)['records']}
                source = catalogs[loc['catalog_sha256']][row['id']]
                self.catalog[row['id']] = source
                if source['text'] != row['text']:
                    raise ValueError('Catalog entry and indexed text differ')
                label = ' '.join([label, *source.get('topics', []), *source.get('place_aliases', [])])
            if row['kind'] == 'photo':
                loc = json.loads(row['locator'])
                digest = loc['sha256']
                if row['id'] != 'photo:'+digest:
                    raise ValueError('Photo and its published content hash differ')
                self.photo_files[digest] = tuple(archive_path(name) for name in loc['paths'])
            documents.append(label + '\n' + row['text'])
            self.rows.append(row)
        self.book_review = BookReview.configured(engine)
        self.scenes = scenes.bind(engine)
        if self.book_review is not None:
            self.scenes = [[bound for row in group for bound in self.book_review.project_scene(row)]
                           for group in self.scenes]
        self.facilities = postal.facilities()
        for record in self.facilities.values():
            self.catalog[record['id']] = {'url': record['receipt']['listing']}
            self.rows.append(record)
            documents.append(record['title']+'\n'+record['text'])
        self.vectors = engine.encoder.encode_documents(documents)

    def resolve(self, evidence_id, start, end):
        edition = getattr(self, 'book_review', None)
        if edition is not None and evidence_id in edition.readings:
            return edition.resolve(evidence_id,start,end)
        if evidence_id in self.facilities:
            return postal.resolve(self.facilities[evidence_id],start,end)
        row = self.engine.resolve(evidence_id,start,end)
        if edition is not None and evidence_id in edition.pages:
            # Old conversation anchors still resolve to their original bytes, but
            # cannot re-enter the writer as quotations from the new edition.
            return {**row, 'citation_status':'context_only'}
        return row

    def source_family(self, row):
        ident = row['id']
        catalog = self.catalog.get(ident) or getattr(self, 'web', {}).get(ident)
        return provenance.family(row, catalog)

    def prior_narrators(self, previous):
        for turn in reversed(previous):
            anchors = turn.get('citations', [])
            if not anchors:
                continue
            speakers = set()
            for anchor in anchors:
                if self.engine.metadata.get(anchor['id'], (None,))[0] != 'audio':
                    continue
                row = self.resolve(anchor['id'], *anchor['offset_in_evidence'])
                if (row['citation_status'] == 'reviewed_resident' and row.get('speaker_id')
                        and row['revision_id'] == anchor.get('source_revision')):
                    speakers.add(row['speaker_id'])
            return speakers
        return set()

    def recollection_scene(self, scope, previous, vector, prior=None):
        # For an open choice we can rank verified recollections; a named topic may have no evidence.
        if (scope.content != 'recollection' or not scope.open_subject
                or not scope.allows('project_interview')):
            return scope.scene
        # When several sources are requested, a selected book scene can support the comparison.
        if scope.scene and not scenes.SCENES[scope.scene-1].oral and scope.allows('village_book') and scope.narrator == 'any':
            return scope.scene
        choices = [(n, group) for n, group in enumerate(self.scenes, 1)
                   if scenes.SCENES[n-1].oral]
        cited = {anchor['id'] for turn in previous for anchor in turn.get('citations', [])}
        ranked = []
        for n, group in choices:
            if prior is not None and not any(matches_narrator(row, scope.narrator, prior) for row in group):
                continue
            passages = [pid for row in group if row['citation_status'] == 'reviewed_resident'
                        for pid in self.engine.by_id[row['id']]]
            if passages:
                similarities = self.engine.matrix[self.engine.vector_ix[[pid-1 for pid in passages]]] @ vector
                fresh = not any(row['id'] in cited for row in group)
                ranked.append((fresh, n == scope.scene, float(similarities.max()), n))
        return max(ranked)[-1] if ranked else 0

    def search_resolved(self, original, resolved, **kwargs):
        turn = CURRENT.get()
        try:
            scope = source_request.resolve(turn['planner'], original, turn['history'])
            prior = None
            if scope.content == 'recollection' and scope.narrator != 'any' and scope.allows('project_interview'):
                prior = self.prior_narrators(turn['previous_turns'])
                turn['prior_narrators'] = prior
                if _enabled('narrator_release'):
                    scope, prior, released = scope_rules.release_narrator(scope, prior)
                    if released:
                        del turn['prior_narrators']
                        turn['narrator_released'] = 'no_prior_speaker'
            choice = previous_quote.select(turn['planner'], original, turn['previous_turns'])
            if choice is not None:
                turn['quote_choice'] = {'turn': choice['turn'], 'target': choice['target']}
                turn['quote_rows'] = previous_quote.rebound(choice, self, scope)
                if prior is not None:
                    turn['quote_rows'] = [row for row in turn['quote_rows'] if matches_narrator(row, scope.narrator, prior)]
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise SourcePlanningError from exc
        topic = scope.topic if scope.constrained or scope.content == 'recollection' else resolved
        vec = self.engine.encoder.encode_query(topic)
        scene = self.recollection_scene(scope, turn['previous_turns'], vec, prior)
        if turn.get('elaborate_applied') and _enabled('elaborate_previous'):
            # A bare "tell me more" stays inside the scene the previous answer cited.
            pinned = first_visit.cited_scene(turn['previous_turns'][-1], self.scenes)
            if pinned and scope.allows('project_interview' if scenes.SCENES[pinned-1].oral else 'village_book'):
                scene = pinned
            elif not pinned:
                scene = 0  # the planner's scene was not what the previous answer told
        turn['scope'] = scope = replace(scope, scene=scene)
        prior_ids = turn.get('story_prior_ids') if _enabled('story_variety') else None
        if prior_ids:
            # Retrieval must not lean on the story already told, and needs room to drop it.
            wanted = kwargs.get('limit', 8)
            kwargs = {**kwargs, 'history': (), 'context': False, 'limit': min(100, wanted + 24)}
        rows, trace = self.engine.search_resolved(original, topic, **kwargs)
        if prior_ids:
            dropped = first_visit.drop_prior(rows, prior_ids, wanted)
            turn.setdefault('story_excluded', {})['dropped_rows'] = dropped
        if not scope.constrained and original != resolved:
            vec = vec + self.engine.encoder.encode_query(original)
        ranking = sorted(zip(self.vectors @ vec,self.rows),key=lambda item:(-item[0],item[1]['id']))
        selected = []
        photos = []
        for _, r in ranking:
            if r['kind']=='photo':
                length=min(len(r['text']),280)
                args=urlencode({'evidence_id':r['id'],'start':0,'end':length})
                photos.append({'caption':r['text'][:length],'image_url':'/visitor-photo/'+r['id'].removeprefix('photo:'),
                               'source_url':'/sources?'+args,'evidence_id':r['id']})
        for kind, limit in [('public_catalog',5),('photo',3)]:
            group = [r for _,r in ranking if r['kind']==kind]
            if kind == 'public_catalog' and scope.constrained:
                group = [r for r in group if scope.allows(self.source_family(dict(r)))]
                # For comparison requests, give each named family a place in the packet.
                first = [next((r for r in group if self.source_family(dict(r)) == f), None)
                         for f in scope.include]
                top = [r for r in first if r is not None]
                group = top + [r for r in group if r not in top]
            group = group[:limit]
            for r in group:
                # Use the archived source interval. Captions are short, validated original files are served by the archive endpoint.
                bound = self.resolve(r['id'],0,min(len(r['text']),280))
                bound['channels'] = ['visitor_reference']
                selected.append(bound)
        lots = anchor_row.anchors(original) if _enabled('anchor_row') else []
        found = anchor_row.find_rows(self.engine.index, lots) if lots else []
        if found:
            # The cited row, not the whole table record, must carry a lot-number answer.
            turn['anchor_rows'] = {}
            have = {(r['id'], r['start'], r['end']) for r in selected}
            for record_id, start, end in found:
                turn['anchor_rows'].setdefault(record_id, []).append((start, end))
                if (record_id, start, end) not in have:
                    have.add((record_id, start, end))
                    selected.append({**self.resolve(record_id, start, end), 'channels': ['visitor_reference']})
        CURRENT.get().update(supplements=selected, photos=photos)
        kinds = {'project_interview': ('audio', 'reviewed_resident'), 'village_book': ('book', 'unreviewed_ocr')}
        scene_family = None
        if scope.scene:
            scene_family = 'project_interview' if scenes.SCENES[scope.scene-1].oral else 'village_book'
        for family in scope.include:
            if family == scene_family or family not in kinds:
                continue
            kind, policy = kinds[family]
            candidates = [p for p in range(1, len(self.engine.pids))
                          if self.engine.metadata[self.engine.pids[p][0]][:2] == (kind, policy)]
            if not candidates:
                continue
            scores = self.engine.matrix[self.engine.vector_ix[[p-1 for p in candidates]]] @ vec
            added = set()
            for _, p in sorted(zip(scores, candidates), key=lambda pair: (-pair[0], pair[1])):
                rid, start, end, _ = self.engine.pids[p]
                if rid not in added:
                    selected.append(self.resolve(rid, start, end))
                    added.add(rid)
                if len(added) == 5:
                    break
        edition = getattr(self, 'book_review', None)
        if (scope.content == 'other' and 'quote_choice' not in turn and not supports_display(original,turn['history'])
                and (any(row['citation_status'] in document_identity.DOCUMENT_USE
                         and scope.allows(self.source_family(row)) for row in selected)
                     or (edition is not None and scope.allows('village_book')))):
            intent = document_identity.classify(turn['planner'], original, resolved, scope)
            if intent:
                turn['document_intent'] = intent
        if edition is not None:
            scores = edition.scores(' '.join(dict.fromkeys([original,topic])))
            turn['book_scores'] = scores
            selected[:] = [edition.project(row,scores) for row in selected]
            selected[:] = [row for row in selected if row['text']]
            if scope.allows('village_book'):
                extend_lead = turn.get('document_intent') == 'name_origin' and 'village_book' in scope.include
                selected.extend(edition.candidates(scores, complete_lead=extend_lead))
            seen = set()
            unique = []
            for row in selected:
                key = (row['id'],row['start'],row['end'])
                if key not in seen:
                    seen.add(key)
                    unique.append(row)
            selected[:] = unique
        trace['visitor_reference_ids'] = [r['id'] for r in selected]
        return rows, trace

    def writer_packet(self, rows):
        packet, meta = self.engine.writer_packet(rows)
        edition = getattr(self, 'book_review', None)
        if edition is not None:
            packet = [edition.project(row,CURRENT.get()['book_scores']) for row in packet]
        # Append to preserve all original 1-based citation positions in the chronological oral episodes.
        present = {(r['id'],r['start'],r['end']) for r in packet}
        extra = [r for r in CURRENT.get()['supplements'] if (r['id'],r['start'],r['end']) not in present]
        final = [*packet, *extra]
        positions = {(r['id'],r['start'],r['end']):i for i,r in enumerate(final,1)}
        CURRENT.get()['regular_refs'] = len(final)
        turn = CURRENT.get()
        turn['document_refs'] = []
        turn['document_names'] = {}
        for row in turn['supplements']:
            if row['kind'] != 'public_catalog':
                continue
            ref = positions[(row['id'],row['start'],row['end'])]
            record = self.catalog.get(row['id']) or {}
            turn['document_refs'].append(ref)
            turn['document_names'][ref] = [name for name in [record.get('place'), *(record.get('place_aliases') or [])] if name]
            if not turn['document_names'][ref] and row['id'] in getattr(self, 'facilities', {}):
                turn['document_names'][ref] = postal.names(self.facilities[row['id']])
        photo_refs = {}
        for photo in turn['photos']:
            ident = photo['evidence_id']
            key = (ident,0,len(photo['caption']))
            if key not in positions:
                final.append(self.resolve(*key))
                positions[key] = len(final)
            photo_refs[ident] = positions[key]
        turn['photo_refs'] = photo_refs
        refs = []
        for scene in self.scenes:
            numbers = []
            for row in scene:
                key = (row['id'],row['start'],row['end'])
                if key not in positions:
                    final.append(row)
                    positions[key] = len(final)
                numbers.append(positions[key])
            refs.append(numbers)
        quote_refs = []
        for row in turn.get('quote_rows', []):
            key = (row['id'],row['start'],row['end'])
            if key not in positions:
                final.append(row)
                positions[key] = len(final)
            quote_refs.append(positions[key])
        turn['quote_refs'] = quote_refs
        turn['scene_refs'] = refs
        turn['scene_ids'] = [{row['id'] for row in scene} for scene in self.scenes]
        turn['scene_texts'] = [' '.join(row['text'] for row in scene) for scene in self.scenes]
        turn['families'] = {n: self.source_family(row) for n, row in enumerate(final, 1)}
        if 'prior_narrators' in turn:
            turn['narrator_refs'] = {n for n,row in enumerate(final, 1)
                if matches_narrator(row, turn['scope'].narrator, turn['prior_narrators'])}
        turn['span_origins'] = {n: (r['evidence_id'], r['revision_id'], r['start'])
                                for n, r in enumerate(final, 1)}
        if turn.get('anchor_rows'):
            turn['anchor_ref_spans'] = {
                n: [(max(a, row['start']) - row['start'], min(b, row['end']) - row['start'])
                    for a, b in turn['anchor_rows'][row['id']] if max(a, row['start']) < min(b, row['end'])]
                for n, row in enumerate(final, 1) if row['id'] in turn['anchor_rows']}
        return final, meta


def bind_media(selection, photos):
    if selection['request']=='text':
        return [], ''
    cards=[]
    missing=[]
    if selection['map']=='local_map':
        cards.append(AREA_MAP.copy())
    elif selection['map']=='no_match':
        missing.append('요청하신 범위를 표시한 지도')
    index=selection['photo']
    if type(index) is int and 1<=index<=len(photos):
        cards.append({'type':'photo',**photos[index-1]})
    elif index!=0:
        missing.append('요청하신 대상을 담은 현장 사진')
    notice=('현재 자료에서 찾을 수 없는 항목은 '+', '.join(missing)+'입니다.') if missing else ''
    return cards,notice


def display_answer(result, turn, session):
    cards=turn['media']
    result['media']=cards
    choice=turn.get('presentation',{'request':'text'})
    result['retrieval_trace']['presentation']=choice
    if 'term_explanation' in turn:
        gloss = {**turn['term_explanation'], 'answer': strip_reference_parentheses(turn['term_explanation']['answer'])}
        result.update(answer=gloss['answer'], mode='answer', items=[])
        result['retrieval_trace']['term_meaning'] = {k: v for k, v in gloss.items() if k != 'answer'}
        if session and session.get('turns'):
            session['turns'][-1]['answer'] = gloss['answer']
        return
    if choice['request']=='text' or not (cards or turn.get('notice')):
        return
    if choice['request']=='assets_only':
        labels={'map':'마을 주변 약도','photo':'기록팀이 촬영한 현장 사진'}
        answer='와 '.join(labels[c['type']] for c in cards)+'입니다.' if cards else ''
        result['items']=[]
        result['mode']='partial' if cards and turn['notice'] else 'answer' if cards else 'uncertain'
    elif cards and not result['items']:
        answer=' '.join(c['caption'] if c['type']=='photo' else '주변 위치는 첨부한 약도에 표시했어요.' for c in cards)
        answer+=' 추가로 물으신 내용은 원문에서 더 확인하기 어려워요.'
        result['mode']='partial'
    else:
        answer=result['answer']
    result['answer']=' '.join(filter(None,[answer,turn['notice']]))
    if session and session.get('turns'):
        session['turns'][-1]['answer']=result['answer']


def repair_support_refs(links, texts, origins, photo_refs):
    """Keep valid bindings. Recover a wrong eligible ref only from a unique verbatim interval."""
    resolved = []
    for link in links:
        ref, literal = link.get('ref'), link.get('quote')
        if type(ref) is not int or ref not in texts or not isinstance(literal, str):
            return links
        literal = literal.strip()
        if not 2 <= len(literal) <= 280:
            return links
        if archive.match_quote(literal, texts[ref]):
            resolved.append(link)
            continue
        # Short labels, numbers and captions are weak evidence for changing an attribution.
        if ref in photo_refs or sum(c.isalnum() for c in literal) < 8 or not any(c.isalpha() for c in literal):
            return links
        matches = {}
        for other, text in texts.items():
            start = text.find(literal)
            if start < 0:
                continue
            if other in photo_refs or other not in origins or text.find(literal, start + 1) >= 0:
                return links
            # The downstream ledger binder must choose this exact occurrence too.
            matched = archive.match_quote(literal, text)
            if matched is None or matched.span() != (start, start + len(literal)):
                return links
            ident, revision, base = origins[other]
            interval = (ident, revision, base + start, base + start + len(literal))
            matches.setdefault(interval, other)
            if len(matches) > 1:
                return links
        if not matches:
            return links
        resolved.append({**link, 'ref': next(iter(matches.values()))})
    return resolved


_RESIDENT_PARTICLES = {'는': '은', '가': '이', '를': '을', '와': '과', '로': '으로'}


_NOTES = '|'.join(re.escape(archive._LABELS[k].split(' · ')[0])
                  for k in ('unreviewed_ocr', 'caption_only', 'instrument_only', 'editorial_only'))
_PAIRS = ('()', '（）', '[]', '［］', '【】', '〔〕')
_ALL_OPEN = ''.join(p[0] for p in _PAIRS)
_ALL_CLOSE = ''.join(p[1] for p in _PAIRS)
_NO_BRACKET = '[^' + re.escape(_ALL_OPEN + _ALL_CLOSE) + ']'
_QUOTES = re.compile('“[^”]*”|"[^"\n]*"|‘[^’]*’|\'[^\'\n]*\'|「[^」]*」|『[^』]*』')
_MARK = '\ue002'  # stands where a reference was removed, until spacing is cleaned
_ITEM = r'(?:ids?\s*[:：=]?\s*)?(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+(?:\s*[-~–]\s*\d+)?번?'
_LABEL_TAG = (r'(?:(?:ids?|refs?)(?![A-Za-z가-힣])\s*[:：=]?\s*|\#\s*[:：=]?\s*)' + _NO_BRACKET + '+'
              r'|(?:출처|근거|자료|참고)\s*[:：]?\s*' + _ITEM + r'(?:\s*[,，、;；/]\s*' + _ITEM + r')*')
_NOTE_TAG = r'(?:' + _NOTES + r')(?:\s*[·,，]\s*' + _NO_BRACKET + r'*)?'
_CL = '”’"\')' + _MARK


def _wrap(inner):
    return '(?:' + '|'.join(re.escape(o) + r'\s*(?:' + inner + r')\s*' + re.escape(c) for o, c in _PAIRS) + ')'


_LEAD = r'(?:(?<=\S)[ \t]*)?'  # spaces before a removed tag, but never a line's indentation
_TAG = re.compile(_LEAD + _wrap(_LABEL_TAG), re.I)
_NOTE_END = re.compile(
    _LEAD + _wrap(_NOTE_TAG) + r'(?=[' + _CL + r']*(?:[.!?…。]+[' + _CL + r']*(?=\s|$)|[ \t]*$))', re.M)
_NOTE_AFTER_STOP = re.compile(r'(?<=[.!?…。])[ \t]*' + _wrap(_NOTE_TAG) + r'(?=\s|$)')
_EMPTY = re.compile(_LEAD + r'[' + re.escape(_ALL_OPEN) + r']\s*' + _MARK + r'*\s*[' + re.escape(_ALL_CLOSE) + ']')
_NUMBERS = r'\d+(?:\s*[,，]\s*\d+)*'
_ANY_NUMBER_GROUP = re.compile(_wrap(_NUMBERS))
_BARE_AT_END = re.compile(r'[ \t]*(?<![^\s.!?…。' + _MARK + r'])' + _wrap(r'\d{1,3}(?:\s*,\s*\d{1,3})*') +
                          r'(?=[\s.!?…。' + _CL + r']*\Z)')


def strip_reference_parentheses(text):
    """Total wrapper: text holding the private sentinel characters, or any failure, comes back unchanged."""
    if not isinstance(text, str) or any(mark in text for mark in ('\ue000', '\ue001', _MARK)):
        return text
    try:
        return _strip_tags(text)
    except Exception:
        return text


def _strip_tags(text):
    """Drop reference tags (ids, source numbers, source notes, a final bare number) outside quotations.

    Quoted text is never altered. Labelled tags go anywhere; source notes at a sentence or line end;
    a bare (n) only as the last thing in the text when no other number group came before it.
    """
    quotes = []

    def hide(match):
        quotes.append(match.group())
        return '\ue000%d\ue001' % (len(quotes) - 1)

    text = _QUOTES.sub(hide, text)
    text = _TAG.sub(_MARK, text)
    text = _NOTE_END.sub(_MARK, text)
    text = _NOTE_AFTER_STOP.sub(_MARK, text)
    found = _BARE_AT_END.search(text)
    if found and not _ANY_NUMBER_GROUP.search(text[:found.start()]):
        text = text[:found.start()] + _MARK + text[found.end():]
    while True:
        cleaned = _EMPTY.sub(_MARK, text)
        if cleaned == text:
            break
        text = cleaned
    text = re.sub(_MARK + r'+[ \t]*(?=[,.?!。])', '', text)
    text = re.sub(r'(?m)^([ \t]*)' + _MARK + r'+[ \t]+', r'\1', text)
    text = text.replace(_MARK, '')
    return re.sub('\ue000(\\d+)\ue001', lambda m: quotes[int(m.group(1))], text)


def render_resident_codes(text, speakers):
    """Keep a generated particle in agreement when replacing an archive speaker code."""
    codes = sorted(filter(None, speakers), key=len, reverse=True)
    if not codes:
        return text
    # Korean particles are attached directly to the identifier; protect only longer ASCII codes.
    pattern = r'(주민[ \t]*)?(?:' + '|'.join(map(re.escape, codes)) + r')(?![A-Za-z0-9_-])(는|가|를|와|로)?'

    def display(match):
        role = '한 주민' if match[1] else '그 주민'
        return role + _RESIDENT_PARTICLES.get(match[2], '')

    return re.sub(pattern, display, text)


class VisitorWriter:
    def __init__(self, backend):
        self.backend = backend

    def generate_json(self, messages, schema, max_tokens):
        if schema is not archive._DRAFT:
            return self.backend.generate_json(messages, schema, max_tokens)
        data = json.loads(messages[1]['content'])
        turn = CURRENT.get()
        selection={'request':'text','map':'none','photo':0}
        if supports_display(data['question'], data['recent_dialogue']):
            inventory={'question':data['question'], 'recent_dialogue':data['recent_dialogue'][-3:],
                       'area_map':AREA_MAP['caption'],
                       'photos':[{'number':i,'caption':p['caption']} for i,p in enumerate(turn['photos'],1)]}
            mark=STAGE.set('presentation')
            try:
                selection=archive._generate(self.backend,PICK_MEDIA,inventory,PRESENTATION,100)
                media,notice=bind_media(selection,turn['photos'])
            except (ValueError, KeyError, TypeError, OSError):
                selection,media,notice={'request':'text','map':'none','photo':0},[],''
            finally:
                STAGE.reset(mark)
        else:
            media,notice=[], ''
        turn.update(media=media,notice=notice,presentation=selection)
        if selection['request']=='assets_only' and (media or notice):
            return json.dumps({'action':'answer','claims':[],'missing':'','clarification':''}), 'stop'
        if 'quote_choice' in turn:
            refs = turn['quote_refs']
            turn['writer_refs'] = refs
            claims = [{'text': '“'+row['text']+'”', 'support':[{'ref': n,'quote':row['text']}]}
                      for n,row in zip(refs, turn['quote_rows'], strict=True)]
            return json.dumps({'action':'answer' if claims else 'uncertain', 'claims':claims,
                               'missing':'' if claims else '지목한 이전 답변의 원문 구절',
                               'clarification':''}, ensure_ascii=False), 'stop'
        if selection['request'] == 'text':
            explanation = term_meaning.explain(self.backend, turn['scope'], data['question'], data['recent_dialogue'])
            if explanation:
                turn['term_explanation'] = explanation
                turn['writer_refs'] = []
                return json.dumps({'action':'answer','claims':[],'missing':'','clarification':''}), 'stop'
        prompt = '\n'+VISITOR_NOTE
        limit=turn['regular_refs']
        selected_photos = {turn['photo_refs'][m['evidence_id']] for m in media if m['type']=='photo'}
        scope = turn['scope']
        families = turn['families']
        index = scope.scene
        use = set(turn['scene_refs'][index-1]) if index else set()
        use = {ref for ref in use if scope.allows(families[ref])}
        if 'narrator_refs' in turn:
            use &= turn['narrator_refs']
        selection['scene'] = index if use else 0
        allowed = set(range(1, limit+1))
        if use:
            keep_regular = (_enabled('scene_followup_only') and
                            not scope_rules.is_followup(turn['previous_turns'], turn['scene_ids'][index-1]))
            if not scenes.SCENES[index-1].oral:
                # A topical reference to a book page is a search hint. The reader
                # may have asked about a different page of the same book collection.
                allowed.update(use)
            elif scope.open_subject and scope.content == 'recollection' and not scope.include:
                # The visitor delegated the example. A folklore collection in the regular
                # packet does not substantiate the selected resident's personal memory.
                allowed = use
            elif scope.constrained:
                # Keep the selected scene and the requested alternative families for comparisons.
                selected_families = {families[ref] for ref in use}
                if not keep_regular:
                    allowed = use | {ref for ref in allowed if families[ref] not in selected_families}
                else:
                    allowed = allowed | use
            elif keep_regular:
                # A first question is not a follow-up to the scene: keep regular retrieval and add the scene.
                allowed = allowed | use
            elif _enabled('scene_tied_documents'):
                tied = scope_rules.tied_documents({ref: turn['document_names'][ref] for ref in turn['document_refs']},
                                                  turn['scene_texts'][index-1], data['question'])
                allowed = use | tied
            else:
                allowed = use | set(turn['document_refs'])
        allowed = {ref for ref in allowed | selected_photos if scope.allows(families[ref])}
        if 'narrator_refs' in turn:
            allowed &= turn['narrator_refs']
        if selected_photos:
            allowed = {ref for ref in allowed if families[ref]!='photo' or ref in selected_photos}
        anchor_spans = turn.get('anchor_ref_spans') if _enabled('anchor_row') else None
        if anchor_spans:
            # A record that holds the asked lot number is offered only where it overlaps that row.
            allowed = {ref for ref in allowed if anchor_spans.get(ref, True)}

        story_prior = turn.get('story_prior_ids') if _enabled('story_variety') else None
        more_prior = (turn.get('elaborate_prior_ids')
                      if turn.get('elaborate_applied') and _enabled('elaborate_previous') else None)
        prior_ids = story_prior or more_prior
        if prior_ids:
            if more_prior and turn.get('elaborate_same_scene'):
                # A story told from the regular packet: only the rest of the same recorded scene may follow.
                same = {e['scene_id'] for e in data['oral_episodes']
                        if any(p.get('evidence_id') in prior_ids for p in e['parts'])}
                kept = {p['ref'] for e in data['oral_episodes'] if e['scene_id'] in same
                        for p in e['parts']} | {r for e in data['oral_episodes'] if e['scene_id'] in same
                                                for r in e['anchor_refs']}
                allowed &= kept
                turn.setdefault('elaborate_excluded', {})['scene_ids'] = sorted(same)
            told = {n for n, origin in turn['span_origins'].items() if origin[0] in prior_ids}
            gone = set(told)
            if story_prior:
                # A told oral scene goes as a whole.
                for number, ids in enumerate(turn['scene_ids']):
                    if ids & prior_ids:
                        gone.update(turn['scene_refs'][number])
            removed = allowed & gone
            if story_prior and use & gone:
                # The chosen scene is the one already told: fall back to the regular packet minus what was told.
                regular = {ref for ref in range(1, limit+1) if scope.allows(families[ref])}
                if 'narrator_refs' in turn:
                    regular &= turn['narrator_refs']
                if selected_photos:
                    regular = {ref for ref in regular if families[ref]!='photo' or ref in selected_photos}
                if anchor_spans:
                    regular = {ref for ref in regular if anchor_spans.get(ref, True)}
                allowed |= regular
            if more_prior and use and not (use - gone):
                # Everything in the pinned scene was already cited: nothing more to say from it.
                allowed = set()
            else:
                allowed -= gone
            use -= gone
            excluded = turn.setdefault('story_excluded' if story_prior else 'elaborate_excluded', {})
            excluded['writer_refs'] = sorted(removed)
            excluded['writer_ids'] = sorted({turn['span_origins'][n][0] for n in removed})
            if not use:
                selection['scene'] = 0

        groups = []
        quotable = set()
        for group in data['sources']:
            spans = [span for span in group['spans'] if span['ref'] in allowed and span['text'].strip()]
            if spans:
                groups.append({**group, 'source_family': families[spans[0]['ref']], 'spans': spans})
                if group['metadata']['use'] in archive._LABELS:
                    quotable.update(span['ref'] for span in spans)

        if prior_ids and not quotable:
            turn.setdefault('story_excluded' if story_prior else 'elaborate_excluded', {})['exhausted'] = True
            turn['writer_refs'] = []
            return json.dumps({'action':'uncertain','claims':[],'missing':'','clarification':''}), 'stop'

        episodes = data['oral_episodes']
        if scope.constrained or use or 'narrator_refs' in turn or prior_ids:
            # Episode descriptions carry their own source text and reference numbers.
            # Preserve only those whose parts were also admitted to this turn.
            episodes = [episode for episode in episodes
                if all(part['ref'] in allowed for part in episode['parts'])
                and all(ref in allowed for ref in episode['anchor_refs'])]
        if _enabled('adjacent_utterances'):
            groups, turn['adjacent_moved'] = writer_order.adjacent_with_count(groups, episodes)
        payload = {**data, 'sources': groups}
        doc_intent = turn.get('document_intent')
        if doc_intent == 'name_origin':
            payload['question_focus'] = scope.topic
            prompt += ('\nquestion_focus는 검색을 위한 해석입니다. 답의 범위는 방문객의 현재 질문을 따르세요. '
                       '어떤 대상이 무엇인지 물으면 종류와 쓰임처럼 식별에 필요한 특징으로 답을 마치세요. '
                       '이름의 유래나 기록에 담긴 뜻을 물으면 해당 뜻을 표현한 짧은 원문 구절을 그대로 인용하고, '
                       '누가 누구를 위해 어떤 뜻을 담았는지와 의견이 갈리는 부분을 자료대로 구분하세요. '
                       '각 support.quote는 하나의 ref 안에서 연속된 짧은 구절을 그대로 복사하세요.')
        if episodes is not data['oral_episodes']:
            payload['oral_episodes'] = episodes
        if scope.content == 'recollection':
            prompt += ('\n경험담을 요청한 방문객에게는 그때 실제로 했거나 겪었다고 돌아본 행동과 상황을 들려주세요. '
                       '앞으로 할 일이나 기록 작업을 의논한 말은 지난 경험을 뒷받침하지 않습니다. '
                       '주제가 정해져 있으면 그 주제의 실제 경험이 확인되는 대목만 사용하세요.')
        if scope.constrained:
            payload['requested_sources'] = scope.describe()
            prompt += ('\n요청한 출처 안에서 현재 물은 대상과 관계가 확인되는 사실만 말하세요. '
                       '해당 출처에 필요한 내용이 없으면 무엇을 확인하기 어려운지 알려 주세요. '
                       '이전 답변의 내용도 이번 근거에서 다시 확인해야 합니다.')
        turn['writer_refs'] = sorted(quotable)
        if doc_intent and selection['request'] == 'text':
            citations = document_identity.choose(self.backend, data['question'], scope, groups, intent=doc_intent)
            if citations and anchor_spans:
                shown = {s['ref']: s['text'] for group in groups for s in group['spans']}
                citations = [c for c in citations if c['ref'] not in anchor_spans
                             or anchor_row.inside_rows(shown.get(c['ref'], ''), c.get('quote'), anchor_spans[c['ref']])]
            if citations:
                claims = [{'text':'기록에는 이렇게 적혀 있어요. “'+citations[0]['quote']+'”', 'support':[citations[0]]}]
                for citation in citations[1:]:
                    claims.append({'text':'같은 자료는 이렇게 덧붙여요. “'+citation['quote']+'”','support':[citation]})
                return json.dumps({'action':'answer','claims':claims,'missing':'','clarification':''},
                                  ensure_ascii=False), 'stop'
        if selected_photos:
            payload['displayed_photo_refs']=sorted(selected_photos)
            prompt+='\n방문객 화면에 붙인 사진은 displayed_photo_refs에 명시된 ref입니다. 사진의 모습은 그 사진의 캡션에 근거하세요.'
        if use:
            payload['suggested_scene_refs'] = sorted(use)
            prompt += ('\n선택된 장면은 표제가 아니라 실제 발화나 지면을 읽고 설명하세요. '
                       '요청한 사건·장소가 장면과 다를 때는 다른 허용 자료에서 찾아보세요. '
                       '발화를 들려줄 때 화자를 구분하고, 원문에서 확인되지 않는 지번이나 날짜를 꾸미지 마세요.')
        # For interview-only answers, keep the original context and precise literal
        # selection together. A bare source number cannot establish what was said.
        resident_refs = {span['ref'] for group in groups for span in group['spans']
                         if group['metadata']['use']=='reviewed_resident' and group['metadata']['role']=='resident'}
        base_prompt = messages[0]['content']
        full_view = bool(quotable and quotable == resident_refs)
        if not full_view:
            base_prompt = base_prompt.removesuffix('\n'+GROUP_NOTE)+'\n'+CONTEXT_NOTE

        def render(body):
            if full_view:
                return json.dumps(body,ensure_ascii=False)
            return json.dumps(compact_context(body),ensure_ascii=False,separators=(',',':'))
        content = render(payload)
        enriched = [{'role':'system','content':base_prompt+prompt}, {'role':'user','content':content}]
        retry = _enabled('retry_unfinished')
        try:
            text, finish = self.backend.generate_json(enriched,schema,max_tokens)
            reason = None if finish=='stop' else str(finish)
        except ValueError as error:
            if not retry:
                raise
            text, finish, reason = '', None, type(error).__name__
        if reason and retry:
            # The prompt probably overflowed the context: one more try with the same instruction, schema and
            # budget, but a smaller data payload. Refs keep their numbers; a claim that cites a dropped ref is
            # rejected by the ordinary out-of-packet check because `quotable` shrinks with the sources.
            small, groups = _shrink_payload(payload, groups, use, anchor_spans)
            quotable = {span['ref'] for group in groups for span in group['spans']
                        if group['metadata']['use'] in archive._LABELS}
            turn['writer_refs'] = sorted(quotable)
            turn['generation_retry'] = {'error': reason, 'sources_before': len(payload['sources']),
                                        'sources_after': len(small['sources']),
                                        'dialogue_turns_after': len(small.get('recent_dialogue') or [])}
            retried = [enriched[0], {'role':'user','content':render(small)}]
            text, finish = self.backend.generate_json(retried,schema,max_tokens)
        if finish!='stop':
            return text, finish
        draft = json.loads(text)
        fallback = False
        if (use and scope.content == 'recollection' and scope.open_subject and scenes.SCENES[index-1].oral
                and not draft.get('claims') and draft.get('action') in {'answer','uncertain'}):
            # A selected oral scene can still provide a partial answer when the narrator declines to paraphrase.
            # Preserve speaker attribution and exact intervals; interviewer questions are never a substitute.
            reviewed={span['ref']:span for group in groups
                      if group['metadata']['use']=='reviewed_resident' and group['metadata']['role']=='resident'
                      for span in group['spans'] if len(span['text'].strip())>=12}
            excerpts=[reviewed[ref] for ref in turn['scene_refs'][index-1] if ref in reviewed][:2]
            fallback = bool(excerpts)
            if excerpts:
                quoted=' '.join('“'+span['text'].strip()+'”' for span in excerpts)
                draft.update(action='answer', missing='', clarification='', claims=[{'text':'인터뷰에서 한 주민이 이렇게 회고했어요. '+quoted,
                             'support':[{'ref':span['ref'],'quote':span['text'].strip()} for span in excerpts]}])
        verbatim = draft['claims'][0] if fallback else None
        claims = draft.get('claims', [])
        kept = [claim for claim in claims if claim.get('support') and all(
            type(link.get('ref')) is int and link['ref'] in quotable for link in claim['support'])]
        visible = {s['ref']: s['text'] for group in groups for s in group['spans'] if s['ref'] in quotable}
        photo_refs = {ref for ref in visible if families[ref] == 'photo'}
        for claim in kept:
            claim['support'] = repair_support_refs(claim['support'], visible, turn.get('span_origins', {}), photo_refs)
        if anchor_spans:
            kept = [claim for claim in kept if all(
                link['ref'] not in anchor_spans
                or anchor_row.inside_rows(visible[link['ref']], link.get('quote'), anchor_spans[link['ref']])
                for link in claim['support'])]
        turn['rejected_claims'] = len(claims) - len(kept)
        draft['claims'] = kept
        speakers={g['metadata'].get('speaker') for g in data['sources'] if g['metadata'].get('role')=='resident'}
        for claim in draft.get('claims',[]):
            text = render_resident_codes(claim['text'], speakers)
            # A claim assembled from verbatim source text is never edited.
            claim['text'] = text if claim is verbatim else strip_reference_parentheses(text)
        for field in ('missing','clarification'):
            if not meaningful(draft.get(field)):
                draft[field]=''
            else:
                draft[field]=strip_reference_parentheses(draft[field])
        return json.dumps(draft,ensure_ascii=False), finish


def _shrink_payload(payload, groups, use, anchor_spans):
    """The same payload with the last 2 dialogue turns (answers cut to 150 characters), the first 60% of the source
    entries (pinned and oral-episode refs always kept) and only the episodes whose refs are all still there."""
    entries = payload['sources']
    episodes = payload.get('oral_episodes') or []
    pinned = set(use or ()) | set(anchor_spans or ())
    for episode in episodes:
        pinned.update(part['ref'] for part in episode.get('parts', ()))
        pinned.update(episode.get('anchor_refs', ()))
    first = -(-len(entries) * 6 // 10)
    keep = [g for i, g in enumerate(entries) if i < first or any(span['ref'] in pinned for span in g['spans'])]
    present = {span['ref'] for g in keep for span in g['spans']}
    dialogue = []
    for turn in (payload.get('recent_dialogue') or [])[-2:]:
        if isinstance(turn, dict) and isinstance(turn.get('answer'), str):
            turn = {**turn, 'answer': turn['answer'][:150]}
        dialogue.append(turn)
    small = {**payload, 'sources': keep, 'recent_dialogue': dialogue}
    if 'oral_episodes' in payload:
        small['oral_episodes'] = [e for e in episodes if all(p['ref'] in present for p in e.get('parts', ()))
                                  and all(r in present for r in e.get('anchor_refs', ()))]
    return small, keep


class SourcePlanningError(Exception):
    """Source constraints could not be read. Do not silently broaden retrieval."""


class VisitorGuide:
    def __init__(self, guide):
        self.guide = guide
        self.retriever = guide.retriever

    def _quick_reply(self, question, session, name, previous, graph, on, offered_now=None, was_quick=False):
        """A greeting, a who-are-you, a what-can-I-ask or a live-information question, answered without a model call.

        The result has the shape of a normal conversation turn and is stored in the session the same way.
        """
        try:
            last = previous[-1] if previous else {}
            kind = first_visit.quick_kind(question, mid_topic=bool(last.get('citations')),
                                          after_question=bool(offered_now) or ('?' in str(last.get('answer', '')) and not was_quick),
                                          first_turn=not previous, offer_pending=bool(offered_now))
            if kind is None or not isinstance(graph, bool):
                return None
            answer = first_visit.quick_reply(kind, name, question)
        except Exception:
            return None
        if session is not None:
            session.update(persona=name, turns=[*previous[-(archive.HISTORY_TURNS - 1):],
                                                {'question': question.strip(), 'answer': answer, 'citations': []}])
            # The offer lives beside the turns, not in them: the turn records feed the resolver prompt.
            offered = first_visit.offered_question(kind, name, question)
            session['quick'] = {'answer': answer, 'n': len(session['turns'])}
            if offered:
                session['offer'] = {'question': offered, 'answer': answer, 'n': len(session['turns'])}
            else:
                session.pop('offer', None)
        return {'persona': name, 'mode': 'conversation', 'answer': answer, 'items': [], 'media': [],
                'retrieval_trace': {'switches': on, 'quick_reply': kind, 'packet_ids': [], 'writer_eligible': [],
                                    'rejected_out_of_packet_claims': 0, 'presentation': {'request': 'text', 'map': 'none', 'photo': 0},
                                    'followup_run': {'generator_calls': [], 'raw_trace_saved': False},
                                    'elapsed_seconds': 0.0}}

    @staticmethod
    def _was_quick(session, previous):
        """Was the last turn a quick reply (its example questions are not questions to the visitor)?"""
        quick = (session or {}).get('quick')
        return bool(isinstance(quick, dict) and previous and len(previous) == quick.get('n')
                    and previous[-1].get('answer') == quick.get('answer'))

    @staticmethod
    def _offer(session, previous):
        """The question the bot's last quick reply offered, while that reply is still the last turn."""
        offer = (session or {}).get('offer')
        if (isinstance(offer, dict) and previous and len(previous) == offer.get('n')
                and previous[-1].get('answer') == offer.get('answer')):
            return offer.get('question')
        return None

    def _kind_of(self):
        engine = getattr(self.retriever, 'engine', None)
        metadata = getattr(engine, 'metadata', None) or getattr(getattr(engine, 'engine', None), 'metadata', None)

        def kind_of(ident):
            try:
                return metadata.get(ident, (None,))[0]
            except Exception:
                return None
        return kind_of

    def _story_context(self, previous):
        """Did the last cited answer tell a story (a story request, a story word in the question, or oral evidence)?"""
        kind_of = self._kind_of()
        return first_visit.story_context(previous, kind_of)

    @contextmanager
    def _forced_resolve(self, forced, previous):
        """For a bare elaboration, the previous turn is the context and the planner call is skipped.

        The override lives on the guide instance only for this ask; with no plan the lower modules are untouched.
        """
        guide = self.guide
        if not forced or not hasattr(guide, '_resolve') or '_resolve' in getattr(guide, '__dict__', {}):
            yield
            return
        original = guide._resolve
        last = previous[-1]

        def resolve(question, turns):
            if turns and turns[-1] is last:
                CURRENT.get()['elaborate_applied'] = True
                return forced['query'], [last], True, ''
            return original(question, turns)

        guide.__dict__['_resolve'] = resolve
        try:
            yield
        finally:
            guide.__dict__.pop('_resolve', None)

    def ask(self, question, session=None, *, persona=None, graph=True):
        on = switches.active()
        name = archive.guide_name(persona or (session or {}).get('persona'))
        previous = (session or {}).get('turns', []) if (session or {}).get('persona') == name else []
        history = [{k: t[k] for k in ('question', 'answer', 'source_request') if k in t} for t in previous]
        accepted = None
        offered = was_quick = None
        if 'starter_answers' in on:
            starter = first_visit.starter_answer(question, name)
            if starter and isinstance(graph, bool):
                if session is not None:
                    session.update(persona=name, turns=[*previous[-(archive.HISTORY_TURNS - 1):],
                                                        {'question': question.strip(), 'answer': starter[1], 'citations': []}])
                    session.pop('offer', None)
                    session.pop('quick', None)
                return {'persona': name, 'mode': 'answer', 'answer': starter[1], 'items': [], 'media': [],
                        'retrieval_trace': {'switches': on, 'starter_answer': starter[0], 'packet_ids': [],
                                            'writer_eligible': [], 'rejected_out_of_packet_claims': 0,
                                            'presentation': {'request': 'text', 'map': 'none', 'photo': 0},
                                            'followup_run': {'generator_calls': [], 'raw_trace_saved': False},
                                            'elapsed_seconds': 0.0}}
        if 'quick_replies' in on:
            offered = self._offer(session, previous)
            was_quick = self._was_quick(session, previous)
            if isinstance(session, dict):
                # An offer lives for one turn only, whatever happens to that turn (an error included).
                session.pop('offer', None)
                session.pop('quick', None)
            if offered and first_visit.is_accept(question):
                accepted = {'literal': question, 'question': offered}
                question = offered
        if accepted is None and 'quick_replies' in on:
            quick = self._quick_reply(question, session, name, previous, graph, on, offered, was_quick)
            if quick is not None:
                return quick
        turn = {'media': [], 'history': history, 'previous_turns': previous, 'planner': self.guide.generator.backend.backend,
                'switches': on}
        if 'story_variety' in on and previous and first_visit.is_story_request(question, self._story_context(previous)):
            prior = first_visit.cited_ids(previous)
            if prior:
                turn['story_prior_ids'] = prior
                turn['story_excluded'] = {'prior_ids': sorted(prior)}
        forced = first_visit.elaboration_target(question, previous) if 'elaborate_previous' in on else None
        if forced:
            # Only after an oral scene (a resident's recollection); a document answer is left to the planner.
            number, chain = first_visit.scene_chain(previous, getattr(getattr(self.retriever, 'engine', None), 'scenes', None) or [])
            if not (number and scenes.SCENES[number - 1].oral):
                # A story told from the regular packet (not one of the fixed scenes) is still an oral answer.
                number, chain = 0, first_visit.oral_chain(previous, self._kind_of())
                turn['elaborate_same_scene'] = bool(chain)
            if chain:
                turn['elaborate'] = forced
                turn['elaborate_prior_ids'] = chain
                turn['elaborate_excluded'] = {'prior_ids': sorted(chain), 'scene': number}
            else:
                forced = None
        token=CURRENT.set(turn)
        try:
            if 'graph_off' in on:
                graph=False
            with self._forced_resolve(forced, previous):
                result=self.guide.ask(question,session,persona=persona,graph=graph)
            result['retrieval_trace']['switches'] = on
            if accepted:
                result['retrieval_trace']['accepted_offer'] = accepted
            scope = turn['scope'].describe()
            result['retrieval_trace']['source_request'] = scope
            if 'narrator_released' in turn:
                result['retrieval_trace']['narrator_released'] = turn['narrator_released']
            if turn.get('anchor_rows'):
                result['retrieval_trace']['anchor_rows'] = {
                    rid: [[a, b] for a, b in rows] for rid, rows in turn['anchor_rows'].items()}
            if 'adjacent_moved' in turn:
                result['retrieval_trace']['adjacent_moved'] = turn['adjacent_moved']
            if 'document_intent' in turn:
                result['retrieval_trace']['document_intent'] = turn['document_intent']
            if 'quote_choice' in turn:
                result['retrieval_trace']['previous_quote'] = {**turn['quote_choice'],
                    'passages': [{'ref': ref, 'evidence_id': row['id'], 'revision': row['revision_id'],
                                  'start': row['start'], 'end': row['end'], 'text': row['text']}
                                 for ref,row in zip(turn['quote_refs'],turn['quote_rows'],strict=True)]}
            result['retrieval_trace']['writer_eligible'] = [
                {'ref': n, 'id': result['retrieval_trace']['packet_ids'][n-1], 'family': turn['families'][n]}
                for n in turn.get('writer_refs', [])]
            result['retrieval_trace']['rejected_out_of_packet_claims'] = turn.get('rejected_claims', 0)
            if session and session.get('turns') and result['mode'] != 'unavailable':
                session['turns'][-1]['source_request'] = scope
            if 'generation_retry' in turn:
                result['retrieval_trace']['generation_retry'] = turn['generation_retry']
            if turn.get('elaborate_applied'):
                result['retrieval_trace']['elaborate_previous'] = {**turn['elaborate'], 'planner_skipped': True}
                result['retrieval_trace']['elaborate_excluded'] = turn['elaborate_excluded']
            if 'story_excluded' in turn:
                result['retrieval_trace']['story_excluded'] = turn['story_excluded']
            display_answer(result,turn,session)
            if result['mode'] != 'unavailable':
                spent = None
                if turn.get('story_excluded', {}).get('exhausted'):
                    spent = first_visit.no_new_story(name)
                elif turn.get('elaborate_applied') and turn['elaborate_excluded'].get('exhausted'):
                    spent = first_visit.no_more_detail(name)
                if spent:
                    # Nothing new is left: say so (mode uncertain, as for any unanswered question) rather than repeat.
                    result.update(answer=spent, mode='uncertain', items=[])
                    if session and session.get('turns'):
                        session['turns'][-1]['answer'] = result['answer']
                        if turn.get('elaborate_applied') and previous:
                            # Keep the told scene reachable for the next "another story" and "more".
                            session['turns'][-1]['citations'] = list(previous[-1].get('citations') or [])
            if 'plain_wording' in on:
                shown = first_visit.plain(result['answer'], result['mode'], name,
                                          asked=[*(t.get('question', '') for t in previous), question], turns=len(previous))
                if shown != result['answer']:
                    result['retrieval_trace']['plain_wording'] = {'before': result['answer']}
                    result['answer'] = shown
                    if session and session.get('turns') and result['mode'] != 'unavailable':
                        session['turns'][-1]['answer'] = shown
            for item in result['items']:
                for cited in item['quotes']:
                    if cited['id'] in self.retriever.engine.facilities:
                        start,end=cited['offset_in_evidence']
                        cited['source_url']='/visitor-record/'+quote(cited['id'],safe='')+'?'+urlencode({'start':start,'end':end})
            return result
        except SourcePlanningError:
            return {'persona': name, 'mode': 'unavailable', 'answer': '요청한 출처를 읽는 중 오류가 발생했습니다. 다시 시도해 주세요.',
                    'items': [], 'media': [], 'retrieval_trace': {'generation_error': 'source_request', 'switches': on}}
        finally:
            CURRENT.reset(token)


@contextmanager
def open_visitor(model_port,embedding_port,graph_path=None,trace_dir=None):
    print('visitor switches: ' + str(switches.active()), flush=True)
    with open_followup(model_port,embedding_port,graph_path,trace_dir) as guide:
        guide.retriever.engine = VisitorReferences(guide.retriever.engine)
        guide.generator.backend = VisitorWriter(guide.generator.backend)
        yield VisitorGuide(guide)
