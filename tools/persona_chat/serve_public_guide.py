"""Serve the public village catalog and its chat on a loopback origin."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
from threading import Event, Lock

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from .dialogue import DialogueStore, PUBLIC_TURN_SOURCE_LIMIT
from .llama_cpp_generation import LlamaCppGenerator, REQUEST_DISCONNECTED, RequestDisconnected
from .openai_generation import _unique
from .public_archive import ResidentArchive
from .public_artifact_router import artifact_candidate, route_public_artifact
from .public_formats import format_reply
from .public_guide import PERSONA_NAMES, PublicCatalog, PublicGuide
from .public_intent import PublicIntentRouter
from .public_knowledge_graph import PublicKnowledgeGraph
from .public_media import MAP_ASSET, citations_for, project_photo_citation, referring_to_previous_answer
from .public_ontology import PHOTO_FILES, PublicOntology
from .public_planner_context import PublicPlannerContext
from .public_presentation import PublicPresentation
from .public_project_book import BOOK_SOURCES
from .public_question_model import ArchiveReference, PublicQuestionModel, should_bind_archive
from .public_scope import assess_scope
from .public_stories import story_intent


STATIC = Path(__file__).parent / 'public_static'
SESSION_COOKIE = 'asan_guide_session'
MAX_CHAT_REQUEST_BYTES = 12_288
MODEL_CHAT_SLOTS = 2
CHAT_QUEUE_LIMIT = 12
CHAT_QUEUE_WAIT_SECONDS = 40
CHAT_RETRY_AFTER_SECONDS = '5'
RETRY_MESSAGE = '지금은 답변을 준비하지 못했어요. 잠시 뒤 다시 물어봐 주세요.'
_AREA_KINDS = {'행정리', '법정리', '행정구역', '면', '마을', '권역'}


class _ChatQueue:
    """Manage per-session work on the ASGI event loop."""

    def __init__(self):
        self.active = set()
        self.waiting = {}

    def reserve(self, session):
        if session in self.active or session in self.waiting:
            raise HTTPException(429, '이미 답변을 준비 중이에요. 답변을 받은 뒤 다시 물어봐 주세요.')
        if len(self.active) >= MODEL_CHAT_SLOTS and len(self.waiting) >= CHAT_QUEUE_LIMIT:
            raise HTTPException(429, '요청이 몰렸어요. 잠시 뒤 다시 물어봐 주세요.',
                                headers={'Retry-After': CHAT_RETRY_AFTER_SECONDS})
        turn = asyncio.get_running_loop().create_future()
        self.waiting[session] = turn
        self._advance()
        return turn

    def release(self, session):
        self.waiting.pop(session, None)
        self.active.discard(session)
        self._advance()

    def _advance(self):
        while self.waiting and len(self.active) < MODEL_CHAT_SLOTS:
            first = next(iter(self.waiting))
            self.active.add(first)
            self.waiting.pop(first).set_result(None)

    @property
    def state(self):
        return {'active': len(self.active), 'waiting': len(self.waiting), 'active_limit': MODEL_CHAT_SLOTS,
                'waiting_limit': CHAT_QUEUE_LIMIT, 'wait_limit_seconds': CHAT_QUEUE_WAIT_SECONDS}


async def _read_chat(request):
    host = request.headers.get('host')
    origin = request.headers.get('origin')
    if origin and origin not in (f'https://{host}', f'http://{host}'):
        raise HTTPException(403)
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
        raise HTTPException(415)
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_CHAT_REQUEST_BYTES:
            raise HTTPException(413)
    try:
        obj = json.loads(body, object_pairs_hook=_unique)
        message, persona = obj['message'], obj['persona']
        token = obj.get('context_token')
        if (not isinstance(message, str) or not 0 < len(message.strip()) <= 1000
                or not isinstance(persona, str) or persona not in PERSONA_NAMES
                or (token is not None and (not isinstance(token, str) or len(token) > 256))):
            raise ValueError()
        return message.strip(), persona, token
    except (ValueError, KeyError, TypeError, UnicodeError):
        raise HTTPException(400) from None


async def _watch_disconnect(request, disconnected):
    # The entire request body has been consumed before starting this watcher.
    while (await request.receive())['type'] != 'http.disconnect':
        pass
    disconnected.set()


def create_public_guide(catalog, generator, *, allowed_hosts=('127.0.0.1', 'localhost'),
                        secure_cookie=True, intent_router=None, resident_archive=None,
                        knowledge_graph=None, graph_place_names=(), question_planning='rules', semantic_index=None,
                        contract_trace=None):
    archive_places = ((*resident_archive.place_names.values(),
                       *(row['place'] for row in resident_archive.photo_files.values())) if resident_archive else ())
    graph_places = knowledge_graph.places.values() if knowledge_graph else ()
    ontology = PublicOntology(catalog.records, archive_places=archive_places,
                              graph_places=graph_places, graph_place_names=graph_place_names)
    guide = PublicGuide(catalog, generator, intent_router=intent_router, ontology=ontology,
                        resident_archive=resident_archive, knowledge_graph=knowledge_graph)
    guide.semantic_index = semantic_index
    if resident_archive:
        resident_archive.semantic_index = semantic_index
    catalog_statements = sum(all(ident in catalog.records for ident in row.evidence_ids)
                             for row in knowledge_graph.statements.values()) if knowledge_graph else 0
    presentation = PublicPresentation(guide, ontology)
    planner = None
    artifact_enabled = question_planning == 'artifact'
    contract_enabled = question_planning == 'contract'
    if contract_enabled and not intent_router:
        intent_router = PublicIntentRouter(generator)
        guide.intent_router = intent_router
    if question_planning in ('context', 'hybrid', 'artifact') and intent_router:
        context = PublicPlannerContext(ontology, catalog, resident_archive)
        planner = PublicQuestionModel(guide._generate, context)
    dialogue = DialogueStore(secrets.token_hex(32), ttl_seconds=1800, track_focus=True)
    recorded_stories = set(getattr(catalog, 'recorded_oral_topics', {}).values())
    model_queue = _ChatQueue()

    def release_session(session, work):
        model_queue.release(session)
        if work is not None and not work.cancelled():
            work.exception()

    @asynccontextmanager
    async def lifespan(_app):
        await run_in_threadpool(generator.warmup)
        yield

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts), www_redirect=False)

    @app.middleware('http')
    async def secure_headers(request, call_next):
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = (
            "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        return response

    @app.get('/asan/health')
    def health():
        return {'status': 'ok'}

    @app.get('/asan/api/state')
    async def state(response: Response):
        ready = await run_in_threadpool(generator.backend_ready)
        if not ready:
            response.status_code = 503
        status = {'service_ready': ready, 'scope': 'asan1ri_public_guide',
                  'public_sources': len(catalog.records), 'catalog_sha256': catalog.sha256,
                  'model': generator.model, 'personas': PERSONA_NAMES, 'narration': 'character_direct_v2',
                  'chat_queue': model_queue.state,
                  'response_formats': ['map', 'image', 'table', 'list', 'csv', 'json'],
                  'ontology': {'mode': ontology.semantics, 'places': len(ontology.places),
                               'relations': len(ontology.relations), 'map_points': len(ontology.map_points),
                               'photos': len(ontology.photos), 'output_planning': presentation.planner_mode}}
        if contract_enabled:
            status['ontology']['output_planning'] = 'public_evidence_contract_v2'
            status['question_planning'] = {'mode': 'verified_request_then_retrieval',
                                           'semantic_retrieval': semantic_index is not None}
        if planner:
            status['ontology']['output_planning'] = f'reply_context_v31_{question_planning}'
            status['question_planning'] = {'mode': 'local_model_with_public_candidates',
                                           'semantic_retrieval': semantic_index is not None}
        if artifact_enabled:
            status['ontology']['output_planning'] = 'public_archive_conversion_v1_context'
        if graph := getattr(catalog, 'graph', None):
            status['retrieval'] = {'mode': 'sqlite_graphrag', 'nodes': graph.node_count,
                                   'edges': graph.edge_count}
        if resident_archive:
            status['resident_archive'] = resident_archive.state
        if knowledge_graph:
            status['knowledge_graph'] = dict(knowledge_graph.state, searchable_places=len(ontology.graph_place_ids),
                                             additional_places=len(ontology.graph_only_places),
                                             catalog_statements=catalog_statements)
        return status

    def answer_contract(message, persona, previous):
        from .public_contract_runtime import run_public_contract

        trace_id = secrets.token_hex(12)
        question_digest = sha256(message.encode()).hexdigest()

        def trace(stage, data):
            contract_trace({'trace_id': trace_id, 'question_sha256': question_digest,
                            'persona': persona, 'stage': stage, 'data': data})

        def delegate():
            if intro := guide._intro_reply(message, persona, ''):
                return intro
            scope = intent_router.assess(message)
            _, _, result = guide._apply_scope(message, persona, previous, scope)
            return result

        if scope := assess_scope(message):
            allowed, _, restricted = guide._apply_scope(message, persona, previous, scope)
            if restricted is not None:
                if contract_trace:
                    trace('restricted', {'status': restricted['status']})
                return message, restricted
            if allowed:
                return message, run_public_contract(guide, allowed, persona, previous,
                                                     trace=trace if contract_trace else None, delegate=delegate)
        return message, run_public_contract(guide, message, persona, previous,
                                             trace=trace if contract_trace else None, delegate=delegate)

    def answer_artifact(original, message, persona, previous, plan, compose, interpret):
        resolved = message

        def lookup():
            nonlocal resolved
            if interpret:
                resolved, result = answer_planned(message, persona, previous, plan, compose)
            else:
                options = {'compose': compose} if compose else {}
                resolved, result = guide.answer_request(message, persona, previous, **options)
            return result

        trace_id = secrets.token_hex(12)
        digest = sha256(original.encode()).hexdigest()

        def trace(stage, data):
            contract_trace({'trace_id': trace_id, 'question_sha256': digest,
                            'persona': persona, 'stage': stage, 'data': data})

        result = route_public_artifact(guide, original, previous, lookup, trace=trace if contract_trace else None)
        if contract_trace:
            result = dict(result, _artifact_trace={'trace_id': trace_id, 'question_sha256': digest, 'persona': persona})
        return resolved, result

    def answer_planned(message, persona, previous, plan, compose):
        with intent_router.reuse_classification():
            return answer_with_fallback(message, persona, previous, plan, compose)

    def answer_with_fallback(message, persona, previous, plan, compose):
        if compose and (target := presentation.signed_media_target(plan, previous)):
            place_id, turn = target

            def compose_historical(question, persona, previous, note, immediate):
                return presentation.compose_archive(question, persona, previous, note, immediate, (place_id,))

            return guide.answer_request(message, persona, previous, compose=compose_historical,
                                        archive_reference=ArchiveReference('subject', turn, place_ids=(place_id,)))
        history_needed = (plan.unresolved_media or not plan.places and re.search(
            r'앞|아까|방금|그때|예전에\s*(?:봤|들었|말했)|(?:말한|봤던|들었던)\s*(?:그|곳|자료|기록|표)',
            message))
        if should_bind_archive(message, previous, semantic=bool(history_needed)):
            binding = planner.bind_archive(plan, previous, visit_places=guide.prior_places(previous))
            if binding:
                # A resolved archive reference must survive into retrieval, even when an
                # unconstrained search would otherwise return a plausible answer.
                compose_bound = compose
                if compose and binding.place_ids:
                    def compose_bound(question, persona, previous, note, immediate):
                        return presentation.compose_archive(question, persona, previous, note, immediate,
                                                            binding.place_ids)
                return guide.answer_request(message, persona, previous, compose=compose_bound,
                                            archive_reference=binding)
        baseline = guide.answer_request(message, persona, previous, compose=compose)
        if baseline[1]['status'] not in ('clarification', 'unknown'):
            return baseline
        if plan.unresolved_media:
            return baseline
        decision = planner.interpret(plan, previous, visit_places=guide.prior_places(previous))
        if not decision and not semantic_index:
            return baseline
        if (baseline[1]['status'] == 'clarification'
                and not (decision and (decision.place_id or decision.story_ref))):
            return baseline
        expanded = presentation.supplement(plan, decision)
        if (not semantic_index and decision and decision.binding in ('literal', 'unclear')
                and decision.evidence == 'automatic' and not decision.search_terms
                and (expanded.media, expanded.format) == (plan.media, plan.format)):
            return baseline
        if expanded != plan and (presentation.should_consider(expanded) or expanded.format):
            def compose_planned(question, persona, previous, note, immediate):
                if note:
                    return presentation.compose(question, persona, previous, note, immediate) if compose else None
                return presentation.compose(question, persona, previous, note, immediate, plan=expanded)
        else:
            compose_planned = compose
        story_turn = planner.context.resolve_story(previous, decision.story_ref) if decision and decision.story_ref else None
        revised = guide.answer_request(message, persona, previous, compose=compose_planned,
                                       interpretation=decision, story_turn=story_turn,
                                       semantic_fallback=semantic_index is not None)
        return revised if revised[1]['status'] == 'answer' else baseline

    @app.get('/asan/')
    def index():
        return FileResponse(STATIC / 'index.html', media_type='text/html; charset=utf-8')

    @app.get('/asan/guide-assets/{name}')
    def asset(name: str):
        if name not in ('guide.css', 'guide.js'):
            raise HTTPException(404)
        return FileResponse(STATIC / name)

    @app.get('/asan/maps/{name}')
    def map_asset(name: str):
        if name != MAP_ASSET:
            raise HTTPException(404)
        return FileResponse(STATIC / 'maps' / name, media_type='image/png')

    @app.get('/asan/images/{name}')
    def photo_asset(name: str):
        if resident_archive and name in resident_archive.photo_files:
            return FileResponse(resident_archive.images / name, media_type='image/jpeg')
        if name not in PHOTO_FILES:
            raise HTTPException(404)
        return FileResponse(STATIC / 'images' / name, media_type='image/jpeg')

    @app.get('/asan/archive/e/{ident}', response_class=HTMLResponse)
    def interview_evidence(ident: str):
        if not resident_archive or ident not in resident_archive.records:
            raise HTTPException(404)
        return resident_archive.evidence_html(resident_archive.records[ident])

    @app.post('/asan/api/chat')
    async def chat(request: Request, response: Response):
        try:
            message, persona, token = await _read_chat(request)
        except ClientDisconnect:
            return Response(status_code=204)
        session = request.cookies.get(SESSION_COOKIE, '')
        if not session or len(session) != 43:
            session = secrets.token_urlsafe(32)
        previous = dialogue.read(token, session, persona)
        if previous is None:
            token = None
        original = message
        if not contract_enabled:
            message = guide.resume_visit(guide.active_question(message), previous)
        plan = presentation.plan(message, previous)
        fmt = plan.format
        restricted = assess_scope(original)
        artifact_request = artifact_enabled and artifact_candidate(original)
        route_artifact = artifact_request and not restricted
        reformat = bool(not contract_enabled and not artifact_request and fmt and not restricted and referring_to_previous_answer(message))
        compose = presentation.compose if presentation.should_consider(plan) else None
        interpret = bool(planner and not restricted and not reformat
                         and (should_bind_archive(original, previous)
                              or len(plan.places) <= 1 and (not plan.places or previous or plan.unresolved_media))
                         and not guide._intro_reply(message, persona, ''))
        if restricted and not intent_router:
            compose = None
        result = None
        scope_note = ''
        if reformat:
            if previous and previous['memory_ids']:
                turn = next(turn for turn in reversed(previous['turns']) if turn['memory_ids'])
                sources = citations_for({**catalog.records, **BOOK_SOURCES}, turn['memory_ids'])
                if resident_archive:
                    sources.extend(resident_archive.citation(resident_archive.records[ident])
                                   for ident in turn['memory_ids'] if ident in resident_archive.records)
                    sources.extend(project_photo_citation(photo) for photo in resident_archive.photo_files.values()
                                   if photo['id'] in turn['memory_ids'])
                result = {'status': 'answer', 'message': turn['assistant'], 'sources': sources,
                          'retrieved_source_ids': [source['id'] for source in sources]}
                by_id = {source['id']: source for source in sources}
                if items := turn.get('archive_items'):
                    result['answer_items'] = [
                        {'label': item['label'], 'text': item['text'],
                         'sources': [by_id[ident] for ident in item['source_ids'] if ident in by_id]}
                        for item in items
                    ]
                if table := turn.get('answer_table'):
                    result['_table'] = table
            else:
                result = {'status': 'clarification', 'message': '어떤 내용을 정리할까요? 먼저 궁금한 내용을 물어봐 주세요.',
                          'sources': [], 'retrieved_source_ids': []}
        if not contract_enabled and result is None and compose and not plan.explanation and not intent_router:
            result = compose(message, persona, previous, plan=plan)
        if not route_artifact and not contract_enabled and result is None and previous and not compose and not fmt and not restricted:
            result = guide.signed_record_boundary(message, previous)
        if not route_artifact and not contract_enabled and result is None and not compose and not interpret:
            message, scope_note, result = guide.prepare_answer(message, persona, previous)
        if result is None:
            turn = model_queue.reserve(session)
            clock = asyncio.get_running_loop().time
            enqueued = clock()
            was_queued = not turn.done()
            disconnected = Event()
            watcher = asyncio.create_task(_watch_disconnect(request, disconnected))
            work = None
            try:
                if was_queued:
                    done, _ = await asyncio.wait((turn, watcher), timeout=CHAT_QUEUE_WAIT_SECONDS,
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if disconnected.is_set():
                        return Response(status_code=204)
                    if turn not in done:
                        raise HTTPException(503, '대기 시간이 길어졌어요. 잠시 뒤 다시 물어봐 주세요.',
                                            headers={'Retry-After': CHAT_RETRY_AFTER_SECONDS})
                wait_ms = (clock() - enqueued) * 1000 if was_queued else 0
                marker = REQUEST_DISCONNECTED.set(disconnected)
                try:
                    if contract_enabled:
                        task = run_in_threadpool(answer_contract, original, persona, previous)
                    elif route_artifact:
                        task = run_in_threadpool(answer_artifact, original, message, persona, previous,
                                                 plan, compose, interpret)
                    elif interpret:
                        task = run_in_threadpool(answer_planned, message, persona, previous, plan, compose)
                    else:
                        options = {'compose': compose} if compose else {}
                        task = run_in_threadpool(guide.answer_request, message, persona, previous, scope_note, **options)
                    work = asyncio.create_task(task)
                finally:
                    REQUEST_DISCONNECTED.reset(marker)
                message, result = await asyncio.shield(work)
                queue_label = 'queued' if was_queued else 'immediate'
                response.headers['Server-Timing'] = f'chat_queue;dur={wait_ms:.1f};desc="{queue_label}"'
            except RequestDisconnected:
                return Response(status_code=204)
            except ValueError:
                if disconnected.is_set():
                    return Response(status_code=204)
                raise HTTPException(503, RETRY_MESSAGE) from None
            except asyncio.CancelledError:
                disconnected.set()
                raise
            finally:
                watcher.cancel()
                try:
                    with suppress(asyncio.CancelledError):
                        await watcher
                finally:
                    if work is None or work.done():
                        release_session(session, work)
                    else:
                        # Cancellation of the ASGI task cannot stop a blocking model call.
                        work.add_done_callback(lambda finished: release_session(session, finished))
            if disconnected.is_set():
                return Response(status_code=204)
        if message != original:
            fmt = presentation.plan(message, previous).format or fmt
        artifact_trace = result.pop('_artifact_trace', None)
        fmt = result.pop('_format', fmt)
        if not isinstance(result.get('message'), str) or not result['message'].strip():
            # The signed dialogue cannot store an empty answer.
            result = guide._result('unknown', '공개 자료에서 그 내용을 확인하기 어려워요.')
        if not contract_enabled:
            result = guide.enforce_source_limit(original, result)
        result.pop('_body_source_ids', None)
        if not artifact_request and not contract_enabled and fmt and (card := format_reply(result, fmt)):
            result.setdefault('cards', []).append(card)
        table = result.pop('_table', None)
        recorded_story_question = result.pop('_recorded_story_question', False) and not restricted
        place_ids = result.pop('_place_ids', ())
        resolved = guide.requested_places(message)
        if not place_ids and len(resolved) == 1 and not restricted:
            place_ids = resolved
        prior_places = guide.prior_places(previous)
        has_media = plan.media or any(card.get('type') in ('image', 'map') for card in result.get('cards', ()))
        snapshot_only = result.pop('_artifact_snapshot_only', False)
        artifact_failed = result.pop('_artifact_failed', False) is True and route_artifact
        if artifact_failed:
            token = dialogue.append(session, persona, token, original, result['message'][:1200], [],
                                    contract_status=result['status'], contract_snapshot_only=True)
        elif contract_enabled:
            items = result.pop('_contract_saved_items', ())
            ids = [source['id'] for source in result['sources'][:PUBLIC_TURN_SOURCE_LIMIT]]
            token = dialogue.append(session, persona, token, original, result['message'][:1200], ids,
                                    place_ids=tuple(place_ids)[:16] if not restricted else (),
                                    contract_status=result['status'], contract_items=items)
        elif result['status'] == 'answer' and not reformat and not snapshot_only:
            used = result['sources'][:PUBLIC_TURN_SOURCE_LIMIT]
            ids = [source['id'] for source in used]
            subject_ids = [source['id'] for source in used if source.get('kind') != 'archive_example']
            if not place_ids and not restricted:
                place_ids = ontology.cited_places(subject_ids)
            place_is_area = bool(place_ids) and all(ontology.places[ident].kind in _AREA_KINDS for ident in place_ids)
            options = {'place_ids': place_ids} if place_ids else {}
            if place_is_area:
                options['place_is_area'] = True
            if resident_archive and any(ident in resident_archive.records for ident in subject_ids):
                options['story_kind'] = 'resident'
            elif subject_ids and (recorded_stories.intersection(subject_ids) or story_intent(message)):
                options['story_kind'] = 'catalog'
            elif (place_is_area and not has_media
                  and any(ontology.places[ident].kind not in _AREA_KINDS for ident in prior_places)):
                # A wider-area statistic or registry answer need not replace a visit destination.
                options = {}
            if options.get('story_kind') and (guide.recalling_story(original)
                                              or recorded_story_question and not has_media):
                options['preserve_place'] = True
            if trace := result.get('knowledge_graph'):
                options['graph_statement_ids'] = trace['statement_ids'][:16]
            photo_paths = {card['image_url'] for card in result.get('cards', ()) if card.get('type') == 'image'}
            if photo_paths:
                photos = [photo.place_evidence_id for photo in ontology.photos.values()
                          if '/asan/images/' + photo.filename in photo_paths]
                if resident_archive:
                    photos.extend(photo['id'] for photo in resident_archive.photo_files.values()
                                  if '/asan/images/' + photo['filename'] in photo_paths)
                if photos:
                    options['photo_ids'] = photos[:16]
            if subject_ids != ids:
                options['archive_source_ids'] = subject_ids
            if items := result.get('answer_items'):
                options['archive_items'] = [
                    {'label': item['label'], 'text': item['text'],
                     'source_ids': [source['id'] for source in item['sources']]}
                    for item in items
                ]
            if table:
                options['answer_table'] = table
            if artifact_enabled:
                options['contract_status'] = result['status']
                options['contract_items'] = result.pop('_contract_saved_items', ())
            token = dialogue.append(session, persona, token, message, result['message'][:1200], ids, **options)
        elif (result['status'] == 'unknown' and len(place_ids) == 1 and not restricted and not recorded_story_question
              and place_ids != prior_places):
            token = dialogue.append(session, persona, token, message, result['message'][:1200], [],
                                    reset_memory=True, place_ids=place_ids,
                                    contract_status=result['status'] if artifact_enabled else None)
        elif artifact_enabled:
            items = result.pop('_contract_saved_items', ())
            ids = [source['id'] for source in result['sources'][:PUBLIC_TURN_SOURCE_LIMIT]]
            token = dialogue.append(session, persona, token, original, result['message'][:1200], ids,
                                    contract_status=result['status'], contract_items=items,
                                    contract_snapshot_only=True)
        if artifact_trace:
            contract_trace(dict(artifact_trace, stage='artifact.response', data={
                'status': result['status'], 'sources': [item['id'] for item in result['sources']],
                'artifacts': [item for item in result.get('cards', ()) if item['type'] in ('download', 'list', 'table')],
            }))
        result['context_token'] = token
        result['generation'] = {'provider': 'local', 'requested_model': generator.model}
        response.set_cookie(SESSION_COOKIE, session, httponly=True, secure=secure_cookie,
                            samesite='strict', path='/asan/', max_age=1800)
        return result

    return app


def load_public_knowledge_graph(catalog_path, catalog, resident_archive):
    graph_path = catalog_path.with_name('public-knowledge-graph.json')
    places_path = catalog_path.with_name('public-knowledge-places.json')
    if not graph_path.exists() and not places_path.exists():
        return None, ()
    if not resident_archive or not graph_path.is_file() or not places_path.is_file():
        raise ValueError('incomplete public knowledge graph release')
    graph = PublicKnowledgeGraph(graph_path, {**catalog.records, **resident_archive.records},
                                 catalog_sha256=catalog.sha256, archive_sha256=resident_archive.sha256)
    if places_path.stat().st_size > 65_536:
        raise ValueError('invalid graph place review')
    manifest = json.loads(places_path.read_bytes(), object_pairs_hook=_unique)
    if (not isinstance(manifest, dict) or set(manifest) != {'schema_version', 'graph_sha256', 'names'}
            or type(manifest['schema_version']) is not int or manifest['schema_version'] != 1
            or manifest['graph_sha256'] != graph.sha256 or not isinstance(manifest['names'], list)
            or not manifest['names'] or not all(isinstance(name, str) for name in manifest['names'])):
        raise ValueError('invalid graph place review')
    names = frozenset(manifest['names'])
    graph_names = {alias for place in graph.places.values() for alias in (place.name, *place.aliases)}
    if len(names) != len(manifest['names']) or not names <= graph_names:
        raise ValueError('unrecognized place in graph place review')
    return graph, names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--graph-db', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-port', type=int, required=True)
    parser.add_argument('--port', type=int, default=8820)
    parser.add_argument('--public-host')
    parser.add_argument('--question-planning', choices=('rules', 'context', 'hybrid', 'contract', 'artifact'),
                        default='context')
    parser.add_argument('--contract-trace', type=Path)
    parser.add_argument('--embedding-port', type=int)
    args = parser.parse_args()
    hosts = ['127.0.0.1', 'localhost']
    if args.public_host:
        if '*' in args.public_host or '/' in args.public_host or ':' in args.public_host:
            parser.error('public host must be an exact hostname')
        hosts.append(args.public_host)
    catalog = PublicCatalog(args.catalog, graph_db=args.graph_db)
    archive_path = args.catalog.with_name('resident-archive.json')
    resident_archive = ResidentArchive(archive_path) if archive_path.exists() else None
    knowledge_graph, graph_place_names = load_public_knowledge_graph(args.catalog, catalog, resident_archive)
    semantic_index = None
    if args.question_planning == 'hybrid':
        from .public_semantic import LlamaCppEmbedding, PublicSemanticIndex, public_documents

        if not args.embedding_port:
            parser.error('hybrid mode requires a local embedding port')
        semantic_index = PublicSemanticIndex.load(args.catalog.with_name('public-semantic.npz'),
                                                  public_documents(catalog, resident_archive),
                                                  LlamaCppEmbedding(args.embedding_port))
    trace = None
    if args.contract_trace:
        if args.public_host or args.question_planning not in ('contract', 'artifact'):
            parser.error('contract traces require a loopback contract experiment')
        try:
            os.close(os.open(args.contract_trace, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        except OSError as exc:
            parser.error(f'cannot create the trace file: {exc}')
        trace_lock = Lock()

        def trace(event):
            with trace_lock, args.contract_trace.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + '\n')
    generator = LlamaCppGenerator({'port': args.model_port, 'model': args.model})
    app = create_public_guide(catalog, generator, allowed_hosts=hosts,
                              secure_cookie=bool(args.public_host), intent_router=PublicIntentRouter(generator),
                              resident_archive=resident_archive, knowledge_graph=knowledge_graph,
                              graph_place_names=graph_place_names, question_planning=args.question_planning,
                              semantic_index=semantic_index, contract_trace=trace)
    uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False, proxy_headers=False)


if __name__ == '__main__':
    main()
