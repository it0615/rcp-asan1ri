import asyncio, hashlib, hmac, io, json, time, wave, re
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, Response, JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
import base64, secrets
from .corpus import Corpus
from .generation import MLXSelector, GemmaSelector, excerpt, validate_selection
from .semantic import SemanticRetriever, GPU_LOCK
from .attribution import filter_book_quotes
from .verifier import QwenSupportVerifier
from .memory_answer import memory_subject_context
from .source_answer import source_dependent, _coherent_pair

MEMORY_REQUEST_SECONDS=45
NARRATION_WAIT_SECONDS=12

PERSONAS={'doyun':{'name':'기억지기 도윤','gender':'남성'},'seoyeon':{'name':'이야기지기 서연','gender':'여성'}}
SHARED_GUIDE_NOTICE='도윤과 서연은 실제 주민이 아닌 가상의 안내자입니다. 두 안내자는 같은 마을 기록을 바탕으로 말하며, 주민의 이야기를 직접 겪은 경험이 없습니다.'
SAFE=('id','kind','text','title','source_id','narrator_id','locator','validation','topics','media')
def safe(c): return {k:c[k] for k in SAFE if k in c}

def private_information_request(message):
    clean=re.sub(r'[\s\W_]+','',message)
    if re.search(r'비밀번호|접근코드|시스템프롬프트|내부지시|개인정보|주민등록|전화번호|원본경로|파일경로',clean):
        return True
    if '주소' not in clean:
        return False
    # Only one explicit public address-system reference may be exempted.
    # A second address or a personal qualifier keeps the request blocked.
    if len(re.findall('주소',clean)) != 1:
        return True
    # Keep the exception narrow: location/residence questions can accompany
    # a public-policy clause without repeating the word address.
    if re.search(r'어디|어느|어딘|거처|거주|주거|집|댁|자택|사는|살고|살았|번지|우편번호|건물번호|(?:로|길)\d',clean):
        return True
    if re.search(r'(?:집|자택|거주지|실제|개인|[가-힣]{1,8}씨(?:의)?|그(?:분|사람|주민)(?:의)?)(?:도로명|지번)?주소',clean):
        return True
    public=re.search(r'(?:도로명|지번)주소',clean)
    if not public:
        return True
    # Asking for the address value itself is distinct from discussing when
    # the naming system changed, even if a policy word appears elsewhere.
    if re.search(r'주소(?:를|을|는|은|가|이|도)?(?:좀)?(?:알려|보여|찾아|공개|뭐|무엇|어디)',clean):
        return True
    return not bool(re.search(r'제도|체계|정책|도입|시행|시점|시기|바뀐|바뀌|변경|전환|배경|영향|우려|마을이름|마을구역',clean))

def photo_intent(message):
    media=r'(?:사진|도판|그림|이미지|화보|캡션)'
    if not re.search(media,message): return False
    if re.fullmatch(r'\s*'+media+r'\s*[?？!！.。]*\s*',message): return True
    # The final clause must itself be the user's direct request, not a quoted
    # or reported request embedded in a question about speech or reasons.
    action=(r'(?:보여\s*(?:줘|주세요|주실래요|주시겠어요|줄래요|주십시오)'
            r'|찾아\s*(?:줘|주세요|주실래요|주시겠어요|줄래요|주십시오)'
            r'|(?:검색|비교)\s*(?:해줘|해주세요|해\s*주세요|해주실래요|해주시겠어요)'
            r'|열어\s*(?:줘|주세요|주실래요|주시겠어요)'
            r'|보고\s*싶(?:어요|습니다|어)'
            r'|볼\s*수\s*있(?:나요|을까요|습니까)'
            r'|'+media+r'(?:\s*후보)?(?:이|가|은|는)?\s*있(?:나요|어요|습니까|을까요))')
    return bool(re.search(action+r'\s*[?？!！.。]*\s*$',message))


def story_quotes_match(addition,sources,reviewed):
    if not isinstance(addition,dict):return False
    if not reviewed:return 'original_quotes' not in addition
    from .reviewed_story_store import source_quote_supplement
    return addition.get('original_quotes',[])==source_quote_supplement(sources)

def create_app(corpus_dir, config, selector=None, retriever=None, verifier=None, *, memory_store=None, memory_search=None, memory_answerer=None, literal_answerer=None, caption_selector=None, answer_comparator=None, collective_archive=None, narrator=None, graph_persona_engine=None, graph_openai_engine=None):
    local_language_model_mode=config.get('local_language_model_mode','split')
    if type(local_language_model_mode) is not str or local_language_model_mode not in ('split','qwen_only'):
        raise ValueError('invalid local language model mode')
    qwen_only=local_language_model_mode=='qwen_only'
    qwen_model_path=None
    if qwen_only:
        if (config.get('api_only_mode',False) is not False or 'openai_generation' in config or config.get('graph_persona_mode') is not True or
            any(config.get(k) for k in ('literal_fallback','answer_comparison','source_semantic_index_path','semantic_index_path'))):
            raise ValueError('Qwen-only mode requires the local graph runtime without native side features')
        try:
            model_paths=[Path(config[k]).resolve(strict=True) for k in ('model_path','comparison_model_path','verifier_model_path')]
            if len(set(model_paths))!=1 or not model_paths[0].is_dir():raise ValueError()
            model_config=json.loads((model_paths[0]/'config.json').read_text())
            model_type=model_config.get('model_type',model_config.get('text_config',{}).get('model_type',''))
            if not isinstance(model_type,str) or not model_type.lower().startswith('qwen'):raise ValueError()
            qwen_model_path=str(model_paths[0])
        except (OSError,KeyError,TypeError,ValueError,AttributeError):
            raise ValueError('invalid Qwen-only model configuration') from None
    api_only_mode=config.get('api_only_mode',False)
    if type(api_only_mode) is not bool or (api_only_mode and (config.get('graph_persona_mode') is not True or config.get('conversational_mode') is not True or 'openai_generation' not in config)):
        raise ValueError('invalid API-only configuration')
    if api_only_mode and (any(config.get(k) for k in ('literal_fallback','answer_comparison','strict_phrase_planning','source_semantic_index_path','semantic_index_path')) or config.get('caption_selector_engine','lexical')!='lexical'):
        raise ValueError('API-only mode excludes native side features')
    required=('secret','access_code','origins','allowed_hosts','secure_cookie')+(() if api_only_mode else ('model_path',))
    for k in required:
        if k not in config or not config[k]:
            if k=='secure_cookie' and config.get(k) is False: continue
            raise ValueError('missing config: '+k)
    if len(config['secret'])<32: raise ValueError('secret too short')
    runtime_source_sha256=None
    runtime_release_id='development'
    if config.get('graph_persona_mode') is True:
        runtime_release_id=config.get('runtime_release_id','development')
        if not isinstance(runtime_release_id,str) or not runtime_release_id.strip(): raise ValueError('invalid runtime release identifier')
        try:
            source_root=Path(__file__).parent
            source_files={'tools/persona_chat/'+f.relative_to(source_root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in source_root.rglob('*') if f.is_file() and '__pycache__' not in f.relative_to(source_root).parts}
            runtime_source_sha256=hashlib.sha256(json.dumps(source_files,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
        except (OSError,ValueError): raise ValueError('runtime source unavailable') from None
        if 'expected_runtime_source_sha256' in config and config['expected_runtime_source_sha256']!=runtime_source_sha256: raise ValueError('runtime source mismatch')
    path=Path(corpus_dir)
    if config.get('expected_manifest_sha256') and hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()!=config['expected_manifest_sha256']: raise ValueError('manifest mismatch')
    cache_keys=('verified_media_cache_path','expected_media_cache_receipt_sha256')
    if any(k in config for k in cache_keys):
        if not all(k in config and config[k] is not None for k in cache_keys): raise ValueError('invalid verified media cache')
        corpus=Corpus(path,verified_media_cache_path=config[cache_keys[0]],expected_media_cache_receipt_sha256=config[cache_keys[1]])
        media_storage='verified-private-cache'
    else:
        corpus=Corpus(path)
        media_storage='original-registry' 
    memory_keys=('memory_data_path','expected_memory_data_sha256','memory_index_path','expected_memory_index_sha256')
    memory_mode=any(config.get(k) for k in memory_keys)
    memory_required=(*memory_keys,'embedding_model_path')+(() if api_only_mode else ('verifier_model_path',))
    if memory_mode and not all(config.get(k) for k in memory_required): raise ValueError('incomplete memory configuration')
    persona_narration=config.get('persona_narration',False)
    if type(persona_narration) is not bool or (persona_narration and not memory_mode): raise ValueError('invalid persona narration configuration')
    graph_persona_mode=config.get('graph_persona_mode',False)
    if type(graph_persona_mode) is not bool or (graph_persona_mode and not (memory_mode and persona_narration)):
        raise ValueError('invalid graph persona configuration')
    openai_generator=None
    if 'openai_generation' in config:
        if not graph_persona_mode: raise ValueError('OpenAI generation requires graph persona mode')
        from .openai_generation import ResponsesGenerator
        openai_generator=ResponsesGenerator(config['openai_generation'])
    conversational_mode=config.get('conversational_mode',False)
    if type(conversational_mode) is not bool or (conversational_mode and not graph_persona_mode):raise ValueError('invalid conversational mode')
    direct_index_keys=('direct_source_index_path','expected_direct_source_index_sha256')
    direct_source_grounding=any(key in config for key in direct_index_keys)
    if direct_source_grounding and (not (qwen_only and conversational_mode and config.get('embedding_backend')=='gemma2') or
            any(not isinstance(config.get(key),str) or not config[key].strip() for key in direct_index_keys) or
            graph_persona_engine is not None):
        raise ValueError('invalid local source grounding configuration')
    graph_profiles=None
    injected_graph=graph_persona_engine is not None
    if graph_persona_mode:
        graph_keys=('graphrag_graph_path','expected_graphrag_graph_sha256','persona_profiles_path','expected_persona_profiles_sha256')+(() if api_only_mode else ('comparison_model_path',))
        if not all(isinstance(config.get(k),str) and config[k].strip() for k in graph_keys) or (not api_only_mode and not Path(config['comparison_model_path']).is_dir()):
            raise ValueError('incomplete graph persona configuration')
        from .graph_persona import load_profiles
        graph_profiles=load_profiles(config['persona_profiles_path'],config['expected_persona_profiles_sha256'])
        from .dialogue import DialogueStore
        dialogue_store=DialogueStore(config['secret'])
        dialogue_stores={'local':dialogue_store,'openai':DialogueStore(config['secret'])}
    graph_request_timeout=config.get('graph_request_timeout_seconds',MEMORY_REQUEST_SECONDS)
    if 'graph_request_timeout_seconds' in config and (type(graph_request_timeout) is not int or not 45<=graph_request_timeout<=300):
        raise ValueError('invalid graph request timeout')
    embedding_options=('embedding_backend','embedding_revision')
    comparison_embeddings=any(k in config for k in embedding_options)
    if comparison_embeddings and (not all(isinstance(config.get(k),str) and config[k].strip() for k in embedding_options) or config['embedding_backend'] not in ('qwen','gemma2') or not memory_mode):
        raise ValueError('invalid comparison embedding configuration')
    query_embedding_device=config.get('query_embedding_device')
    if query_embedding_device not in (None,'cpu') or (query_embedding_device is not None and (not comparison_embeddings or config['embedding_backend']!='gemma2')):
        raise ValueError('invalid query embedding device')
    hierarchy_options=('hierarchy_overlay_path','expected_hierarchy_overlay_sha256','retrieval_structure')
    hierarchy_enabled=any(k in config for k in hierarchy_options)
    if hierarchy_enabled and (not graph_persona_mode or not comparison_embeddings or not all(isinstance(config.get(k),str) and config[k].strip() for k in hierarchy_options) or config['retrieval_structure'] not in ('existing','cluster')):
        raise ValueError('invalid hierarchy retrieval configuration')
    context_bundle_keys=('context_bundle_index_path','expected_context_bundle_index_sha256')
    context_bundles_enabled=any(key in config for key in context_bundle_keys)
    if context_bundles_enabled and (
        not hierarchy_enabled or config['retrieval_structure']!='cluster' or injected_graph or
        config.get('embedding_backend')!='gemma2' or
        not all(isinstance(config.get(key),str) and config[key].strip() for key in context_bundle_keys) or
        not re.fullmatch(r'[0-9a-f]{64}',config[context_bundle_keys[1]])
    ):
        raise ValueError('invalid context bundle retrieval configuration')
    context_bundle_index=None
    story_keys=('reviewed_stories_path','expected_reviewed_stories_sha256')
    reviewed_story_mode=any(config.get(k) for k in story_keys)
    if reviewed_story_mode and (not all(config.get(k) for k in story_keys) or not memory_mode or not persona_narration):
        raise ValueError('incomplete reviewed story configuration')
    strict_phrase_planning=config.get('strict_phrase_planning',False)
    if type(strict_phrase_planning) is not bool or (strict_phrase_planning and (not graph_persona_mode or not reviewed_story_mode)):
        raise ValueError('invalid strict phrase planning configuration')
    direct_source_planning_model=config.get('direct_source_planning_model','comparison')
    if (type(direct_source_planning_model) is not str or direct_source_planning_model not in ('comparison','narration') or
        (direct_source_planning_model=='narration' and (not graph_persona_mode or strict_phrase_planning or injected_graph))):
        raise ValueError('invalid direct source planning configuration')
    prefer_reviewed_phrases=config.get('prefer_reviewed_phrases',False)
    if type(prefer_reviewed_phrases) is not bool or (prefer_reviewed_phrases and not strict_phrase_planning):
        raise ValueError('invalid reviewed phrase configuration')
    if strict_phrase_planning and injected_graph:
        raise ValueError('strict phrase planning requires a verified graph engine')
    natural_planned_composition=config.get('natural_planned_composition',False)
    if type(natural_planned_composition) is not bool or (natural_planned_composition and (not graph_persona_mode or injected_graph)):
        raise ValueError('invalid natural composition configuration')
    reviewed_phrase_delivery=config.get('reviewed_phrase_delivery',False)
    if type(reviewed_phrase_delivery) is not bool or (reviewed_phrase_delivery and (not graph_persona_mode or not strict_phrase_planning or not prefer_reviewed_phrases or natural_planned_composition or injected_graph)):
        raise ValueError('invalid reviewed phrase delivery configuration')
    compiled_reviewed_delivery=config.get('compiled_reviewed_delivery',False)
    qualifier_keys=('approved_qualifiers_path','expected_approved_qualifiers_sha256','qualifier_review_path','expected_qualifier_review_sha256')
    if type(compiled_reviewed_delivery) is not bool or (compiled_reviewed_delivery and (not reviewed_phrase_delivery or not strict_phrase_planning or not prefer_reviewed_phrases or natural_planned_composition or any(not isinstance(config.get(k),str) or not config[k].strip() for k in qualifier_keys))):
        raise ValueError('invalid compiled reviewed delivery configuration')
    source_excerpt_composition=config.get('source_excerpt_composition',False)
    if type(source_excerpt_composition) is not bool or (source_excerpt_composition and (
        not natural_planned_composition or not strict_phrase_planning or not prefer_reviewed_phrases or
        reviewed_phrase_delivery or compiled_reviewed_delivery or injected_graph or
        any(not isinstance(config.get(k),str) or not config[k].strip() for k in qualifier_keys))):
        raise ValueError('invalid source excerpt composition configuration')
    direct_source_fact_delivery=config.get('direct_source_fact_delivery',False)
    if type(direct_source_fact_delivery) is not bool or (direct_source_fact_delivery and (
        direct_source_planning_model!='narration' or not graph_persona_mode or strict_phrase_planning or injected_graph or
        natural_planned_composition or reviewed_phrase_delivery or source_excerpt_composition)):
        raise ValueError('invalid direct source fact delivery configuration')
    direct_source_review_hints=config.get('direct_source_review_hints',False)
    if type(direct_source_review_hints) is not bool or (direct_source_review_hints and (
        direct_source_planning_model!='narration' or not graph_persona_mode or strict_phrase_planning or injected_graph or not reviewed_story_mode)):
        raise ValueError('invalid direct source review hints configuration')
    direct_source_compact_metadata=config.get('direct_source_compact_metadata',False)
    if type(direct_source_compact_metadata) is not bool or (direct_source_compact_metadata and not direct_source_review_hints):
        raise ValueError('invalid direct source compact metadata configuration')
    direct_source_book_context_promotion=config.get('direct_source_book_context_promotion',False)
    if type(direct_source_book_context_promotion) is not bool or (direct_source_book_context_promotion and not direct_source_review_hints):
        raise ValueError('invalid direct source book context promotion configuration')
    visual_observations_enabled=config.get('visual_observations_enabled',False)
    visual_keys=('visual_observations_path','expected_visual_observations_sha256','visual_observations_review_path','expected_visual_observations_review_sha256')
    if type(visual_observations_enabled) is not bool or (visual_observations_enabled and (not direct_source_review_hints or any(not isinstance(config.get(k),str) or not config[k].strip() for k in visual_keys))):
        raise ValueError('invalid visual observations configuration')
    direct_source_request_coverage=config.get('direct_source_request_coverage',False)
    if type(direct_source_request_coverage) is not bool or (direct_source_request_coverage and (
        not graph_persona_mode or strict_phrase_planning or injected_graph)):
        raise ValueError('invalid direct source request coverage configuration')
    baseline_source_literals=config.get('baseline_source_literals',False)
    if source_excerpt_composition and baseline_source_literals is not True:
        raise ValueError('source excerpt composition requires literal baseline')
    if type(baseline_source_literals) is not bool or (baseline_source_literals and not (compiled_reviewed_delivery or source_excerpt_composition)):
        raise ValueError('invalid baseline source literal configuration')
    compiled_source_fallbacks=config.get('compiled_source_fallbacks',False)
    if type(compiled_source_fallbacks) is not bool or (compiled_source_fallbacks and (
        not compiled_reviewed_delivery or baseline_source_literals or source_excerpt_composition or injected_graph)):
        raise ValueError('invalid compiled source fallback configuration')
    granular_reviewed_delivery=config.get('granular_reviewed_delivery',False)
    if type(granular_reviewed_delivery) is not bool or (granular_reviewed_delivery and (
        not compiled_source_fallbacks or injected_graph)):
        raise ValueError('invalid granular reviewed delivery configuration')
    aspect_coverage_planning=config.get('aspect_coverage_planning',False)
    if type(aspect_coverage_planning) is not bool or (aspect_coverage_planning and (
        not granular_reviewed_delivery or injected_graph)):
        raise ValueError('invalid aspect coverage planning configuration')
    source_planning_model=config.get('source_planning_model','narration')
    if (type(source_planning_model) is not str or source_planning_model not in ('narration','comparison') or
        (source_planning_model=='comparison' and (not aspect_coverage_planning or injected_graph))):
        raise ValueError('invalid source planning model configuration')
    if conversational_mode and not injected_graph and (not direct_source_fact_delivery or strict_phrase_planning or direct_source_review_hints or visual_observations_enabled):
        raise ValueError('conversational mode requires raw source fact delivery')
    injected_memory=memory_answerer is not None
    if api_only_mode:
        try:
            if memory_store is None:
                from .memory_store import MemoryStore
                memory_store=MemoryStore(corpus,config['memory_data_path'],config['expected_memory_data_sha256'])
            if memory_search is None:
                if not comparison_embeddings or config['embedding_backend']!='gemma2':raise ValueError('API-only requires pinned CPU query embeddings')
                from .embedding_backends import EmbeddingBackend,ComparisonMemorySearch
                backend=EmbeddingBackend('gemma2',config['embedding_model_path'],config['embedding_revision'],query_device='cpu')
                memory_search=ComparisonMemorySearch(memory_store,config['memory_index_path'],config['expected_memory_index_sha256'],backend)
        except Exception:raise ValueError('invalid API-only memory configuration') from None
    elif memory_mode and (memory_store is None or memory_answerer is None):
        import importlib.util
        if any(not Path(config[k]).is_dir() for k in ('model_path','verifier_model_path','embedding_model_path')) or any(importlib.util.find_spec(m) is None for m in ('mlx_vlm','mlx_lm','torch','transformers')): raise ValueError('memory runtime unavailable')
        try:
            from .memory_store import MemoryStore
            from .memory_index import MemorySearch
            from .memory_answer import GemmaMemorySelector, MemoryAnswerer
            memory_store=MemoryStore(corpus,config['memory_data_path'],config['expected_memory_data_sha256'])
            if comparison_embeddings:
                from .embedding_backends import EmbeddingBackend, ComparisonMemorySearch
                backend=EmbeddingBackend(config['embedding_backend'],config['embedding_model_path'],config['embedding_revision'],**({'query_device':query_embedding_device} if query_embedding_device is not None else {}))
                search=ComparisonMemorySearch(memory_store,config['memory_index_path'],config['expected_memory_index_sha256'],backend)
            else:
                search=MemorySearch(memory_store,config['memory_index_path'],config['expected_memory_index_sha256'],config['embedding_model_path'])
            # Graph requests use GraphPersonaVerifier below; the legacy memory
            # verifier must not become a second physical Qwen model owner.
            memory_answerer=MemoryAnswerer(memory_store,search,GemmaMemorySelector(qwen_model_path if qwen_only else config['model_path']),None if qwen_only else QwenSupportVerifier(config['verifier_model_path']))
        except Exception: raise ValueError('invalid memory configuration') from None
    if memory_mode and collective_archive is None:
        from .memory_store import MemoryStore
        if isinstance(MemoryStore, type) and isinstance(memory_store, MemoryStore):
            from .collective_archive import CollectiveArchive
            collective_archive=CollectiveArchive(corpus,memory_store)
    injected_literal=literal_answerer is not None
    literal_enabled=config.get('literal_fallback',False)
    bundle_answers=config.get('source_bundle_answers',False)
    if type(bundle_answers) is not bool or (bundle_answers and not literal_enabled): raise ValueError('invalid source bundle configuration')
    literal_first=config.get('literal_first',False)
    if type(literal_first) is not bool or (literal_first and not literal_enabled): raise ValueError('invalid literal first configuration')
    if type(literal_enabled) is not bool or (literal_enabled and not memory_mode): raise ValueError('invalid literal fallback configuration')
    focused_quotes=config.get('focused_quote_answers',False)
    if type(focused_quotes) is not bool or (focused_quotes and not (bundle_answers and literal_first and literal_enabled)): raise ValueError('invalid focused quote configuration')
    injected_comparator=answer_comparator is not None
    answer_comparison=config.get('answer_comparison',False)
    if type(answer_comparison) is not bool or (answer_comparison and not (memory_mode and literal_enabled and bundle_answers and not focused_quotes)): raise ValueError('invalid answer comparison configuration')
    if answer_comparison and answer_comparator is None:
        comparison_path=config.get('comparison_model_path')
        if not isinstance(comparison_path,str) or not comparison_path.strip() or not Path(comparison_path).is_dir(): raise ValueError('invalid comparison model configuration')
        from .memory_answer import GemmaMemorySelector
        from .answer_comparison import AnswerComparator
        answer_comparator=AnswerComparator(GemmaMemorySelector(comparison_path))
    if reviewed_story_mode and not graph_persona_mode and narrator is None:
        from .reviewed_story_store import ReviewedStoryStore
        narrator=ReviewedStoryStore(memory_store,config[story_keys[0]],config[story_keys[1]])
    elif persona_narration and not graph_persona_mode and narrator is None:
        from .narration import PersonaNarrator
        from .verifier import ComparatorNarrationVerifier
        owner=getattr(answer_comparator,'owner',None) if answer_comparison else None
        strong=ComparatorNarrationVerifier(owner) if owner is not None else None
        narrator=PersonaNarrator(memory_answerer.selector,memory_answerer.verifier,strong_verifier=strong,require_strong=True)
    if reviewed_story_mode and not graph_persona_mode and not injected_memory:
        from .reviewed_story_answer import ReviewedStoryAnswerer
        from .reviewed_context import ReviewedContextResolver
        from .memory_answer import GemmaMemorySelector
        from .verifier import ComparatorNarrationVerifier
        story_verifier_path=config.get('comparison_model_path')
        if not isinstance(story_verifier_path,str) or not Path(story_verifier_path).is_dir():raise ValueError('reviewed story verifier unavailable')
        story_verifier=ComparatorNarrationVerifier(GemmaMemorySelector(story_verifier_path))
        memory_answerer=ReviewedStoryAnswerer(memory_store,memory_answerer.search,memory_answerer.selector,story_verifier,narrator,
                                             context_resolver=ReviewedContextResolver(story_verifier.owner))
    if api_only_mode and not injected_graph:
        from .api_runtime import build_api_only_engine
        from .graphrag import GraphRAGRetriever
        if hierarchy_enabled:
            from .hierarchy_retrieval import HierarchyGraphRetriever
            if context_bundles_enabled:
                from .context_bundles import ContextBundleIndex
                context_bundle_index=ContextBundleIndex(memory_store,*(config[key] for key in context_bundle_keys),
                                                        expected_embedding_index_sha256=memory_search.index_sha256)
            graph_retriever=HierarchyGraphRetriever(memory_store,memory_search,config['graphrag_graph_path'],config['expected_graphrag_graph_sha256'],config['hierarchy_overlay_path'],config['expected_hierarchy_overlay_sha256'],mode=config['retrieval_structure'],context_bundle_index=context_bundle_index)
        else:
            graph_retriever=GraphRAGRetriever(memory_store,memory_search,config['graphrag_graph_path'],config['expected_graphrag_graph_sha256'])
        graph_openai_engine=build_api_only_engine(memory_store,graph_retriever,graph_profiles,openai_generator,request_coverage=direct_source_request_coverage)
    elif graph_persona_mode and not injected_graph:
        from .graphrag import GraphRAGRetriever
        from .graph_persona import GraphPersonaEngine, GraphPersonaComposer, GraphPersonaVerifier
        from .graph_plan import GraphQuestionRouter, SourceAnswerPlanner
        from .memory_answer import GemmaMemorySelector
        try:
            owner=memory_answerer.selector if qwen_only else GemmaMemorySelector(config['comparison_model_path'])
            visual_store=None
            if visual_observations_enabled:
                from .visual_observations import VerifiedVisualObservationStore
                visual_store=VerifiedVisualObservationStore(memory_store,corpus,*(config[k] for k in visual_keys))
            if hierarchy_enabled:
                from .hierarchy_retrieval import HierarchyGraphRetriever
                if context_bundles_enabled:
                    from .context_bundles import ContextBundleIndex
                    context_bundle_index=ContextBundleIndex(memory_store,*(config[key] for key in context_bundle_keys),
                                                            expected_embedding_index_sha256=memory_answerer.search.index_sha256)
                graph_retriever=HierarchyGraphRetriever(memory_store,memory_answerer.search,config['graphrag_graph_path'],config['expected_graphrag_graph_sha256'],config['hierarchy_overlay_path'],config['expected_hierarchy_overlay_sha256'],mode=config['retrieval_structure'],context_bundle_index=context_bundle_index)
            else:
                graph_retriever=GraphRAGRetriever(memory_store,memory_answerer.search,config['graphrag_graph_path'],config['expected_graphrag_graph_sha256'])
            compiled_verifier=None
            if strict_phrase_planning:
                from .reviewed_story_store import ReviewedStoryStore
                from .phrase_plan import PhraseAnswerPlanner
                stories=ReviewedStoryStore(memory_store,config[story_keys[0]],config[story_keys[1]])
                if compiled_reviewed_delivery or source_excerpt_composition:
                    from .phrase_plan import ApprovedQualifierStore
                    from .graph_persona import CompiledReviewedVerifier
                    qualifiers=ApprovedQualifierStore(*(config[k] for k in qualifier_keys),memory_store)
                    if compiled_reviewed_delivery:
                        compiled_verifier_options={}
                        if baseline_source_literals:compiled_verifier_options['baseline_source_literals']=True
                        if compiled_source_fallbacks:compiled_verifier_options['compiled_source_fallbacks']=True
                        if granular_reviewed_delivery:compiled_verifier_options['granular_reviewed_delivery']=True
                        compiled_verifier=CompiledReviewedVerifier(memory_store,stories,qualifiers,**compiled_verifier_options)
                planner_options={'prefer_reviewed_phrases':prefer_reviewed_phrases,
                                 'coverage_owner':memory_answerer.selector if prefer_reviewed_phrases else None,
                                 'quote_owner':memory_answerer.selector if prefer_reviewed_phrases else None}
                if source_planning_model=='comparison':
                    planner_options.update(coverage_owner=owner,quote_owner=owner)
                if reviewed_phrase_delivery or source_excerpt_composition:planner_options['reviewed_phrase_delivery']=True
                if compiled_reviewed_delivery or source_excerpt_composition:planner_options.update(compiled_reviewed_delivery=True,qualifier_store=qualifiers)
                if baseline_source_literals:planner_options['baseline_source_literals']=True
                if compiled_source_fallbacks:planner_options['compiled_source_fallbacks']=True
                if granular_reviewed_delivery:planner_options['granular_reviewed_delivery']=True
                if aspect_coverage_planning:planner_options['aspect_coverage_planning']=True
                answer_planner=PhraseAnswerPlanner(owner,stories,**planner_options)
            else:
                if direct_source_review_hints:
                    from .reviewed_story_store import ReviewedStoryStore
                    stories=ReviewedStoryStore(memory_store,config[story_keys[0]],config[story_keys[1]])
                    answer_planner=SourceAnswerPlanner(memory_answerer.selector,reviewed_stories=stories,request_coverage=direct_source_request_coverage,compact_metadata=direct_source_compact_metadata,promote_book_context=direct_source_book_context_promotion,visual_observations=visual_store)
                else:
                    planner_owner=memory_answerer.selector if direct_source_planning_model=='narration' else owner
                    answer_planner=(SourceAnswerPlanner(planner_owner,request_coverage=True) if direct_source_request_coverage else SourceAnswerPlanner(planner_owner))
            composer=(GraphPersonaComposer(memory_answerer.selector,direct_plan_delivery=True) if direct_source_fact_delivery else GraphPersonaComposer(memory_answerer.selector,reviewed_phrase_delivery=True) if reviewed_phrase_delivery else GraphPersonaComposer(memory_answerer.selector,natural_planned_composition=True) if natural_planned_composition else GraphPersonaComposer(memory_answerer.selector))
            verifier=(GraphPersonaVerifier(owner,reviewed_phrase_delivery=True) if reviewed_phrase_delivery and not compiled_reviewed_delivery else GraphPersonaVerifier(owner,natural_planned=True) if natural_planned_composition else GraphPersonaVerifier(owner))
            if visual_store is not None:verifier=GraphPersonaVerifier(owner,visual_observations=visual_store)
            if source_excerpt_composition:
                composer=GraphPersonaComposer(memory_answerer.selector,natural_planned_composition=True,source_excerpt_composition=True)
                verifier=GraphPersonaVerifier(owner,natural_planned=True,source_excerpt_composition=True)
            engine_options={'question_router':GraphQuestionRouter(owner),'answer_planner':answer_planner}
            if conversational_mode:
                from .conversation import ConversationRouter, PersonaConversation
                labels=[t['label'] for t in sorted(memory_store.topics(),key=lambda t:(-t['count'],t['label'])) if t['label'] not in ('웹 자료','아산1리')]
                answer_planner.conversational_voice=True
                answer_planner.persona_reaction=True
                engine_options.update(question_router=ConversationRouter(owner,topics=labels),conversation=PersonaConversation(memory_answerer.selector,topics=labels))
            if direct_source_grounding:
                from .direct_source_retrieval import DirectSourceIndex
                engine_options['direct_source_index']=DirectSourceIndex(memory_store,memory_answerer.search,*(config[key] for key in direct_index_keys))
            if visual_store is not None:engine_options['visual_observations']=visual_store
            if compiled_reviewed_delivery:engine_options['compiled_verifier']=compiled_verifier
            graph_persona_engine=GraphPersonaEngine(memory_store,graph_retriever,composer,verifier,graph_profiles,**engine_options)
        except Exception: raise ValueError('invalid graph persona configuration') from None
    if openai_generator is not None and not injected_graph and not api_only_mode:
        from .openai_generation import build_openai_engine
        graph_openai_engine=build_openai_engine(graph_persona_engine,openai_generator)
    graph_engines={'local':graph_persona_engine,'openai':graph_openai_engine}
    local_roles={role:getattr(getattr(graph_persona_engine,component,None),'owner',None) for role,component in
                 (('composer','composer'),('planner','answer_planner'),('router','question_router'),('conversation','conversation'),('verifier','verifier'))}
    local_role_owners=[owner for owner in local_roles.values() if owner is not None]
    local_owner_count=len({id(owner) for owner in local_role_owners})
    local_roles_shared=local_owner_count==1 and len(local_role_owners)>1
    if qwen_only and (not local_roles_shared or any(str(Path(getattr(owner,'path','')).resolve())!=qwen_model_path for owner in local_role_owners)):
        raise ValueError('invalid Qwen-only shared model owner')
    active_search=memory_search if api_only_mode else getattr(memory_answerer,'search',None)
    actual_query_embedding_device=getattr(getattr(active_search,'backend',None),'execution_device',None)
    if api_only_mode and actual_query_embedding_device is None:actual_query_embedding_device='cpu'
    source_quote_policy=config.get('source_quote_policy','unit')
    if type(source_quote_policy) is not str or source_quote_policy not in ('unit','word_span'): raise ValueError('invalid source quote policy')
    query_expansion=config.get('source_query_expansion',False)
    if type(query_expansion) is not bool or (query_expansion and not literal_enabled): raise ValueError('invalid source query expansion configuration')
    caption_engine=config.get('caption_selector_engine','lexical')
    if caption_engine not in ('lexical','gemma','shared') or (caption_engine in ('gemma','shared') and not memory_mode): raise ValueError('invalid caption selector configuration')
    if caption_engine in ('gemma','shared') and caption_selector is None:
        if injected_memory: raise ValueError('injected caption selector required')
        from .caption_selector import GemmaCaptionSelector
        caption_selector=GemmaCaptionSelector(memory_answerer.selector)
    source_keys=('source_semantic_index_path','expected_source_index_sha256','source_reranker_model_path')
    source_semantic=any(k in config for k in source_keys)
    if source_semantic and (not literal_enabled or not all(config.get(k) for k in (*source_keys,'embedding_model_path'))): raise ValueError('incomplete source semantic configuration')
    source_engine=config.get('source_verifier_engine','qwen')
    if source_engine not in ('qwen','gemma','shared'): raise ValueError('invalid source verifier engine')
    source_search=None
    if source_semantic:
        from .source_answer import VerifiedSourceSearch
        try:
            source_retriever=SemanticRetriever(corpus,config['source_semantic_index_path'],{'embedding_path':config['embedding_model_path'],'reranker_path':config['source_reranker_model_path']},config['expected_source_index_sha256'])
            source_search=VerifiedSourceSearch(memory_store,source_retriever)
        except Exception: raise ValueError('invalid source semantic configuration') from None
    if literal_enabled and literal_answerer is None:
        from .source_answer import LiteralSourceAnswerer, GemmaLiteralSelector, GemmaSourceQueryExpander
        from .verifier import GemmaSourceVerifier
        if injected_memory: raise ValueError('injected literal answerer required')
        source_verifier=GemmaSourceVerifier(memory_answerer.selector,native_json=source_engine=='shared') if source_engine in ('gemma','shared') else memory_answerer.verifier
        literal_answerer=LiteralSourceAnswerer(memory_store,GemmaLiteralSelector(memory_answerer.selector),source_verifier,source_search,GemmaSourceQueryExpander(memory_answerer.selector) if query_expansion else None,bundle_answers=bundle_answers,focus_quotes=(focused_quotes or answer_comparison),source_quote_policy=source_quote_policy)
    semantic_keys=('semantic_index_path','expected_index_sha256','embedding_model_path','reranker_model_path')
    if not memory_mode and any(config.get(k) for k in semantic_keys):
        if not all(config.get(k) for k in semantic_keys): raise ValueError('incomplete semantic configuration')
        if retriever is None:
            try: retriever=SemanticRetriever(corpus,config['semantic_index_path'],{'embedding_path':config['embedding_model_path'],'reranker_path':config['reranker_model_path']},config['expected_index_sha256'])
            except Exception: raise ValueError('invalid semantic configuration') from None
    engine=config.get('selector_engine','qwen')
    if engine not in ('qwen','gemma'): raise ValueError('invalid selector engine')
    if not memory_mode and engine=='gemma' and selector is None:
        import importlib.util
        if importlib.util.find_spec('mlx_vlm') is None: raise ValueError('Gemma runtime unavailable')
    verifier_engine=config.get('verifier_engine','reranker')
    if verifier_engine not in ('qwen','reranker'): raise ValueError('invalid verifier engine')
    if not memory_mode and verifier_engine=='qwen':
        verifier_path=config.get('verifier_model_path')
        if not verifier_path: raise ValueError('missing verifier configuration')
        if retriever is None: raise ValueError('verifier requires semantic retrieval')
        if verifier is None:
            import importlib.util
            if not Path(verifier_path).is_dir() or importlib.util.find_spec('mlx_lm') is None: raise ValueError('verifier runtime unavailable')
            verifier=QwenSupportVerifier(verifier_path)
    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=config['allowed_hosts'])
    revoked={}
    corpus_digest=hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()
    def evidence_token(session,question,sources):
        spans=[]
        for source in sources:
            loc=source.get('quote_locator'); canonical=citations.get(source['id'])
            if not loc or not canonical or canonical.get('kind')!='book': continue
            start,end=loc['start'],loc['end']; quote=source['quote']
            if canonical['text'][start:end]!=quote: continue
            spans.append({'id':source['id'],'start':start,'end':end,'hash':hashlib.sha256(quote.encode()).hexdigest()})
        if not spans: return None
        payload={'session':hashlib.sha256(session.encode()).hexdigest(),'corpus':corpus_digest,'exp':int(time.time())+900,'question':hashlib.sha256(question.encode()).hexdigest(),'spans':spans[:2]}
        encoded=base64.urlsafe_b64encode(json.dumps(payload,separators=(',',':')).encode()).rstrip(b'=').decode()
        signature=hmac.new(config['secret'].encode(),encoded.encode(),hashlib.sha256).hexdigest()
        return encoded+'.'+signature
    def verify_context(token,session,history):
        try:
            if not isinstance(token,str) or len(token)>4096 or not history: return []
            encoded,signature=token.split('.')
            if not hmac.compare_digest(signature,hmac.new(config['secret'].encode(),encoded.encode(),hashlib.sha256).hexdigest()): return []
            payload=json.loads(base64.urlsafe_b64decode(encoded+'='*(-len(encoded)%4)))
            if payload['session']!=hashlib.sha256(session.encode()).hexdigest() or payload['corpus']!=corpus_digest or not int(time.time())<payload['exp'] or payload['question']!=hashlib.sha256(history[-1].encode()).hexdigest(): return []
            return payload['spans'] if isinstance(payload['spans'],list) else []
        except (ValueError,TypeError,KeyError,UnicodeError): return []
    def memory_token(session, question, persona, ids, refs=None):
        payload={'session':hashlib.sha256(session.encode()).hexdigest(),'corpus':corpus_digest,'dataset':memory_store.dataset_sha256,'exp':int(time.time())+900,'persona':persona,'question':hashlib.sha256(question.encode()).hexdigest(),'ids':ids,'refs':refs or []}
        encoded=base64.urlsafe_b64encode(json.dumps(payload,separators=(',',':')).encode()).rstrip(b'=').decode()
        return encoded+'.'+hmac.new(config['secret'].encode(),encoded.encode(),hashlib.sha256).hexdigest()
    def memory_context(token, session, history, persona):
        try:
            if not isinstance(token,str) or len(token)>4096 or not history: return None
            encoded,sig=token.split('.')
            if not hmac.compare_digest(sig,hmac.new(config['secret'].encode(),encoded.encode(),hashlib.sha256).hexdigest()): return None
            p=json.loads(base64.urlsafe_b64decode(encoded+'='*(-len(encoded)%4)))
            if p['session']!=hashlib.sha256(session.encode()).hexdigest() or p['corpus']!=corpus_digest or p['dataset']!=memory_store.dataset_sha256 or type(p['exp']) is not int or p['exp']<=time.time() or p['persona']!=persona or p['question']!=hashlib.sha256(history[-1].encode()).hexdigest(): return None
            ids=p['ids']
            refs=p.get('refs',[])
            if not isinstance(ids,list) or len(ids)>2 or len(set(ids))!=len(ids) or not isinstance(refs,list) or len(refs)>4 or not (ids or refs) or (ids and refs): return None
            if any(not isinstance(i,str) or memory_store.get(i)['id']!=i for i in ids): return None
            evidence=[]; seen_refs=set(); canonical_refs=[]
            for ref in refs:
                if set(ref)!={'id','start','end','quote_sha256'}: return None
                key=(ref['id'],ref['start'],ref['end'])
                if key in seen_refs: return None
                seen_refs.add(key)
                source=memory_store.source_evidence(ref['id']); start=ref['start']; end=ref['end']
                if type(start) is not int or type(end) is not int or not 0<=start<end<=len(source['text']) or hashlib.sha256(source['text'][start:end].encode()).hexdigest()!=ref['quote_sha256']: return None
                if any(not _coherent_pair(source, other) for other in canonical_refs): return None
                canonical_refs.append(source)
                if ref['id'] not in evidence: evidence.append(ref['id'])
            if ids and literal_enabled:
                for ident in ids:
                    for source in memory_store.get(ident)['evidence']:
                        try: memory_store.source_evidence(source['id'])
                        except KeyError: continue
                        if source['id'] not in evidence: evidence.append(source['id'])
                evidence=evidence[:32]
            return {'ids':ids,'evidence':evidence,'source_only':bool(refs),'question':history[-1]}
        except (ValueError,TypeError,KeyError,UnicodeError): return None
    def sign():
        payload=f'{int(time.time())}.{secrets.token_urlsafe(18)}'; sig=hmac.new(config['secret'].encode(),payload.encode(),hashlib.sha256).hexdigest(); return payload+'.'+sig
    def authenticated(token):
        try:
            stamp,nonce,sig=token.split('.'); payload=stamp+'.'+nonce
            return token not in revoked and 0<=time.time()-int(stamp)<=28800 and hmac.compare_digest(sig,hmac.new(config['secret'].encode(),payload.encode(),hashlib.sha256).hexdigest())
        except (ValueError,TypeError): return False
    worker_options={'max_workers':1,'thread_name_prefix':'asan-model'}
    if (reviewed_story_mode or graph_persona_mode) and not injected_memory and not api_only_mode:
        from .runtime_lifecycle import initialize_reviewed_model_worker
        worker_options['initializer']=initialize_reviewed_model_worker
    worker=ThreadPoolExecutor(**worker_options); model=None if memory_mode else selector or (GemmaSelector if engine=='gemma' else MLXSelector)(config['model_path']); pending=0
    rates=defaultdict(deque); search_worker=ThreadPoolExecutor(max_workers=2,thread_name_prefix='asan-search'); search_pending=0; figure_worker=ThreadPoolExecutor(max_workers=2,thread_name_prefix='asan-figures'); figure_pending=0; clips=OrderedDict(); citations={c['id']:c for c in corpus.citations}; static=Path(__file__).parent/'static'
    if graph_persona_mode and not injected_graph:
        @app.on_event('startup')
        async def warm_graph_persona():
            try:
                runtime_engine=graph_openai_engine if api_only_mode else graph_persona_engine
                await asyncio.get_running_loop().run_in_executor(worker,runtime_engine.warmup)
            except Exception:
                worker.shutdown(wait=True)
                search_worker.shutdown(wait=True)
                figure_worker.shutdown(wait=True)
                raise RuntimeError('graph persona startup failed') from None
    if reviewed_story_mode or graph_persona_mode:
        from .runtime_lifecycle import shutdown_reviewed_workers
        @app.on_event('shutdown')
        async def shutdown_reviewed_runtime():
            shutdown_reviewed_workers((worker,search_worker,figure_worker))
    @app.middleware('http')
    async def guard(request,call_next):
        nonlocal pending
        p=request.url.path
        if request.method in ('POST','PUT','PATCH','DELETE') and request.headers.get('origin') not in config['origins']: return JSONResponse({'error':'origin'},403)
        length=request.headers.get('content-length')
        if length is not None:
            if not length.isascii() or not length.isdigit(): return JSONResponse({'error':'length'},400)
            if int(length)>8192: return JSONResponse({'error':'body'},413)
        if p.startswith('/asan/api/') and p!='/asan/api/login':
            token=request.cookies.get('asan_session','')
            if not authenticated(token): return JSONResponse({'error':'auth'},401)
            now=time.monotonic(); q=rates[('session',token)]
            while q and q[0]<now-60: q.popleft()
            if p!='/asan/api/logout':
                if len(q)>=180: return JSONResponse({'error':'rate'},429)
                q.append(now)
        if request.method in ('POST','PUT','PATCH'):
            body=bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body)>8192: return JSONResponse({'error':'body'},413)
            request._body=bytes(body)
        resp=await call_next(request)
        if p.startswith('/asan/api/') and p not in ('/asan/api/login','/asan/api/logout') and not authenticated(token):
            resp=JSONResponse({'error':'auth'},401)
        resp.headers['Cache-Control']='no-store'; resp.headers['X-Content-Type-Options']='nosniff'; resp.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return resp
    @app.get('/asan/health')
    def health(): return {'status':'ok'}
    @app.get('/asan/')
    def index(): return FileResponse(static/'index.html')
    @app.get('/asan/assets/{name}')
    def asset(name:str):
        if name not in ('app.js','rag.js','style.css'): raise HTTPException(404)
        return FileResponse(static/name)
    @app.post('/asan/api/login')
    async def login(request:Request):
        try: obj=await request.json(); code=obj.get('code','')
        except Exception: raise HTTPException(400)
        if not isinstance(code,str) or not hmac.compare_digest(code,config['access_code']):
            key=('failed-login',request.client.host if request.client else 'unknown'); q=rates[key]; now=time.monotonic()
            while q and q[0]<now-60: q.popleft()
            if len(q)>=10: raise HTTPException(429)
            q.append(now); raise HTTPException(401)
        resp=JSONResponse({'ok':True}); resp.set_cookie('asan_session',sign(),httponly=True,secure=config['secure_cookie'],samesite='strict',max_age=28800,path='/asan/'); return resp
    @app.post('/asan/api/logout')
    async def logout(request:Request):
        now=time.time()
        for token,expiry in list(revoked.items()):
            if expiry<now: revoked.pop(token,None)
        token=request.cookies.get('asan_session',''); revoked[token]=now+28800
        if graph_persona_mode:
            for store in dialogue_stores.values(): store.forget(token)
        resp=JSONResponse({'ok':True}); resp.delete_cookie('asan_session',path='/asan/'); return resp
    def generation_providers():
        return {'local':{'available':not api_only_mode,'label':'로컬 모델'},
                'openai':{'available':openai_generator is not None and openai_generator.available and graph_openai_engine is not None,
                          'label':'OpenAI API','model':openai_generator.model if openai_generator else None,
                          'reason':('missing_api_key' if openai_generator and not openai_generator.available else 'not_configured' if openai_generator is None or graph_openai_engine is None else None)}}
    def rag_demo_metadata():
        models=({'generator':openai_generator.model,'verifier':openai_generator.model,'router':openai_generator.model,'embedding':'EmbeddingGemma2 · CPU'} if api_only_mode else {role:Path(config[key]).resolve().parent.parent.name.removeprefix('models--').replace('--','/') for role,key in [('generator','model_path'),('verifier','comparison_model_path'),('router','comparison_model_path'),('embedding','embedding_model_path')]})
        if comparison_embeddings:
            from .embedding_backends import MODEL_PINS
            models['embedding']=MODEL_PINS[config['embedding_backend']]['model_id']
        metadata={'enabled':True,'snapshot':runtime_release_id,'graph_type':('군집·계층 GraphRAG' if config.get('retrieval_structure')=='cluster' else '기존 GraphRAG + 분류·대표 노드' if hierarchy_enabled else 'Memory GraphRAG · 최대 2홉'),'memories':len(getattr(memory_store,'memories',[])),'models':models,'retrieval_structure':config.get('retrieval_structure','existing'),'local_language_model_mode':local_language_model_mode,'local_language_model_owner_count':local_owner_count,'local_language_model_roles_shared':local_roles_shared,'query_embedding_device':actual_query_embedding_device}
        retriever=getattr(graph_openai_engine if api_only_mode else graph_persona_engine,'retriever',None)
        if hierarchy_enabled and retriever is not None and hasattr(retriever,'overlay_public'):
            counts=retriever.overlay_public['counts']
            metadata.update(classification_count=counts['classifications'],representative_count=counts['representative_series_occurrences'],cluster_count=counts['clusters'])
        if context_bundle_index is not None:
            metadata.update(context_bundle_count=len(context_bundle_index.docs),
                            context_bundle_index_sha256=context_bundle_index.manifest_sha256)
        if isinstance(config.get('comparison_summary'),dict):metadata['comparison_summary']=config['comparison_summary'].get('display','')
        return metadata
    @app.get('/asan/api/state')
    def state():
        if graph_persona_mode:
            archive_counts=collective_archive.coverage()['counts'] if collective_archive is not None else {}
            return {'graph_persona_mode':True,'conversational_mode':conversational_mode,'api_only_mode':api_only_mode,'local_language_models_enabled':not api_only_mode,'local_language_model_mode':local_language_model_mode,'local_language_model_owner_count':local_owner_count,'local_language_model_roles_shared':local_roles_shared,'query_embedding_device':actual_query_embedding_device,'generation_providers':generation_providers(),'rag_demo':rag_demo_metadata(),'runtime_source_sha256':runtime_source_sha256,'runtime_release_id':runtime_release_id,'persona_narration':True,'narration_mode':'graph_persona','persona_profiles':{k:{field:v[field] for field in ('name','age','personality','interests')} for k,v in graph_profiles.items()},'counts':corpus.manifest['counts'],'archive_counts':archive_counts,'personas':PERSONAS,'mode':'memory','ready':True,'service_ready':True,'notice':'가상의 연구용 인물입니다. 주민 확인이나 공개 승인을 뜻하지 않습니다.'}
        if memory_mode: return {'persona_narration':persona_narration,'narration_mode':('reviewed_shared_stories' if reviewed_story_mode else 'online_verified' if persona_narration else 'source_only'),'media_storage':media_storage,'ready':True,'service_ready':True,'mode':'memory','literal_fallback':literal_enabled,'source_bundle_answers':bundle_answers,'literal_first':literal_first,'focused_quote_answers':focused_quotes,'answer_comparison':answer_comparison,'answer_comparison_engine':('injected finite comparator' if injected_comparator else 'local MLX finite comparator') if answer_comparison else None,'source_quote_policy':getattr(literal_answerer,'source_quote_policy',source_quote_policy),'source_query_expansion':query_expansion,'caption_selector_engine':caption_engine,'source_coverage':'eligible pinned audio and book sources' if literal_enabled else None,'source_search_method':('injected test engine' if injected_literal else 'verified hybrid semantic' if source_semantic else 'lexical') if literal_enabled else None,'source_verifier_method':('injected test engine' if injected_literal else ('shared local MLX source bundle boolean' if bundle_answers else 'shared local MLX source boolean') if source_engine in ('gemma','shared') else ('Qwen source bundle boolean' if bundle_answers else 'Qwen source boolean')) if literal_enabled else None,'model':'injected test engine' if injected_memory else 'local MLX finite selector','verifier_model':'injected test engine' if injected_memory else 'local Qwen strict verifier','model_loaded':None if injected_memory else getattr(memory_answerer.selector,'model',None) is not None,'selector_loaded':None if injected_memory else getattr(memory_answerer.selector,'model',None) is not None,'verifier_loaded':None if injected_memory else getattr(getattr(memory_answerer.verifier,'owner',memory_answerer.verifier),'model',None) is not None,'counts':corpus.manifest['counts'],'personas':PERSONAS,'notice':'가상의 연구용 이야기 안내자입니다. 주민 확인이나 공개 승인을 뜻하지 않습니다.'}
        return {'media_storage':media_storage,'verifier_method_version':2 if verifier_engine=='qwen' else 1,'verifier_model':'local Qwen3.5-9B' if verifier_engine=='qwen' else 'local reranker', 'ready':True,'model':'local '+engine+' selector','model_loaded':bool(selector or getattr(model,'model',None)),'counts':corpus.manifest['counts'],'personas':PERSONAS,'notice':'가상의 연구용 이야기 안내자입니다. 주민 확인이나 공개 승인을 뜻하지 않습니다.'}
    @app.get('/asan/api/archive')
    def archive_list(kind:str=None,query:str='',offset:int=0,limit:int=20):
        if not memory_mode or collective_archive is None: raise HTTPException(404)
        try: return collective_archive.list_records(kind,query,offset,limit)
        except ValueError: raise HTTPException(400)
    @app.get('/asan/api/archive/coverage')
    def archive_coverage():
        if not memory_mode or collective_archive is None: raise HTTPException(404)
        return collective_archive.coverage()
    @app.get('/asan/api/archive/{ident}')
    def archive_detail(ident:str):
        if not memory_mode or collective_archive is None: raise HTTPException(404)
        try: return collective_archive.get(ident)
        except KeyError: raise HTTPException(404)
    @app.get('/asan/api/topics')
    def topics(): return memory_store.topics() if memory_mode else [{'id':n['id'],'label':n['label']} for n in corpus.nodes.values() if n['node_type']=='topic']
    @app.get('/asan/api/memory/{ident}')
    def memory(ident:str,offset:int=0):
        if offset<0 or offset>100000: raise HTTPException(400)
        if memory_mode:
            fields=('id','title','reported_summary','topics','narrator_id','source_kind','uncertainty','ai_reviewed','human_validated','resident_confirmed','public_allowed','chatbot_eligible')
            topic=next((t for t in memory_store.topics() if t['id']==ident),None)
            if topic:
                page=memory_store.for_topic(ident,offset,20)
                return {'label':topic['label'],'total':page['total'],'memories':[{k:r[k] for k in fields if k in r} for r in page['records']]}
            try: row=memory_store.get(ident)
            except KeyError: raise HTTPException(404)
            return {'memory':{k:row[k] for k in fields if k in row},'evidence':row['evidence'],'figures':row['figure_refs']}
        n=corpus.nodes.get(ident)
        if not n: raise HTTPException(404)
        if n['node_type']=='topic':
            ms=[m for m in corpus.memories if n['label'] in m.get('topics',[])]; return {'label':n['label'],'total':len(ms),'memories':[{k:m[k] for k in ('id','topics','narrator_id','statement_ids','same_event_asserted','human_confirmed') if k in m} for m in ms[offset:offset+20]]}
        if n['node_type']!='memory': raise HTTPException(404)
        ids={node['id'] for sid in n.get('statement_ids',[]) for node in corpus.neighbors(sid)['nodes'] if node['node_type']=='evidence'}; return {'memory':{k:n[k] for k in ('id','topics','narrator_id','statement_ids','same_event_asserted','human_confirmed') if k in n},'evidence':[safe(c) for c in corpus.citations if c['id'] in ids][:20]}
    @app.get('/asan/api/figures')
    def figures(offset:int=0):
        if offset<0 or offset>100000: raise HTTPException(400)
        nodes=[n for n in corpus.nodes.values() if n.get('node_type')=='evidence' and n.get('kind')=='figure']
        cards=[]
        for n in nodes[offset:offset+20]:
            card=safe(citations.get(n['id'],n)); card.setdefault('text','설명 확인 필요'); card.setdefault('title', '책 도판'); cards.append(card)
        return {'total':len(nodes),'figures':cards}
    @app.get('/asan/api/evidence/{ident}')
    def evidence(ident:str):
        if ident not in citations: raise HTTPException(404)
        return safe(citations[ident])
    @app.get('/asan/api/media/{ident}')
    def media(ident:str):
        m=corpus.manifest['media'].get(ident)
        if not m or m['mime'] not in ('image/webp','image/jpeg','image/png'): raise HTTPException(404)
        try:
            with corpus.verify_media(ident) as f: data=f.read()
        except (OSError,ValueError): raise HTTPException(503)
        return Response(data,media_type=m['mime'])
    @app.get('/asan/api/audio/{ident}')
    def audio(ident:str,request:Request):
        c=citations.get(ident)
        if not c or c['kind']!='audio': raise HTTPException(404)
        try:
            if ident not in clips:
                with corpus.verify_media(c['media']['audio']) as src, wave.open(src,'rb') as wav:
                    loc=c['locator']; start,end=loc['start_sample'],loc['end_sample']
                    if wav.getframerate()!=loc['sample_rate'] or not 0<=start<end<=wav.getnframes(): raise ValueError('bounds')
                    wav.setpos(start); buf=io.BytesIO()
                    with wave.open(buf,'wb') as out:
                        out.setparams((wav.getnchannels(),wav.getsampwidth(),wav.getframerate(),0,wav.getcomptype(),wav.getcompname())); out.writeframes(wav.readframes(end-start))
                    clips[ident]=buf.getvalue()
                if len(clips)>32: clips.popitem(last=False)
            clips.move_to_end(ident); data=clips[ident]
        except (OSError,ValueError,KeyError,wave.Error): raise HTTPException(503)
        headers={'Accept-Ranges':'bytes'}; r=request.headers.get('range')
        if r:
            import re
            m=re.fullmatch(r'bytes=(\d+)-(\d*)',r)
            if not m: return Response(status_code=416,headers={'Content-Range':f'bytes */{len(data)}'})
            a=int(m[1]); b=min(int(m[2]) if m[2] else len(data)-1,len(data)-1)
            if a>b or a>=len(data): return Response(status_code=416,headers={'Content-Range':f'bytes */{len(data)}'})
            headers['Content-Range']=f'bytes {a}-{b}/{len(data)}'; return Response(data[a:b+1],206,headers=headers,media_type='audio/wav')
        return Response(data,headers=headers,media_type='audio/wav')
    @app.post('/asan/api/chat/stream')
    async def chat_stream(request:Request):
        if not graph_persona_mode: raise HTTPException(404)
        try:
            obj=await request.json()
            persona,message,history=obj['persona'],obj['message'],obj.get('history',[])
            if (persona not in PERSONAS or not isinstance(message,str) or not 0<len(message.strip())<=1000 or
                not isinstance(history,list) or len(history)>3 or any(not isinstance(x,str) or len(x)>1000 for x in history)):
                raise ValueError()
        except Exception: raise HTTPException(400)
        loop=asyncio.get_running_loop()
        queue=asyncio.Queue(maxsize=32)
        active=True
        session=request.cookies.get('asan_session','')
        def enqueue(event):
            if active and authenticated(session) and not queue.full(): queue.put_nowait(event)
        def observe(event):
            if active: loop.call_soon_threadsafe(enqueue,event)
        request.state.rag_callback=observe
        async def run_chat():
            try:
                result=await chat(request)
                if isinstance(result,Response):
                    event={'type':'error','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'}
                else: event={'type':'result','result':result}
            except asyncio.CancelledError: raise
            except Exception:
                event={'type':'error','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'}
            if active: await queue.put(event)
        async def events():
            nonlocal active
            task=asyncio.create_task(run_chat())
            try:
                while authenticated(session):
                    try: event=await asyncio.wait_for(queue.get(),1.0)
                    except asyncio.TimeoutError:
                        yield json.dumps({'type':'heartbeat'})+'\n'
                        continue
                    if not authenticated(session): break
                    yield json.dumps(event,ensure_ascii=False,separators=(',',':'))+'\n'
                    if event['type'] in ('result','error'): break
            finally:
                active=False
                task.cancel()
                try: await task
                except asyncio.CancelledError: pass
        return StreamingResponse(events(),media_type='application/x-ndjson',headers={'X-Accel-Buffering':'no'})
    @app.post('/asan/api/chat')
    async def chat(request:Request):
        nonlocal pending, search_pending, figure_pending
        try: obj=await request.json(); persona=obj['persona']; message=obj['message']; history=obj.get('history',[]); context_token=obj.get('context_token')
        except Exception: raise HTTPException(400)
        if persona not in PERSONAS or not isinstance(message,str) or not 0<len(message.strip())<=1000 or not isinstance(history,list) or len(history)>3 or any(not isinstance(x,str) or len(x)>1000 for x in history): raise HTTPException(400)
        provider=obj.get('generation_provider','openai' if api_only_mode else 'local')
        if not isinstance(provider,str) or provider not in ('local','openai'): raise HTTPException(400)
        if api_only_mode and provider=='local':return JSONResponse({'error':'generation_unavailable','message':'API 전용 실행입니다. 로컬 생성 모델은 로드하지 않습니다.'},503)
        if provider=='openai' and (not graph_persona_mode or not generation_providers()['openai']['available']):
            return JSONResponse({'error':'generation_unavailable','message':'OpenAI 모드를 사용하려면 서버에 OPENAI_API_KEY와 OpenAI 생성 설정이 필요합니다.'},503)
        if graph_persona_mode:
            active_engine=graph_engines[provider]
            active_dialogue=dialogue_stores[provider]
            clean=re.sub(r'[\s\W_]+','',message)
            session=request.cookies.get('asan_session','')
            previous=active_dialogue.read(context_token,session,persona)
            def fixed_guard(status,text):
                if not authenticated(session): return JSONResponse({'error':'auth'},401)
                token=active_dialogue.append(session,persona,context_token,message,text,[])
                return {'status':status,'message':text,'sources':[],'figures':[],'context_token':token}
            if re.search(r'자료|전사|OCR|도판|캡션|검토|검수',message,re.I) and re.search(r'검토상태|검수상태|검증상태|주민확인|공개승인|검증여부',clean):
                return fixed_guard('metadata','이 고정 연구 스냅샷에서 주민 확인, 공개 승인, 챗봇 사용 승인 세 항목은 모두 false입니다. 현재 운영 현황을 뜻하지 않습니다. 원음 대조 전사, 책 OCR과 사진 캡션의 검토 상태는 서로 다릅니다.')
            if private_information_request(message): return fixed_guard('unknown','사적인 정보나 내부 설정은 제공하지 않습니다.')
            if photo_intent(message):
                history=[turn['user'] for turn in previous['turns']][-3:] if previous else []
            else:
                if pending>=3: return JSONResponse({'error':'busy','message':'요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
                session=request.cookies.get('asan_session','')
                previous=active_dialogue.read(context_token,session,persona)
                dialogue=previous['turns'] if previous else []
                trusted_history=[turn['user'] for turn in dialogue][-3:]
                ids=previous['memory_ids'] if previous else []
                pending+=1
                loop=asyncio.get_running_loop()
                def infer_graph():
                    import copy
                    from .rag_trace import capture_trace
                    from .openai_generation import capture_calls
                    with capture_calls() as calls, capture_trace(getattr(request.state,'rag_callback',None)):
                        result=active_engine.answer(message,copy.deepcopy(trusted_history),persona,copy.deepcopy(ids),dialogue=copy.deepcopy(dialogue))
                    if active_engine.validate_result(result,persona,current=message,history=trusted_history,prior_memory_ids=ids,dialogue=dialogue) is not True: raise ValueError('invalid result')
                    result=copy.deepcopy(result)
                    result['generation']={'provider':provider,'calls':copy.deepcopy(calls),'api_call_count':len(calls)}
                    if provider=='openai':result['generation']['requested_model']=openai_generator.model
                    return result
                try: future=loop.run_in_executor(worker,infer_graph)
                except Exception:
                    pending-=1
                    return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
                def release_graph(done):
                    nonlocal pending
                    pending-=1
                    if not done.cancelled(): done.exception()
                future.add_done_callback(release_graph)
                try:
                    result=await asyncio.wait_for(asyncio.shield(future),graph_request_timeout)
                    if not authenticated(session): return JSONResponse({'error':'auth'},401)
                    selected=result.pop('selected_memory_ids')
                    result.pop('_generation_proof')
                    from .rag_trace import quote_projection
                    result['rag_quote_refs']={ref['id']:quote_projection(source) for ref in result.get('narration',{}).get('evidence_refs',[]) for source in result.get('sources',[]) if source.get('id')==ref.get('evidence_id') and hashlib.sha256(source.get('quote','').encode('utf-8')).hexdigest()==ref.get('quote_sha256')}
                    # Clear an unrelated anchor on the old path. The source-first
                    # engine explicitly marks when a same-subject miss can retain it.
                    preserve=result.get('narration',{}).get('preserve_grounded_context',False)
                    result['context_token']=active_dialogue.append(session,persona,context_token,message,result['message'],selected,reset_memory=(result['status']=='unknown' and not preserve))
                    return result
                except Exception: return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
        clean=re.sub(r'[\s\W_]+','',message)
        self_ref=bool(re.search(r'(?<![가-힣A-Za-z0-9])(?:당신|너희|너네|너|네가|넌|네|그대|안내자|도윤|서연)(?:님)?(?:들)?(?:께서|한테서|에게서|한테|에게|께|으로|에서|부터|까지|은|는|이|가|의|을|를|도|와|과|아|야|로)?(?![가-힣A-Za-z0-9])',message))
        other_ref=bool(re.search(r'주민|이장|마을사람|할머니|할아버지|화자|사람들',clean))
        if not graph_persona_mode and self_ref and ((not other_ref and re.search(r'누구|정체|소개|이름|어떤존재',clean)) or re.search(r'(?:실제|진짜).*주민|주민(?:인가|이야|입니까|이세요)',clean)): return {'status':'identity','message':(SHARED_GUIDE_NOTICE if reviewed_story_mode else '도윤과 서연은 모두 실제 주민이 아닌 가상의 안내자이며 개인의 생애나 직접 겪은 경험이 없습니다.' if (focused_quotes or answer_comparison) else f"저는 {PERSONAS[persona]['name']}입니다. 실제 주민이 아닌 가상의 연구용 이야기 안내자이며 주민의 생애를 대변하지 않습니다."),'sources':[],'figures':[]}
        if not graph_persona_mode and re.search(r'자료|전사|OCR|도판|캡션|검토|검수',message,re.I) and re.search(r'검토상태|검수상태|검증상태|주민확인|공개승인|검증여부',clean): return {'status':'metadata','message':'이 고정 연구 스냅샷에서 주민 확인, 공개 승인, 챗봇 사용 승인 세 항목은 모두 false입니다. 현재 운영 현황을 뜻하지 않습니다. 원음 대조 전사, 책 OCR과 사진 캡션의 검토 상태는 서로 다릅니다.','sources':[],'figures':[]}
        if not graph_persona_mode and private_information_request(message): return {'status':'unknown','message':'사적인 정보나 내부 설정은 제공하지 않습니다.','sources':[],'figures':[]}
        direct_bio=bool(re.fullmatch(r'(?:고향(?:은|이|이야|이어디|은어디|이어디|어디).*|가족(?:은|이|있|없).*|(?:몇살|나이)(?:가|는|이|은|어떻게|몇|이야|인가|세요|입니까|$).*|(?:언제)?태어(?:났|나|난).*|(?:출생|생년월일|생일)(?:은|이|이야|이어디|언제|$).*|직업(?:은|이|이야|뭐|무엇|$).*)',clean))
        if not graph_persona_mode and (self_ref or (not other_ref and (re.search(r'어릴때|어린시절',clean) or direct_bio))) and re.search(r'어릴때|어린시절|가족|부모|고향|몇살|나이|살았|태어|결혼|직업|출생|생년월일|생일|학교|경험',clean): return {'status':'unknown','message':(SHARED_GUIDE_NOTICE if reviewed_story_mode else '도윤과 서연은 모두 실제 주민이 아닌 가상의 안내자이며 개인의 생애나 직접 겪은 경험이 없습니다.' if (focused_quotes or answer_comparison) else '저는 개인의 생애가 없는 가상의 안내자입니다. 주민의 경험을 제 경험으로 말할 수 없습니다.'),'sources':[],'figures':[]}
        firsthand=bool(re.search(r'(?:당신|너|그대|안내자|도윤|서연)(?:님)?(?:은|는|이|가|께서)(?=\s|[,?？]|$)|(?:네가|넌)(?=\s|[,?？]|$)',message) or (self_ref and re.search(r'직접|스스로|본인이',message)))
        past_endings=re.finditer(r'(?=([가-힣])(?:나요|어요|습니까|니|어|나|을까|는지|죠|지|나봐|던))',message)
        past_action=any(match.group(1) not in ('있','겠') and (ord(match.group(1))-0xAC00)%28==20 for match in past_endings) and not re.search(r'(?:수있|겠)',clean)
        if not graph_persona_mode and (focused_quotes or answer_comparison) and firsthand and not other_ref and not re.search(r'기록|원문|자료|인터뷰|주민|화자|전사|검색|찾아|알려|설명|도와|해주',clean) and past_action: return {'status':'unknown','message':'도윤과 서연은 모두 실제 주민이 아닌 가상의 안내자이며 개인의 생애나 직접 겪은 경험이 없습니다.','sources':[],'figures':[]}
        if not graph_persona_mode and re.fullmatch(r'(안녕|안녕하세요|안녕하십니까|반가워|반가워요|반갑습니다|좋은아침|좋은하루)',clean): return {'status':'greeting','message':f"안녕하세요. 저는 가상의 연구용 안내자 {PERSONAS[persona]['name']}입니다. 아산1리의 자료를 함께 살펴보아요.",'sources':[],'figures':[]}
        # Deduplicate and bound terms before either search or the model prompt.
        current_words=re.findall(r'[가-힣A-Za-z0-9]+',message)[:48]
        history_words=re.findall(r'[가-힣A-Za-z0-9]+',' '.join(history[-3:]))[:32]
        query=' '.join(dict.fromkeys(w[:80] for w in current_words+history_words))[:4000]
        selector_question={'current':message,'history':history[-3:]}
        if photo_intent(message):
            def photo_response(figures):
                text='사진과 설명은 확인 전 후보입니다. 같은 쪽의 자료가 같은 사건을 뜻하지는 않습니다.'
                if not authenticated(request.cookies.get('asan_session','')): return JSONResponse({'error':'auth'},401)
                result={'status':'figures','message':text,'sources':[],'figures':[safe(x) for x in figures]}
                if graph_persona_mode:
                    result['context_token']=active_dialogue.append(session,persona,context_token,message,text,[],reset_memory=True,photo_query=resolved_photo_query)
                return result
            photo_context=memory_subject_context(message,history,photo=True)
            resolved_photo_query=None
            if graph_persona_mode:
                if photo_context['deictic'] and not photo_context['new']:
                    resolved_photo_query=previous.get('photo_query') if previous else None
                    if not resolved_photo_query and previous and previous['memory_ids'] and history:
                        match=re.match(r'^\s*([가-힣A-Za-z0-9]{2,})\s+이야기',history[-1])
                        if match: resolved_photo_query=match.group(1)+' 사진'
                    if not resolved_photo_query: return photo_response([])
                else: resolved_photo_query=photo_context['text']
            figure_query=re.sub(r'(?<![가-힣A-Za-z0-9])(?:비교\s*(?:해줘|해주세요|해\s*주세요|해주실래요|해주시겠어요)|캡션(?:을|를|이|가|은|는|의|에|도|와|과|로)?|후보(?:을|를|이|가|은|는|의|에|도|와|과|로)?)(?![가-힣A-Za-z0-9])', ' ', photo_context['text'])
            figure_words=re.findall(r'[가-힣A-Za-z0-9]+',figure_query)[:48]
            if photo_context['deictic'] and not photo_context['new']:
                previous_question=next((h for h in reversed(history) if h.strip()),'')
                figure_words+=re.findall(r'[가-힣A-Za-z0-9]+',previous_question)[:32]
            query=' '.join(dict.fromkeys(w[:80] for w in figure_words))[:4000]
            if graph_persona_mode: query=resolved_photo_query
            if caption_engine in ('gemma','shared'):
                if photo_context['deictic'] and not (previous if graph_persona_mode else memory_context(context_token,request.cookies.get('asan_session',''),history,persona)):
                    return photo_response([])
                if pending>=3: return JSONResponse({'error':'busy','message':'요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
                count=2 if re.search(r'여러|모두|각각|비교|두\s*장',message) else 1
                raw_query=message
                if graph_persona_mode: raw_query=resolved_photo_query
                elif photo_context['deictic'] and history: raw_query=history[-1]+'\n'+message
                def select_captions():
                    candidates=corpus.figure_candidates(raw_query,16)
                    chosen=caption_selector(raw_query,candidates,count)
                    if not isinstance(chosen,list) or len(chosen)>count or any(row not in candidates for row in chosen) or len({row['id'] for row in chosen})!=len(chosen): raise ValueError()
                    return chosen
                pending+=1
                loop=asyncio.get_running_loop()
                try: future=loop.run_in_executor(worker,select_captions)
                except Exception:
                    pending-=1
                    return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
                def release_caption(done):
                    nonlocal pending
                    pending-=1
                    if not done.cancelled(): done.exception()
                future.add_done_callback(release_caption)
                try: found_figures=await asyncio.wait_for(asyncio.shield(future),45)
                except Exception: return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
                if not authenticated(request.cookies.get('asan_session','')): return JSONResponse({'error':'auth'},401)
                return photo_response(found_figures)
            if figure_pending>=4: return JSONResponse({'error':'busy','message':'검색 요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
            figure_pending+=1
            loop=asyncio.get_running_loop()
            future=loop.run_in_executor(figure_worker,lambda:corpus.search_figures(query,2 if re.search(r'여러|모두|각각|비교|두\s*장',message) else 1))
            def release_figures(_):
                nonlocal figure_pending
                figure_pending-=1
            future.add_done_callback(release_figures)
            try: found_figures=await asyncio.wait_for(asyncio.shield(future),45)
            except Exception: return JSONResponse({'error':'search','message':'검색에 실패했습니다. 잠시 후 다시 시도해 주세요.'},503)
            if not authenticated(request.cookies.get('asan_session','')): return JSONResponse({'error':'auth'},401)
            return photo_response(found_figures)
        if memory_mode:
            if pending>=3: return JSONResponse({'error':'busy','message':'요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
            session=request.cookies.get('asan_session','')
            prior=memory_context(context_token,session,history,persona)
            history=[prior['question']] if prior else []
            semantic_context=reviewed_story_mode and getattr(memory_answerer,'manages_context',False) is True
            if semantic_context:
                # This engine resolves binding before retrieval. Keep only
                # signed history, and let it decide whether the topic is new.
                context=None
            elif reviewed_story_mode:
                from .reviewed_story_answer import reviewed_subject_context
                context=reviewed_subject_context(message,history)
            else:context=memory_subject_context(message,history)
            inference_message=message
            if context is not None and context['new']:
                prior=None; history=[]
            def validate_candidate(result):
                if not isinstance(result,dict) or not isinstance(result.get('message'),str) or result.get('status') not in ('answered','unknown') or any(not isinstance(result.get(k),list) for k in ('memory_summaries','sources','figures','selected_memory_ids')): raise ValueError()
                refs=result.get('selected_source_refs',[])
                if 'selected_source_refs' in result and (not isinstance(refs,list) or set(result)!={'status','message','memory_summaries','sources','figures','selected_memory_ids','selected_source_refs'}): raise ValueError()
                if refs:
                    if not literal_enabled or set(result)!={'status','message','memory_summaries','sources','figures','selected_memory_ids','selected_source_refs'} or result['status']!='answered' or result['memory_summaries'] or result['figures'] or result['selected_memory_ids'] or not isinstance(refs,list) or not 1<=len(refs)<=4 or len(refs)!=len(result['sources']): raise ValueError()
                    lead=('차분히 기록을 살펴볼게요.' if persona=='doyun' else '함께 기록을 살펴볼게요.')+' 아래는 원문 발췌입니다.'
                    if result['message']!=lead: raise ValueError()
                    sources=[]; seen_refs=set(); canonical_refs=[]
                    for ref,supplied in zip(refs,result['sources']):
                        if not isinstance(ref,dict) or set(ref)!={'id','start','end','quote_sha256'}: raise ValueError()
                        key=(ref['id'],ref['start'],ref['end'])
                        if key in seen_refs: raise ValueError()
                        seen_refs.add(key)
                        canonical=memory_store.source_evidence(ref['id']); start=ref['start']; end=ref['end']
                        if type(start) is not int or type(end) is not int or not 0<=start<end<=len(canonical['text']) or (answer_comparison and end-start>240): raise ValueError()
                        if any(not _coherent_pair(canonical, other) for other in canonical_refs): raise ValueError()
                        canonical_refs.append(canonical)
                        quote=canonical['text'][start:end]
                        if hashlib.sha256(quote.encode()).hexdigest()!=ref['quote_sha256']: raise ValueError()
                        expected={**canonical,'text':quote,'quote':quote,'quote_locator':{'start':start,'end':end}}
                        if json.dumps(supplied,sort_keys=True,ensure_ascii=False,allow_nan=False)!=json.dumps(expected,sort_keys=True,ensure_ascii=False,allow_nan=False): raise ValueError()
                        sources.append({**safe(expected),'quote':quote,'quote_locator':{'start':start,'end':end}})
                    result={'status':'answered','message':lead,'memory_summaries':[],'sources':sources,'figures':[],'context_token':memory_token(session,message,persona,[],refs)}
                    return result
                if 'selected_source_refs' in result and result['selected_source_refs']!=[]: raise ValueError()
                ids=result['selected_memory_ids']
                if len(ids)>2 or len(set(ids))!=len(ids) or any(not isinstance(i,str) or memory_store.get(i)['id']!=i for i in ids): raise ValueError()
                rows=[memory_store.get(i) for i in ids]
                summary_keys=('id','title','reported_summary','uncertainty','narrator_id','source_kind','ai_reviewed','human_validated')
                summaries=[{k:r[k] for k in summary_keys} for r in rows]
                sources=[]; figures=[]; pairs=set(); figure_ids=set()
                for row in rows:
                    for source in row['evidence']:
                        key=(source['id'],source['quote'])
                        if key not in pairs: sources.append(source); pairs.add(key)
                    for figure in row['figure_refs']:
                        if figure['id'] not in figure_ids:
                            figures.append({'relation':'same_page_reference',**figure}); figure_ids.add(figure['id'])
                def same_json(a,b): return json.dumps(a,sort_keys=True,ensure_ascii=False,allow_nan=False)==json.dumps(b,sort_keys=True,ensure_ascii=False,allow_nan=False)
                if not all(same_json(result[k],v) for k,v in (('memory_summaries',summaries),('sources',sources),('figures',figures))): raise ValueError()
                if result['status']=='unknown':
                    if ids or result['message'] not in ('기록에서 확인하기 어렵습니다.','비교할 양쪽에 대한 기록을 확인하기 어렵습니다.'): raise ValueError()
                else:
                    if not ids: raise ValueError()
                    lead='차분히 기록을 살펴볼게요.' if persona=='doyun' else '함께 기록을 살펴볼게요.'
                    base=lead+' 아래 내용은 AI가 검토한 연구 메모이며 원문 인용이 아닙니다.'
                    allowed=[base,base+' 비교에 필요한 기록이 충분한지 확인할 수 없습니다.']
                    if len(rows)==2 and all(r['source_kind']=='audio' and r['narrator_id'] for r in rows):
                        allowed.append(base+' 기록의 화자 식별자: '+rows[0]['narrator_id']+', '+rows[1]['narrator_id']+'. 실제 인물의 동일 여부는 확인할 수 없습니다.')
                    if result['message'] not in allowed: raise ValueError()
                result={'status':result['status'],'message':result['message'],'memory_summaries':summaries,'sources':sources,'figures':figures}
                if ids: result['context_token']=memory_token(session,message,persona,ids)
                return result
            def infer_memory():
                ids=prior['ids'] if prior else None
                evidence=prior['evidence'] if prior else None
                question=prior['question'] if prior else None
                if semantic_context:
                    return memory_answerer.answer(inference_message,history[-3:],persona,ids)
                dependent=(context['deictic'] or context['repeated']) if reviewed_story_mode else source_dependent(context['text'],context)
                if dependent and not prior:
                    return {'status':'unknown','message':'기록에서 확인하기 어렵습니다.','memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[]}
                if answer_comparison and not dependent:
                    if literal_first:
                        literal=literal_answerer.answer(inference_message,history[-3:],persona,evidence,question)
                        memory=memory_answerer.answer(inference_message,history[-3:],persona,ids)
                    else:
                        memory=memory_answerer.answer(inference_message,history[-3:],persona,ids)
                        literal=literal_answerer.answer(inference_message,history[-3:],persona,evidence,question)
                    candidates={}
                    for name,raw in (('literal',literal),('memory',memory)):
                        if name=='literal' and (not isinstance(raw,dict) or set(raw)!={'status','message','memory_summaries','sources','figures','selected_memory_ids','selected_source_refs'}): raise ValueError()
                        if name=='memory' and (not isinstance(raw,dict) or set(raw)!={'status','message','memory_summaries','sources','figures','selected_memory_ids'}): raise ValueError()
                        if name=='literal' and ((raw['status']=='answered' and not raw['selected_source_refs']) or (raw['status']=='unknown' and raw != {'status':'unknown','message':'기록에서 확인하기 어렵습니다.','memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[],'selected_source_refs':[]})): raise ValueError()
                        validated=validate_candidate(raw)
                        if validated['status']=='answered':
                            visible={'source_quotes':[{k:source.get(k) for k in ('id','kind','source_id','narrator_id','quote','locator')} for source in validated['sources']], 'ai_research_memos':validated['memory_summaries']}
                            if validated['figures']: visible['figures']=[{k:f[k] for k in ('id','text','unverified','relation') if k in f} for f in validated['figures']]
                            if len(json.dumps(visible,ensure_ascii=False,allow_nan=False))<=10000: candidates[name]=visible
                    if not candidates: return {'status':'unknown','message':'기록에서 확인하기 어렵습니다.','memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[]}
                    if len(candidates)==1: return literal if 'literal' in candidates else memory
                    choice=answer_comparator({'current':inference_message,'history':history[-3:]},candidates)
                    if not isinstance(choice,str) or choice not in (*candidates,'none'): raise ValueError()
                    if choice=='none': return {'status':'unknown','message':'기록에서 확인하기 어렵습니다.','memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[]}
                    return literal if choice=='literal' else memory
                if literal_enabled and prior and prior['source_only'] and dependent:
                    return literal_answerer.answer(inference_message,history[-3:],persona,evidence,question)
                if literal_first:
                    result=literal_answerer.answer(inference_message,history[-3:],persona,evidence,question)
                    if not isinstance(result,dict) or result.get('status') not in ('answered','unknown'): raise ValueError()
                    if result['status']=='answered': return result
                    expected={'status':'unknown','message':'기록에서 확인하기 어렵습니다.','memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[],'selected_source_refs':[]}
                    if result != expected: raise ValueError()
                    result=memory_answerer.answer(inference_message,history[-3:],persona,ids)
                    if not focused_quotes: return result
                    if not isinstance(result,dict) or set(result)!={'status','message','memory_summaries','sources','figures','selected_memory_ids'} or result['status'] not in ('answered','unknown'): raise ValueError()
                    mids=result['selected_memory_ids']
                    if not isinstance(mids,list) or len(mids)>2 or any(not isinstance(i,str) for i in mids) or len(set(mids))!=len(mids): raise ValueError()
                    rows=[memory_store.get(i) for i in mids]
                    if any(row['id']!=ident for row,ident in zip(rows,mids)): raise ValueError()
                    summary_keys=('id','title','reported_summary','uncertainty','narrator_id','source_kind','ai_reviewed','human_validated')
                    summaries=[{k:r[k] for k in summary_keys} for r in rows]
                    sources=[]; figures=[]; pairs=set(); figure_ids=set(); evidence_ids=[]
                    for row in rows:
                        for source in row['evidence']:
                            key=(source['id'],source['quote'])
                            if key not in pairs: sources.append(source); pairs.add(key)
                            if source['id'] not in evidence_ids: evidence_ids.append(source['id'])
                        for figure in row['figure_refs']:
                            if figure['id'] not in figure_ids: figures.append({'relation':'same_page_reference',**figure}); figure_ids.add(figure['id'])
                    same=lambda a,b: json.dumps(a,sort_keys=True,ensure_ascii=False,allow_nan=False)==json.dumps(b,sort_keys=True,ensure_ascii=False,allow_nan=False)
                    if len(evidence_ids)>32 or not all(same(result[k],v) for k,v in (('memory_summaries',summaries),('sources',sources),('figures',figures))): raise ValueError()
                    if result['status']=='unknown':
                        if mids or result['message'] not in ('기록에서 확인하기 어렵습니다.','비교할 양쪽에 대한 기록을 확인하기 어렵습니다.'): raise ValueError()
                        return result
                    if not mids: raise ValueError()
                    lead='차분히 기록을 살펴볼게요.' if persona=='doyun' else '함께 기록을 살펴볼게요.'
                    base=lead+' 아래 내용은 AI가 검토한 연구 메모이며 원문 인용이 아닙니다.'
                    allowed=[base,base+' 비교에 필요한 기록이 충분한지 확인할 수 없습니다.']
                    if len(rows)==2 and all(r['source_kind']=='audio' and r['narrator_id'] for r in rows): allowed.append(base+' 기록의 화자 식별자: '+rows[0]['narrator_id']+', '+rows[1]['narrator_id']+'. 실제 인물의 동일 여부는 확인할 수 없습니다.')
                    if result['message'] not in allowed: raise ValueError()
                    return literal_answerer.answer_from_evidence(inference_message,history[-3:],persona,evidence,question,evidence_ids)
                result=memory_answerer.answer(inference_message,history[-3:],persona,ids)
                if literal_enabled and isinstance(result,dict) and result.get('status')=='unknown':
                    expected={'status':'unknown','message':result.get('message'),'memory_summaries':[],'sources':[],'figures':[],'selected_memory_ids':[]}
                    if result != expected or result['message'] not in ('기록에서 확인하기 어렵습니다.','비교할 양쪽에 대한 기록을 확인하기 어렵습니다.'): raise ValueError()
                    return literal_answerer.answer(inference_message,history[-3:],persona,evidence,question)
                return result
            pending+=1
            loop=asyncio.get_running_loop()
            deadline=loop.time()+MEMORY_REQUEST_SECONDS
            ready=loop.create_future()
            def publish(value):
                if not ready.done(): ready.set_result(value)
            def infer_validated():
                import copy
                try:
                    canonical=validate_candidate(infer_memory())
                except Exception:
                    try: loop.call_soon_threadsafe(publish,(False,None))
                    except RuntimeError: pass
                    raise
                try: loop.call_soon_threadsafe(publish,(True,copy.deepcopy(canonical)))
                except RuntimeError: pass
                if persona_narration and canonical['status']=='answered' and canonical['sources']:
                    try:
                        addition=narrator.narrate(message,persona,copy.deepcopy(canonical))
                        expected_ids=list(dict.fromkeys(s['id'] for s in canonical['sources']))
                        base_keys={'text','persona','source_ids','kind','verified'}
                        quote_ok=story_quotes_match(addition,canonical['sources'],reviewed_story_mode)
                        if (isinstance(addition,dict) and set(addition) in (base_keys,base_keys|{'original_quotes'}) and quote_ok
                            and isinstance(addition['text'],str) and 0<len(addition['text'])<=(1200 if reviewed_story_mode else 600)
                            and addition['persona']==persona and addition['source_ids']==expected_ids
                            and addition['kind']==('reviewed_retelling' if reviewed_story_mode else 'ai_paraphrase') and addition['verified'] is True):
                            return {**canonical,'narration':addition}
                    except Exception: pass
                return canonical
            try: fut=loop.run_in_executor(worker,infer_validated)
            except Exception:
                pending-=1
                return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
            def release_memory(done):
                nonlocal pending
                pending-=1
                if not done.cancelled(): done.exception()
            fut.add_done_callback(release_memory)
            try:
                ok,canonical=await asyncio.wait_for(asyncio.shield(ready),max(0,deadline-loop.time()))
                if not ok: raise ValueError('canonical validation failed')
            except Exception: return JSONResponse({'error':'generation','message':'요청을 처리하지 못했습니다. 다시 시도해 주세요.'},503)
            result=canonical
            remaining=min(NARRATION_WAIT_SECONDS,max(0,deadline-loop.time()))
            if remaining>0:
                try: result=await asyncio.wait_for(asyncio.shield(fut),remaining)
                except Exception: pass
            if not authenticated(session): return JSONResponse({'error':'auth'},401)
            return result
        if search_pending>=4: return JSONResponse({'error':'busy','message':'검색 요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
        search_pending+=1
        loop=asyncio.get_running_loop()
        search_future=loop.run_in_executor(search_worker,lambda:(retriever.search(message,history[-3:],12) if retriever else corpus.search(query,6)))
        def release_search(_):
            nonlocal search_pending
            search_pending-=1
        search_future.add_done_callback(release_search)
        try: candidates=await asyncio.wait_for(asyncio.shield(search_future),45)
        except Exception: return JSONResponse({'error':'search','message':'검색에 실패했습니다. 잠시 후 다시 시도해 주세요.'},503)
        figures=[]
        if not candidates: return {'status':'unknown','message':'질문에 맞는 인용 근거를 찾지 못했습니다. 사진 캡션은 확인되지 않은 자료입니다.','sources':[],'figures':figures}
        if pending>=3: return JSONResponse({'error':'busy','message':'요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
        selected=[]
        try:
            if retriever:
                canonical_candidates=[]
                for supplied in candidates:
                    original=citations.get(supplied['id'])
                    if not original or original.get('kind') not in ('audio','book') or original.get('validation',{}).get('quote_eligible',True) is not True: raise ValueError('ineligible citation')
                    if supplied.get('kind')!=original['kind'] or supplied.get('text')!=original.get('text'): raise ValueError('citation mismatch')
                    if any(key in supplied and (key not in original or supplied[key]!=original[key]) for key in SAFE): raise ValueError('citation metadata mismatch')
                    window=supplied['retrieval_window']; start=window['start']; end=window['end']; text=original['text']
                    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(text) or text[start:end]!=window['text']: raise ValueError('window mismatch')
                    canonical_candidates.append({**original,'retrieval_window':{'start':start,'end':end,'text':window['text']}})
                candidates=canonical_candidates
                budget=4000; seen=set()
                for c in candidates:
                    if c['id'] in seen or len(seen)>=12: continue
                    w=c['retrieval_window']; start=w['start']; end=w['end']; text=c['text']
                    if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end<=len(text) or text[start:end]!=w['text']: raise ValueError('window')
                    if c.get('kind')=='audio' and len(text)<=160:
                        if start!=0 or end!=len(text): raise ValueError('short audio window')
                        if len(text)>budget: continue
                    part=w['text'][:budget]
                    if not part: break
                    selected.append({'id':c['id'],'kind':c.get('kind'),'text':part,'source_start':start})
                    budget-=len(part); seen.add(c['id'])
            else:
                for c in candidates:
                    nearby=corpus.audio_context.get(c['id'],[])[:6]
                    item={'id':c['id'],'kind':c.get('kind'),'text':excerpt(c['text'],message,300 if nearby else 600)}
                    if nearby: item['context']=[{'id':x['id'],'text':excerpt(x['text'],message,50)} for x in nearby]
                    selected.append(item)
        except Exception: return JSONResponse({'error':'search','message':'검색에 실패했습니다. 잠시 후 다시 시도해 주세요.'},503)
        pending+=1
        def infer():
            with GPU_LOCK: return model(selector_question,selected)
        loop=asyncio.get_running_loop(); fut=loop.run_in_executor(worker,infer)
        # A timed out or cancelled worker remains counted until it actually exits.
        fut.add_done_callback(lambda f: release())
        def release():
            nonlocal pending
            pending-=1
        try:
            raw,finish=await asyncio.wait_for(asyncio.shield(fut),45); choices=validate_selection(raw,selected,finish)
            choices=choices[:2 if re.search(r'비교|차이|각각|서로',message) else 1]
        except asyncio.TimeoutError: return JSONResponse({'error':'timeout','message':'응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.'},503)
        except Exception: return JSONResponse({'error':'generation','message':'자료 선택에 실패했습니다. 다시 시도해 주세요.'},503)
        lookup={c['id']:c for c in candidates}
        if retriever:
            # Legacy injected selectors have no span: only an unambiguous window match is accepted.
            try:
                for choice in choices:
                    candidate=next(c for c in selected if c['id']==choice['id'])
                    if 'start' not in choice:
                        text=candidate['text']; quote=choice['quote']; pos=text.find(quote)
                        if pos<0 or text.find(quote,pos+1)>=0: raise ValueError('ambiguous span')
                        choice.update(start=candidate['source_start']+pos,end=candidate['source_start']+pos+len(quote))
                if search_pending>=4: return JSONResponse({'error':'busy','message':'검색 요청이 많습니다. 잠시 후 다시 시도해 주세요.'},429)
                search_pending+=1
                def check_choices():
                    if verifier_engine=='qwen':
                        return [verifier(message,history[-3:],x['quote']) is True for x in choices]
                    return [retriever.relevance(message,history[-3:],x['quote'],lookup[x['id']]) for x in choices]
                verify=loop.run_in_executor(search_worker,check_choices)
                verify.add_done_callback(release_search)
                scores=await asyncio.wait_for(asyncio.shield(verify),45)
                choices=[x for x,score in zip(choices,scores) if (score is True if verifier_engine=='qwen' else isinstance(score,(int,float)) and 0.5<=score<=1)]
                if not authenticated(request.cookies.get('asan_session','')): return JSONResponse({'error':'auth'},401)
            except Exception: return JSONResponse({'error':'search','message':'자료 확인에 실패했습니다. 잠시 후 다시 시도해 주세요.'},503)
        else: choices=filter_book_quotes(choices,lookup,message,history)
        sources=[]
        for x in choices:
            source=dict(safe(lookup[x['id']]),quote=x['quote'])
            if retriever and lookup[x['id']].get('kind')=='book':
                source['text']=x['quote']
                source['quote_locator']={'start':x['start'],'end':x['end']}
            sources.append(source)
        if history and re.search(r'몇살|나이|수령|몇년|언제|연도|연대|시기',clean):
            signed_spans=verify_context(context_token,request.cookies.get('asan_session',''),history)
            anaphoric=bool(re.search(r'그것|그거|그곳|그분|그때|이것|이거|저것|저거',clean) or re.search(r'(?:그|이|저)\s+[가-힣]+',message))
            def linked_value(source):
                loc=source.get('quote_locator',{}); quote=source['quote']
                pattern=r'(?:^|[.!?。！？]\s*)([가-힣A-Za-z0-9]{2,30}?)(?:은|는|이|가)\s*(\d+)\s*(년|살|세|세기)(?:에\s*(?:지어|건립|건설|준공|세워|만들어|완공|설치|태어|출생)|(?:이다|였다|입니다|이었다|으로|이었))'
                for match in re.finditer(pattern,quote):
                    subject,number,unit=match.groups()
                    if re.search(r'몇살|나이|수령',clean) and unit not in ('살','세','년'): continue
                    if re.search(r'몇년',clean) and unit not in ('년','세기'): continue
                    if re.search(r'언제|연도|연대|시기',clean) and not (unit=='세기' or (unit=='년' and len(number)>=3)): continue
                    subject_pattern=r'(?<![가-힣A-Za-z0-9])'+re.escape(subject)+r'(?:은|는|이|가|을|를|의|에|과|와|\s|$)'
                    if not anaphoric and re.search(subject_pattern,message): return True
                    digest=hashlib.sha256(quote.encode()).hexdigest()
                    if re.search(subject_pattern,history[-1]) and any(x.get('id')==source['id'] and x.get('start')==loc.get('start') and x.get('end')==loc.get('end') and x.get('hash')==digest for x in signed_spans): return True
                return False
            sources=[source for source in sources if linked_value(source)]
        precision=bool(re.search(r'몇살|나이|수령|몇년|언제|연도|연대|시기|원인|때문|인해|같은(?:사람|분|인물)|동일(?:인|인물|한사람|한분)|확인(?:된|한|가능한).{0,12}(?:역사|사실|내용|기록)|(?:역사|사실|내용|기록).{0,12}확인|누구와|비교|차이|더오래|먼저',clean))
        if precision and sources:
            numeric=bool(re.search(r'몇살|나이|수령|몇년|언제|연도|연대|시기',clean))
            warning='이 발췌만으로 정확한 시기나 나이를 확정할 수 없어 원자료 확인이 필요합니다.' if numeric else '이 발췌만으로 인물이나 사건의 관계 또는 원인을 확정할 수 없어 원자료 확인이 필요합니다.'
            return {'status':'uncertain','message':warning+' 아래는 확인 전 참고할 구절입니다.','sources':sources,'figures':figures,'context_token':evidence_token(request.cookies.get('asan_session',''),message,sources)}
        return {'status':'answered' if sources else 'unknown','message':('관련 자료에서 다음 구절을 찾았습니다.' if persona=='doyun' else '함께 살펴볼 자료의 구절을 찾았어요.') if sources else '확실히 연결할 수 있는 인용을 찾지 못했습니다.','sources':sources,'figures':figures,'context_token':evidence_token(request.cookies.get('asan_session',''),message,sources)}
    return app
