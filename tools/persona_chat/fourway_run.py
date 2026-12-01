"""Reproducible local four-arm runner. Original cases and attempts are append-only."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path
from .fourway_eval import ARMS, load_jsonl, retrieval_metrics, answer_pattern_coverage


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_pin():
    root=Path(__file__).parent
    files={p.name:sha(p) for p in root.glob('*.py')}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def load_cases(root):
    path=root/'benchmark';manifest=json.loads((path/'manifest.json').read_text())
    if sha(path/'cases.jsonl')!=manifest['cases_sha256']:raise ValueError('case pin mismatch')
    for name,pin in manifest['source_pins'].items():
        if sha(name)!=pin:raise ValueError('gold source changed')
    cases=load_jsonl(path/'cases.jsonl')
    if len(cases)!=40 or len({c['id'] for c in cases})!=40:raise ValueError('case denominator mismatch')
    selected=[c for c in cases if c['generation']]
    if len(selected)!=16 or sum(c['answerable'] for c in selected)!=12:raise ValueError('generation denominator mismatch')
    return cases,manifest


def prepare_configs(root):
    latest=json.loads(Path('output/asan1ri-web-20261107/LATEST.json').read_text())
    base=Path(latest['release']); models=json.loads((root/'embedding-build-summary.json').read_text())['models']
    original=json.loads((root/'rollback-config.json').read_text());dest=root/'configs';dest.mkdir(exist_ok=True)
    configs={}
    for arm in ARMS:
        model_key,structure=arm.split('-');model=models[model_key];overlay=(root/('hierarchy-'+model_key)).resolve()
        config=copy.deepcopy(original)
        for key in list(config):
            if key.startswith(('reviewed_stories','expected_reviewed_stories','approved_qualifiers','expected_approved_qualifiers','qualifier_review','expected_qualifier_review','visual_observations_path','expected_visual_observations','visual_observations_review','verified_media_cache','expected_media_cache')) or key=='expected_runtime_source_sha256':config.pop(key)
        config.update(expected_manifest_sha256=latest['pins']['corpus_manifest_sha256'],memory_data_path=str(base/'memory-data-v1.json'),expected_memory_data_sha256=latest['pins']['memory_data_sha256'],memory_index_path=model['index_path'],expected_memory_index_sha256=model['receipt_sha256'],embedding_model_path=model['model_path'],embedding_backend=model_key,embedding_revision=model['revision'],graphrag_graph_path=str(base/'memory-graph-v1'),expected_graphrag_graph_sha256=latest['pins']['runtime_graph_manifest_sha256'],hierarchy_overlay_path=str(overlay),expected_hierarchy_overlay_sha256=sha(overlay/'manifest.json'),retrieval_structure=structure,direct_source_review_hints=False,direct_source_compact_metadata=False,direct_source_book_context_promotion=False,visual_observations_enabled=False,graph_request_timeout_seconds=240,runtime_release_id='latest1427-fourway-'+arm)
        target=dest/(arm+'.json');target.write_text(json.dumps(config,ensure_ascii=False,indent=2));os.chmod(target,0o600)
        configs[arm]=config
    return configs


def load_components(root,configs):
    from .corpus import Corpus
    from .memory_store import MemoryStore
    from .embedding_backends import EmbeddingBackend, ComparisonMemorySearch
    from .hierarchy_retrieval import HierarchyGraphRetriever
    first=configs[ARMS[0]]; corpus=Corpus(Path(first['memory_data_path']).parent/'corpus-v3')
    store=MemoryStore(corpus,first['memory_data_path'],first['expected_memory_data_sha256'])
    searches={};retrievers={}
    for arm in ARMS:
        cfg=configs[arm];key=cfg['embedding_backend']
        if key not in searches:
            backend=EmbeddingBackend(key,cfg['embedding_model_path'],cfg['embedding_revision'])
            searches[key]=ComparisonMemorySearch(store,cfg['memory_index_path'],cfg['expected_memory_index_sha256'],backend)
        retrievers[arm]=HierarchyGraphRetriever(store,searches[key],cfg['graphrag_graph_path'],cfg['expected_graphrag_graph_sha256'],cfg['hierarchy_overlay_path'],cfg['expected_hierarchy_overlay_sha256'],mode=cfg['retrieval_structure'])
    return corpus,store,searches,retrievers


class TrackedRetriever:
    def __init__(self,base):self.base=base;self.last=None
    def __getattr__(self,key):return getattr(self.base,key)
    def retrieve(self,*args,**kwargs):
        self.last=self.base.retrieve(*args,**kwargs);return self.last
    def empty_context(self):
        self.last=self.base.empty_context();return self.last


def append(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('output/graphrag-fourway-20261108'));parser.add_argument('--phase',choices=['retrieval','generation'],required=True);parser.add_argument('--run',default='v1');args=parser.parse_args()
    root=args.root.resolve();cases,case_manifest=load_cases(root);configs=prepare_configs(root)
    run=root/('run-'+args.run);run.mkdir(exist_ok=True);output=run/(args.phase+'.jsonl')
    manifest={'phase':args.phase,'cases_sha256':case_manifest['cases_sha256'],'python_source_sha256':source_pin(),'configs':{arm:sha(root/'configs'/(arm+'.json')) for arm in ARMS},'common_pipeline':'raw-source-plan-direct-fact-delivery+Qwen27B-verifier; old reviewed voices disabled in all arms','counterbalanced_order':'rotate four arms by case ordinal; no output retries'}
    mpath=run/(args.phase+'-manifest.json')
    if mpath.exists() and json.loads(mpath.read_text())!=manifest:raise ValueError('cannot resume changed experiment')
    mpath.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    corpus,store,searches,retrievers=load_components(root,configs)
    engines={}
    if args.phase=='generation':
        from .runtime_lifecycle import initialize_reviewed_model_worker
        from .memory_answer import GemmaMemorySelector
        from .graph_persona import GraphPersonaEngine,GraphPersonaComposer,GraphPersonaVerifier,load_profiles
        from .graph_plan import GraphQuestionRouter,SourceAnswerPlanner
        initialize_reviewed_model_worker();cfg=configs[ARMS[0]]
        generator=GemmaMemorySelector(cfg['model_path']);verifier=GemmaMemorySelector(cfg['comparison_model_path'])
        profiles=load_profiles(cfg['persona_profiles_path'],cfg['expected_persona_profiles_sha256'])
        for arm,retriever in retrievers.items():
            tracker=TrackedRetriever(retriever)
            engines[arm]=GraphPersonaEngine(store,tracker,GraphPersonaComposer(generator,direct_plan_delivery=True),GraphPersonaVerifier(verifier),profiles,question_router=GraphQuestionRouter(verifier),answer_planner=SourceAnswerPlanner(generator,request_coverage=True))
        print('WARMUP_BEGIN',flush=True);clock=time.monotonic();engines[ARMS[0]].warmup()
        searches['gemma2'].query_vector('준비 확인')
        append(run/'warmup.jsonl',{'elapsed_s':time.monotonic()-clock,'models':['Gemma4-31B-4bit','Qwen3.5-27B-4bit','Qwen3-Embedding-0.6B','EmbeddingGemma2-text']});print('WARMUP_DONE',flush=True)
    done={(a['case_id'],a['arm']) for a in load_jsonl(output)}
    selected=[c for c in cases if args.phase=='retrieval' or c['generation']]
    for ordinal,case in enumerate(selected):
        order=ARMS[ordinal%4:]+ARMS[:ordinal%4]
        for arm in order:
            if (case['id'],arm) in done:continue
            if (root/'STOP').exists():print('STOP_REQUESTED',flush=True);return
            start=time.monotonic();attempt={'case_id':case['id'],'arm':arm,'question':case['question'],'persona':case['persona'],'answerable':case['answerable']}
            try:
                if args.phase=='retrieval':
                    context=retrievers[arm].retrieve(case['question'],[],limit=6)
                    attempt.update(status='OK',context=context,metrics=retrieval_metrics(case,context['records']))
                else:
                    from .rag_trace import capture_trace
                    events=[]
                    def observe(event):events.append({'elapsed_s':round(time.monotonic()-start,6),**event})
                    engine=engines[arm]
                    with capture_trace(observe):result=engine.answer(case['question'],[],case['persona'],[],dialogue=[])
                    valid=engine.validate_result(result,case['persona'],current=case['question'],history=[],prior_memory_ids=[],dialogue=[])
                    if not valid:raise ValueError('generation proof/result validation failed')
                    result.pop('_generation_proof',None)
                    context=engine.retriever.last or engine.retriever.empty_context()
                    attempt.update(status='OK',validated=True,result=result,context=context,events=events,pattern_coverage=answer_pattern_coverage(case,result),retrieval_metrics=retrieval_metrics(case,context['records']))
            except Exception as exc:
                chain=[];error=exc
                for _ in range(5):
                    if error is None:break
                    chain.append({'type':type(error).__name__,'message':str(error)[:600]});error=error.__context__
                attempt.update(status='ERROR',validated=False,errors=chain)
                if args.phase=='retrieval':attempt['metrics']={'facts_total':len(case.get('required_facts',[])),'facts_recalled':0,'complete':False,'contaminated':False}
            attempt['elapsed_s']=round(time.monotonic()-start,6);append(output,attempt)
            print(json.dumps({'phase':args.phase,'case':case['id'],'arm':arm,'status':attempt['status'],'answer_status':attempt.get('result',{}).get('status'),'elapsed_s':attempt['elapsed_s'],'completed':len(done)+1,'total':len(selected)*4}),flush=True)
            done.add((case['id'],arm))
    print('PHASE_COMPLETE',args.phase,len(done),flush=True)

if __name__=='__main__':main()
