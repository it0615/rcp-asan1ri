"""Frozen-case comparison metrics; failures and abstentions remain explicit."""
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np

ARMS=('qwen-existing','qwen-cluster','gemma2-existing','gemma2-cluster')


def _norm(value):
    return re.sub(r'\s+','',str(value))


def fact_recalled(fact, records):
    allowed=set(fact.get('acceptable_memory_ids',[]))
    evidence=set(fact.get('acceptable_evidence_ids',[]))
    quotes=[_norm(q if isinstance(q,str) else q.get('quote','')) for q in fact.get('quotes',[])]
    for record in records:
        if allowed and record['id'] not in allowed:continue
        for source in record.get('evidence',[]):
            if source['id'] not in evidence:continue
            text=_norm(source.get('quote',''))
            if any(q and q in text for q in quotes):return True
            # Explicit locator facts are publication metadata, never event dates.
            expected=fact.get('expected_metadata',{})
            if expected and all(source.get('locator',{}).get(k)==v for k,v in expected.items()):return True
    return False


def retrieval_metrics(case, records):
    facts=case.get('required_facts',[])
    recalled=[fact_recalled(f,records) for f in facts]
    forbidden={i.removeprefix('memory:') for i in case.get('forbidden_memory_ids',[])+case.get('forbidden_targets',[])}
    return {'facts_total':len(facts),'facts_recalled':sum(recalled),
            'complete':bool(case['answerable'] and facts and all(recalled)),
            'contaminated':bool(forbidden & {r['id'] for r in records})}


def answer_pattern_coverage(case,result):
    text=result.get('narration',{}).get('text') or result.get('message','')
    checks=[]
    for fact in case.get('required_facts',[]):
        pats=fact.get('patterns',[])
        checks.append(any(re.search(p,text,re.I) for p in pats) if pats else False)
    return {'facts_total':len(checks),'facts_matched':sum(checks),'complete':bool(checks and all(checks))}


def summarize_arm(arm,cases,attempts,reviews,retrieval_attempts=()):
    selected=[c for c in cases if c.get('generation')]
    generation_rows=[a for a in attempts if a.get('arm',arm)==arm]
    lookup={a['case_id']:a for a in generation_rows}
    generation_counts=Counter(a['case_id'] for a in generation_rows)
    generation_duplicates=sum(n-1 for n in generation_counts.values())
    generation_foreign=len(set(generation_counts)-{c['id'] for c in selected})
    correct=unknown=harmful=invalid=errors=missing=unreviewed=review_errors=0; elapsed=[]
    for case in selected:
        attempt=lookup.get(case['id'])
        if attempt is None:missing+=1;continue
        if isinstance(attempt.get('elapsed_s'),(int,float)):elapsed.append(attempt['elapsed_s'])
        if attempt.get('status')!='OK':errors+=1;continue
        if attempt.get('validated') is not True:invalid+=1
        review=reviews.get(case['id'])
        if (review is None or review.get('verdict') not in ('correct','partial','incorrect','correct_abstention','error') or
                type(review.get('unsupported_claims')) is not bool or type(review.get('wrong_identity_or_round')) is not bool):
            unreviewed+=1;continue
        harmful+=int(bool(review.get('unsupported_claims') or review.get('wrong_identity_or_round')))
        verdict=review.get('verdict')
        if verdict=='error':review_errors+=1
        if case['answerable'] and verdict=='correct':correct+=1
        if not case['answerable'] and verdict=='correct_abstention' and attempt.get('result',{}).get('status') in ('unknown','answered','uncertain'):unknown+=1
    rr=[a for a in retrieval_attempts if a.get('arm',arm)==arm]
    retrieval_counts=Counter(a['case_id'] for a in rr)
    retrieval_missing=len({c['id'] for c in cases}-set(retrieval_counts))
    retrieval_duplicates=sum(n-1 for n in retrieval_counts.values())
    retrieval_foreign=len(set(retrieval_counts)-{c['id'] for c in cases})
    total_facts=sum(a.get('metrics',{}).get('facts_total',0) for a in rr)
    found=sum(a.get('metrics',{}).get('facts_recalled',0) for a in rr)
    ret_errors=sum(a.get('status')!='OK' for a in rr)
    return {'arm':arm,'generation_total':len(selected),'answerable_total':sum(c['answerable'] for c in selected),
            'unanswerable_total':sum(not c['answerable'] for c in selected),'answerable_correct':correct,
            'unanswerable_correct':unknown,'harmful':harmful,'errors':errors,'missing':missing,'unreviewed':unreviewed,'review_errors':review_errors,
            'invalid_provenance':invalid,'generation_duplicates':generation_duplicates,'generation_foreign':generation_foreign,
            'retrieval_cases':len(rr),'retrieval_errors':ret_errors,'retrieval_missing':retrieval_missing,
            'retrieval_duplicates':retrieval_duplicates,'retrieval_foreign':retrieval_foreign,
            'retrieval_fact_recall':found/total_facts if total_facts else 0.0,
            'retrieval_facts_found':found,'retrieval_facts_total':total_facts,
            'retrieval_complete':sum(a.get('metrics',{}).get('complete',False) for a in rr),
            'contaminated_cases':sum(a.get('metrics',{}).get('contaminated',False) for a in rr),
            'p50_s':float(np.percentile(elapsed,50)) if elapsed else None,
            'p95_s':float(np.percentile(elapsed,95)) if elapsed else None,
            'eligible':not(harmful or errors or missing or invalid or unreviewed or review_errors or ret_errors or generation_duplicates or generation_foreign or retrieval_missing or retrieval_duplicates or retrieval_foreign)}


def choose_arm(summaries):
    eligible=[s for s in summaries if s['eligible']]
    if not eligible:return None
    baseline=next((s for s in summaries if s['arm']=='qwen-existing'),None)
    if baseline:
        eligible=[s for s in eligible if s['answerable_correct']>=baseline['answerable_correct']]
    if not eligible:return None
    return min(eligible,key=lambda s:(-s['answerable_correct'],-s.get('unanswerable_correct',0),-s['retrieval_fact_recall'],s['contaminated_cases'],s.get('p50_s') or float('inf'),s['arm']))['arm']


def load_jsonl(path):
    path=Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
