"""Compile fully accounted, independently reviewed shared stories without new facts."""
import copy
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from .memory_store import MemoryStore
from .reviewed_story_store import ReviewedStoryStore,digest


def _private_json(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,sort_keys=True,indent=2)
        stream.write('\n')


def _latest_review(checks):
    if not checks:raise ValueError('current item has no review')
    latest,owner=checks[-1]
    for earlier,previous in checks[:-1]:
        changed=(earlier['verdict']!=latest['verdict'] or earlier.get('voice_verdicts')!=latest.get('voice_verdicts'))
        if changed and previous['reviewer_context']!=owner['reviewer_context']:
            raise ValueError('conflicting independent review contexts')
    return latest,owner


def compile_reviewed_stories(corpus,assignments,authors,review_reports,destination):
    try:return _compile_reviewed_stories(corpus,assignments,authors,review_reports,destination)
    except Exception:raise ValueError('reviewed story compilation rejected') from None


def _compile_reviewed_stories(corpus,assignments,authors,review_reports,destination):
    """Reject missing inputs/reviews; a supplied review is never generated here."""
    try:
        root=Path(corpus.root)
        manifest_raw=(root/'manifest.json').read_bytes();pin=hashlib.sha256(manifest_raw).hexdigest()
        manifest=json.loads(manifest_raw)
        for name,expected in manifest['outputs'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError('source drift')
        citations={c['id']:c for c in map(json.loads,(root/'citations.jsonl').read_text().splitlines())}
        eligible={kind:{i for i,c in citations.items() if c['kind']==kind and
                    (c.get('validation',{}).get('transcript_audio_reviewed') is True if kind=='audio' else
                     c.get('validation',{}).get('quote_eligible') is True)} for kind in ('audio','book')}
        if set(assignments)!=set(authors):raise ValueError('incomplete authors')
        for kind,key in [('audio','audio_ids'),('book','book_ids')]:
            ids=[i for a in assignments.values() for i in a[key]]
            if len(ids)!=len(set(ids)) or set(ids)!=eligible[kind]:raise ValueError('incomplete source assignment')
        reviewed={};classified={}
        for report in review_reports:
            if (report['schema_version']!=1 or report['ai_reviewer_model']!='gpt-6.1-terra' or
                report['human_validated'] is not False or
                not isinstance(report['author_context'],str) or not report['author_context'] or
                not isinstance(report['reviewer_context'],str) or not report['reviewer_context'] or
                report['author_context']==report['reviewer_context']):raise ValueError('invalid independent review')
            for r in report['card_reviews']:
                reviewed.setdefault((report['packet'],r['id'],r['card_sha256']),[]).append((r,report))
            for key in ('audio_reviews','book_reviews'):
                for r in report[key]:classified.setdefault((report['packet'],r['id'],r['classification_sha256']),[]).append((r,report))
        cards={};coverage={};accepted_reviews={}
        for packet,author in authors.items():
            if author['packet']!=packet:raise ValueError('author identity mismatch')
            local={}
            for card in author['cards']:
                ident=card['id']
                if ident in cards or ident in local:raise ValueError('duplicate memory ID')
                owned=set(assignments[packet]['audio_ids'])|set(assignments[packet]['book_ids'])
                if card['source_kind'] not in eligible or not card['evidence']:raise ValueError('invalid evidence kind')
                for ref in card['evidence']:
                    if ref['id'] not in owned or ref['id'] not in eligible[card['source_kind']]:
                        raise ValueError('unreviewed or unassigned evidence')
                    if not isinstance(ref['quote'],str) or not ref['quote'].strip() or ref['quote'] not in citations[ref['id']]['text']:
                        raise ValueError('invalid canonical quote')
                checks=reviewed.get((packet,ident,digest(card)),[])
                current,review_owner=_latest_review(checks)
                if (current['verdict']!='supported' or set(current['voice_verdicts'])!={'doyun','seoyeon'} or
                    any(v!='supported' for v in current['voice_verdicts'].values())):
                    raise ValueError('card or voice lacks supported current review')
                if (not isinstance(card['voices'],dict) or set(card['voices'])!={'doyun','seoyeon'} or
                    any(not isinstance(t,str) or not t.strip() or len(t)>500 for t in card['voices'].values()) or
                    card['voices']['doyun']==card['voices']['seoyeon']):raise ValueError('invalid voices')
                local[ident]=card;accepted_reviews[ident]=review_owner
            for card in local.values():
                scope=card.get('story_scope','atomic');members=card.get('member_card_ids')
                if scope not in ('atomic','topic') or (scope!='topic' and members is not None):raise ValueError('invalid story scope')
                if scope=='topic':
                    if (not isinstance(members,list) or not members or any(not isinstance(i,str) for i in members) or
                        len(members)!=len(set(members)) or any(i not in local or local[i].get('story_scope','atomic')!='atomic' for i in members)):
                        raise ValueError('invalid topic members')
                    expected={(e['id'],e['quote']) for i in members for e in local[i]['evidence']}
                    actual={(e['id'],e['quote']) for e in card['evidence']}
                    if actual!=expected:raise ValueError('topic evidence differs from reviewed members')
            for kind,key,assignment_key in [('audio','audio_coverage','audio_ids'),('book','book_coverage','book_ids')]:
                rows=author[key];ids=[r['id'] for r in rows]
                if len(ids)!=len(set(ids)) or set(ids)!=set(assignments[packet][assignment_key]):raise ValueError('source classification missing')
                allowed={'factual','question','filler','context_only','uncertain'} if kind=='audio' else {'factual','paratext','uncertain'}
                for row in rows:
                    if (row['id'] in coverage or row['status'] not in allowed or not isinstance(row['reason'],str) or
                        (row['status']!='factual' and not row['reason'].strip())):raise ValueError('invalid classification')
                    checks=classified.get((packet,row['id'],digest(row)),[])
                    current,_=_latest_review(checks)
                    if current['verdict']!='supported':raise ValueError('classification lacks supported current review')
                    refs=row['card_ids']
                    if not isinstance(refs,list) or len(set(refs))!=len(refs) or (row['status']=='factual' and not refs):raise ValueError('factual source has no memory')
                    if any(i not in local or row['id'] not in {e['id'] for e in local[i]['evidence']} for i in refs):raise ValueError('invalid classification card link')
                    coverage[row['id']]={'kind':kind,**copy.deepcopy(row),'packet':packet}
            cards.update(local)
        if not cards:raise ValueError('no supported stories')
        records=[]
        for ident,card in sorted(cards.items()):
            candidate={k:copy.deepcopy(card[k]) for k in ('id','title','reported_summary','topics','source_kind','narrator_id','evidence','uncertainty')}
            if isinstance(candidate['uncertainty'],str):
                candidate['uncertainty']=[candidate['uncertainty']] if candidate['uncertainty'].strip() else []
            for k in ('attribution_mode','narrator_ids','story_scope','member_card_ids'):
                if k in card:candidate[k]=copy.deepcopy(card[k])
            candidate.update(figure_refs=[],status='research_candidate',human_validated=False,
                resident_confirmed=False,public_allowed=False,chatbot_eligible=False,ai_builder_model='gpt-6.1-terra')
            report=accepted_reviews[ident]
            records.append({'candidate':candidate,
                'review':{'id':ident,'candidate_sha256':digest(candidate),'reviewed_card_sha256':digest(card),
                          'verdict':'supported','ai_reviewer_model':report['ai_reviewer_model'],'human_validated':False},
                'builder_context':report['author_context'],'reviewer_context':report['reviewer_context'],
                'reviewed_story_card':copy.deepcopy(card)})
        data={'schema_version':2,'dataset_id':'asan1ri-reviewed-collective-stories-20261102-v1',
              'source_corpus_manifest_sha256':pin,'research_private':True,'human_validated':False,
              'records':records,'held_records':[],'source_receipts':{},
              'review_meaning':'Source-grounded text and both voices reviewed by separate AI contexts; not human or historical verification.'}
    except (KeyError,TypeError,ValueError,OSError,UnicodeError) as exc:
        raise ValueError('curation compilation rejected: '+str(exc)) from None
    dest=Path(destination);dest.mkdir(parents=True,mode=0o700,exist_ok=False);dest.chmod(0o700)
    _private_json(dest/'memory-data-v2.json',data)
    dataset_pin=hashlib.sha256((dest/'memory-data-v2.json').read_bytes()).hexdigest()
    store=MemoryStore(corpus,dest/'memory-data-v2.json',dataset_pin)
    voice_records=[]
    for ident,card in sorted(cards.items()):
        report=accepted_reviews[ident];voices=copy.deepcopy(card['voices'])
        voice_records.append({'id':ident,'canonical_memory_sha256':digest(store.get(ident)),
            'voices':voices,'voices_sha256':digest(voices),'author_context':report['author_context'],
            'reviewer_context':report['reviewer_context'],'review':{'verdict':'supported','card_sha256':digest(card),
              'voices_sha256':digest(voices),'ai_reviewer_model':report['ai_reviewer_model']},
            'human_validated':False,'resident_confirmed':False,'public_allowed':False,'chatbot_eligible':False})
    voices={'schema_version':1,'memory_dataset_sha256':dataset_pin,'source_corpus_manifest_sha256':pin,
            'research_private':True,'human_validated':False,'records':voice_records}
    _private_json(dest/'voices.json',voices)
    voice_pin=hashlib.sha256((dest/'voices.json').read_bytes()).hexdigest()
    ReviewedStoryStore(store,dest/'voices.json',voice_pin)
    _private_json(dest/'source-classifications.json',{'source_corpus_manifest_sha256':pin,'records':list(coverage.values())})
    receipt={'schema_version':1,'memory_dataset_sha256':dataset_pin,'voices_sha256':voice_pin,
             'source_corpus_manifest_sha256':pin,'story_count':len(records),'voice_count':len(records)*2,
             'classified_audio':len(eligible['audio']),'classified_book_pages':len(eligible['book']),
             'classification_counts':dict(Counter((r['kind']+':'+r['status']) for r in coverage.values())),
             'authors_sha256':{p:digest(a) for p,a in authors.items()},
             'review_sha256':[digest(r) for r in review_reports],
             'outputs':{name:hashlib.sha256((dest/name).read_bytes()).hexdigest() for name in ('memory-data-v2.json','voices.json','source-classifications.json')}}
    _private_json(dest/'manifest.json',receipt)
    return receipt
