"""Hash-bound, independently AI-reviewed voices for shared canonical memories."""
import copy
import hashlib
import json
import re
from pathlib import Path
from .guide_presentation import presented_voice


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def source_quote_supplement(sources):
    """Exact, bounded quotations shown beside the story, never rewritten."""
    if not isinstance(sources,list) or not sources:return []
    if any(not isinstance(s,dict) for s in sources):return []
    kinds={s.get('kind') for s in sources}
    if len(kinds)!=1 or not kinds<={'book','audio'} or len({s.get('source_id') for s in sources})!=1:return []
    quotes=[]
    for source in sources:
        if (not isinstance(source.get('id'),str) or not isinstance(source.get('quote'),str) or not source['quote'].strip()):return []
        ident,quote=source['id'],source['quote']
        if any(q['id']==ident and quote in q['quote'] for q in quotes):continue
        quotes=[q for q in quotes if not (q['id']==ident and q['quote'] in quote)]
        quotes.append({'id':ident,'quote':quote})
    return quotes if sum(len(q['quote']) for q in quotes)<=1600 else []


def book_quote_supplement(sources):
    if not isinstance(sources,list) or any(not isinstance(s,dict) or s.get('kind')!='book' for s in sources):return []
    return source_quote_supplement(sources)


class ReviewedStoryStore:
    def __init__(self,memory_store,path,expected_sha256):
        try:
            raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError()
            data=json.loads(raw)
            if (data['schema_version']!=1 or data['research_private'] is not True or
                data['human_validated'] is not False or
                data['memory_dataset_sha256']!=memory_store.dataset_sha256 or
                data['source_corpus_manifest_sha256']!=memory_store.source_corpus_manifest_sha256 or
                not isinstance(data['records'],list)):raise ValueError()
            records={}
            for row in data['records']:
                ident=row['id'];memory=memory_store.get(ident);review=row['review'];voices=row['voices']
                proof=memory_store.reviewed_story(ident)
                if (ident in records or row['canonical_memory_sha256']!=digest(memory) or
                    not isinstance(voices,dict) or set(voices)!={'doyun','seoyeon'} or
                    any(not isinstance(t,str) or not t.strip() or len(t)>500 for t in voices.values()) or
                    voices['doyun']==voices['seoyeon'] or row['voices_sha256']!=digest(voices) or
                    review['verdict']!='supported' or review['voices_sha256']!=digest(voices) or
                    review['ai_reviewer_model']!='gpt-6.1-terra' or
                    not re.fullmatch('[0-9a-f]{64}',review['card_sha256']) or
                    review['card_sha256']!=proof['review']['reviewed_card_sha256'] or
                    review['card_sha256']!=digest(proof['card']) or voices!=proof['card']['voices'] or
                    row['author_context']!=proof['builder_context'] or row['reviewer_context']!=proof['reviewer_context'] or
                    any(row[k] is not False for k in ('human_validated','resident_confirmed','public_allowed','chatbot_eligible')) or
                    not isinstance(row['author_context'],str) or not row['author_context'].strip() or
                    not isinstance(row['reviewer_context'],str) or not row['reviewer_context'].strip() or
                    row['author_context']==row['reviewer_context']):raise ValueError()
                records[ident]={'memory':copy.deepcopy(memory),'voices':copy.deepcopy(voices)}
            if set(records)!={m['id'] for m in memory_store.memories}:raise ValueError()
            self._records=records
            self.dataset_sha256=data['memory_dataset_sha256']
        except (OSError,KeyError,TypeError,ValueError,UnicodeError):
            raise ValueError('invalid reviewed story snapshot') from None

    @property
    def count(self):return len(self._records)

    @property
    def topic_count(self):return sum(row['memory'].get('story_scope')=='topic' for row in self._records.values())

    def reviewed_voice(self,ident,persona):
        """Return the complete hash-validated voice without presentation framing."""
        if persona not in ('doyun','seoyeon'):raise ValueError('invalid persona')
        return self._records[ident]['voices'][persona]

    def selection_record(self,ident):
        row=self._records[ident];memory=row['memory']
        groups={}
        for source in memory['evidence']:
            key=(source['source_id'],source.get('narrator_id'))
            ids=groups.setdefault(key,[])
            if source['id'] not in ids:ids.append(source['id'])
        return {**{k:copy.deepcopy(memory[k]) for k in ('id','title','source_kind','narrator_id','uncertainty')},
                'voices':{persona:presented_voice(ident,persona,body) for persona,body in row['voices'].items()},
                'story_scope':memory.get('story_scope','atomic'),
                'original_quotes':source_quote_supplement(memory['evidence']),
                'source_context':[{'source_id':sid,'narrator_id':actor,'evidence_ids':ids} for (sid,actor),ids in groups.items()]}

    def narrate(self,question,persona,canonical_result):
        """Read stored prose only; the current question cannot create new facts."""
        if persona not in ('doyun','seoyeon') or canonical_result.get('status')!='answered':return None
        try:
            ids=[m['id'] for m in canonical_result.get('memory_summaries',[])]
            if not 1<=len(ids)<=2 or len(set(ids))!=len(ids):return None
            rows=[self._records[i] for i in ids]
            expected=[];seen=set()
            for row in rows:
                for source in row['memory']['evidence']:
                    pair=(source['id'],source['quote'])
                    if pair not in seen:expected.append(source);seen.add(pair)
            supplied=canonical_result.get('sources',[])
            keys=('id','kind','source_id','narrator_id','locator','quote')
            project=lambda source:{k:source.get(k) for k in keys}
            if [project(s) for s in supplied]!=[project(s) for s in expected]:return None
            texts=[presented_voice(ident,persona,r['voices'][persona]) for ident,r in zip(ids,rows)]
            connector=' 별도의 기록도 함께 살펴보겠습니다. ' if persona=='doyun' else ' 별도의 기록에도 이런 이야기가 남아 있어요. '
            text=connector.join(texts)
            if len(text)>1200:return None
            result={'text':text,'persona':persona,'source_ids':list(dict.fromkeys(s['id'] for s in expected)),
                    'kind':'reviewed_retelling','verified':True}
            quotes=source_quote_supplement(expected)
            if quotes:result['original_quotes']=quotes
            return result
        except (KeyError,TypeError,ValueError):return None
