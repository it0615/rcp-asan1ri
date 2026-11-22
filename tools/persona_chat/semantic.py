"""Pinned, read-only semantic index receipts and local retrieval primitives."""
import hashlib, json, os
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def fingerprint(path):
    path=Path(path)
    return {str(p.relative_to(path)):sha(p) for p in sorted(path.rglob('*')) if p.is_file()}


def write_receipt(index,corpus,models):
    index,corpus=Path(index),Path(corpus)
    receipt={'version':2,'index':{n:sha(index/n) for n in ('chunks.jsonl','embeddings.npy')},'corpus':{n:sha(corpus/n) for n in ('manifest.json','citations.jsonl')},'models':[fingerprint(m) for m in models]}
    path=index/'receipt.json'
    with path.open('x') as f: json.dump(receipt,f,sort_keys=True,ensure_ascii=False,indent=2)
    return sha(path)


def verify_receipt(index,corpus,models,expected):
    index,corpus=Path(index),Path(corpus); path=index/'receipt.json'
    if not expected or sha(path)!=expected: raise ValueError('receipt mismatch')
    receipt=json.loads(path.read_text())
    if receipt.get('version')!=2 or receipt['index']!={n:sha(index/n) for n in ('chunks.jsonl','embeddings.npy')} or receipt['corpus']!={n:sha(corpus/n) for n in ('manifest.json','citations.jsonl')} or receipt['models']!=[fingerprint(m) for m in models]: raise ValueError('index, corpus, or model mismatch')
    return receipt


def validate_chunks(chunks,docs):
    for c in chunks:
        d=docs.get(c['id']); a=c['start']; b=c['end']
        if not d or d['kind']!=c['kind'] or d['kind'] not in ('audio','book') or not 0<=a<b<=len(d['text']) or d['text'][a:b]!=c['text']:
            raise ValueError('invalid literal chunk')
        for neighbor in c.get('context',[]):
            n=docs.get(neighbor['id'])
            if not n or n['text']!=neighbor['text'] or n['kind']!='audio' or d['kind']!='audio' or not d.get('source_id') or not d.get('narrator_id') or n['source_id']!=d['source_id'] or n['narrator_id']!=d['narrator_id']:
                raise ValueError('invalid context')
            try:
                a=d['locator']; b=n['locator']
                ar=a['sample_rate']; br=b['sample_rate']
                if ar<=0 or br<=0: raise ValueError('invalid sample rate')
                gap=max(0, b['start_sample']/br-a['end_sample']/ar, a['start_sample']/ar-b['end_sample']/br)
                if gap>30: raise ValueError('distant context')
            except (KeyError,TypeError,ZeroDivisionError): raise ValueError('invalid context locator')


# One lock shared by all instances; application selector must use this same lock.
import threading
GPU_LOCK = threading.RLock()


def retrieval_query(current, history):
    """Keep natural wording; only anaphoric questions inherit the last topic."""
    import re
    if not isinstance(current,str) or not current.strip(): raise ValueError('empty question')
    previous=next((x for x in reversed(history) if isinstance(x,str) and x.strip()),None)
    if previous and re.search(r'그(?:곳|것|거|분|때|사람|나무|다리|이야기|자료|사진)|거기|그것|그런|이(?:곳|것|분)|그는|그녀|해당|그럼|그러면',current):
        return current+'\n이전 질문의 주제: '+previous
    return current


class LocalModels:
    """Lazy, offline-only Qwen models; scores are heuristic relevance, not truth."""
    PREFIX='<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    SUFFIX='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    def __init__(self,embedding_path,reranker_path):
        self.embedding_path=str(embedding_path); self.reranker_path=str(reranker_path)
        self.em=None; self.rm=None

    def embed(self,query):
        import numpy as np, torch
        from transformers import AutoTokenizer, AutoModel
        with GPU_LOCK:
            os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
            if self.em is None:
                self.et=AutoTokenizer.from_pretrained(self.embedding_path,local_files_only=True,trust_remote_code=False,padding_side='left')
                self.em=AutoModel.from_pretrained(self.embedding_path,local_files_only=True,trust_remote_code=False,dtype=torch.float16).to('mps').eval()
            text='Instruct: Given a question, retrieve relevant passages that answer the question\nQuery: '+query
            x=self.et([text],padding=True,truncation=True,max_length=512,return_tensors='pt').to('mps')
            with torch.inference_mode(): v=torch.nn.functional.normalize(self.em(**x).last_hidden_state[:,-1,:].float(),p=2,dim=1)
            return np.array(v.cpu().numpy()[0],copy=True)

    def rerank(self,query,passages):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        with GPU_LOCK:
            os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
            if self.rm is None:
                self.rt=AutoTokenizer.from_pretrained(self.reranker_path,local_files_only=True,trust_remote_code=False,padding_side='left')
                self.rm=AutoModelForCausalLM.from_pretrained(self.reranker_path,local_files_only=True,trust_remote_code=False,dtype=torch.float16).to('mps').eval()
            t=self.rt; prefix=t.encode(self.PREFIX,add_special_tokens=False); suffix=t.encode(self.SUFFIX,add_special_tokens=False)
            yes=t.convert_tokens_to_ids('yes'); no=t.convert_tokens_to_ids('no'); sequences=[]
            # Preserve the chat scaffold; truncate only the pair content.
            available=768-len(prefix)-len(suffix)
            if available<=0: raise ValueError('reranker scaffold too long')
            for passage in passages:
                head=t.encode('<Instruct>: Given a question, retrieve relevant passages that answer the question\n<Query>: ',add_special_tokens=False)
                separator=t.encode('\n<Document>: ',add_special_tokens=False)
                budget=available-len(head)-len(separator)
                if budget<2: raise ValueError('reranker pair scaffold too long')
                question=t.encode(query,add_special_tokens=False)[:budget//2]
                document=t.encode(passage,add_special_tokens=False)[:budget-len(question)]
                sequences.append(prefix+head+question+separator+document+suffix)
            out=[]
            for i in range(0,len(sequences),2):
                x=t.pad({'input_ids':sequences[i:i+2]},padding=True,return_tensors='pt').to('mps')
                with torch.inference_mode(): scores=torch.softmax(self.rm(**x).logits[:,-1,[no,yes]].float(),dim=-1)[:,1]
                out.extend(scores.cpu().tolist())
            return out


class SemanticRetriever:
    """Verified snapshot plus bounded local hybrid retrieval. No factual claims."""
    def __init__(self,corpus,index_path,models,expected_receipt_sha256):
        import io, numpy as np
        index=Path(index_path); paths=[Path(models['embedding_path']),Path(models['reranker_path'])]
        receipt=verify_receipt(index,corpus.root,paths,expected_receipt_sha256)
        cb=(index/'chunks.jsonl').read_bytes(); vb=(index/'embeddings.npy').read_bytes()
        if hashlib.sha256(cb).hexdigest()!=receipt['index']['chunks.jsonl'] or hashlib.sha256(vb).hexdigest()!=receipt['index']['embeddings.npy']: raise ValueError('index changed during load')
        self.chunks=[json.loads(line) for line in cb.splitlines() if line.strip()]
        self.docs={c['id']:c for c in corpus.citations}; validate_chunks(self.chunks,self.docs)
        self.vectors=np.array(np.load(io.BytesIO(vb),allow_pickle=False),copy=True)
        if self.vectors.ndim!=2 or self.vectors.shape[0]!=len(self.chunks) or self.vectors.shape[1]<1 or not np.issubdtype(self.vectors.dtype,np.floating) or not np.isfinite(self.vectors).all() or (np.linalg.norm(self.vectors,axis=1)==0).any(): raise ValueError('invalid vectors')
        self.vectors.setflags(write=False); self.corpus=corpus
        for c in self.chunks:
            d=self.docs[c['id']]
            if d.get('validation',{}).get('quote_eligible',True) is not True: raise ValueError('ineligible citation')
        self.models=LocalModels(*paths); self.embedder=models.get('embedder',self.models.embed); self.reranker=models.get('reranker',self.models.rerank)

    def _scores(self,query,passages):
        import math
        with GPU_LOCK: scores=list(self.reranker(query,passages))
        if len(scores)!=len(passages) or any(not math.isfinite(float(s)) or not 0<=float(s)<=1 for s in scores): raise ValueError('invalid reranker scores')
        return [float(s) for s in scores]

    def search(self,current,history,limit=12):
        import numpy as np
        query=retrieval_query(current,history)
        if not isinstance(limit,int) or limit<0: raise ValueError('invalid limit')
        if not limit: return []
        with GPU_LOCK: q=np.asarray(self.embedder(query),dtype=float)
        if q.ndim!=1 or len(q)!=self.vectors.shape[1] or not np.isfinite(q).all() or np.linalg.norm(q)==0: raise ValueError('invalid query vector')
        q=q/np.linalg.norm(q); similarity=self.vectors@q
        from .search import rank, frequencies
        # Score lexical matches against literal windows, not entire citations.
        # The window identity remains intact until reranking has chosen a
        # representative for each citation.
        window_docs=[{'id':str(i),'text':c['text']} for i,c in enumerate(self.chunks)]
        lexical_windows=[int(x['id']) for x in rank(window_docs,query,limit=50,df=frequencies(window_docs))]
        dense_windows=[int(i) for i in np.argsort(-similarity,kind='stable')]
        def unique_citations(indices, maximum):
            out=[]; seen=set()
            for i in indices:
                ident=self.chunks[i]['id']
                if ident not in seen: seen.add(ident); out.append(i)
                if len(out)>=maximum: break
            return out
        lexical_windows=unique_citations(lexical_windows,30)
        best_dense={}
        for i in dense_windows: best_dense.setdefault(self.chunks[i]['id'],i)
        dense_windows=unique_citations(dense_windows,30)
        pool=list(dict.fromkeys(lexical_windows+dense_windows))
        pool.sort(key=lambda i:-sum(1/(61+ls.index(i)) for ls in (lexical_windows,dense_windows) if i in ls))
        pool=pool[:40]
        for i in list(dict.fromkeys(lexical_windows[:4]+dense_windows[:4])):
            for neighbor in self.chunks[i].get('context',[]):
                j=best_dense.get(neighbor['id'])
                if j is not None and j not in pool: pool.append(j)
        def passage(i):
            c=self.chunks[i]
            return c['text']+(' \n인접 발언 (별도 출처): '+' '.join(n['text'] for n in c.get('context',[])) if c.get('context') else '')
        scores=self._scores(query,[passage(i) for i in pool])
        reranked=[pool[i] for i in sorted(range(len(pool)),key=lambda i:-scores[i])]
        # Reranking decides the representative window before any source ID
        # is deduplicated; ties are stable in pool order.
        chosen={}
        for i in reranked: chosen.setdefault(self.chunks[i]['id'],i)
        reranked_unique=unique_citations(reranked,len(reranked))
        ordered=[]
        for rank_index in range(4):
            for ranks in (lexical_windows,dense_windows,reranked_unique):
                if rank_index<len(ranks):
                    ident=self.chunks[ranks[rank_index]]['id']
                    if ident not in ordered: ordered.append(ident)
        for ident in list(ordered):
            for n in self.chunks[chosen[ident]].get('context',[]):
                if n['id'] in chosen and n['id'] not in ordered: ordered.append(n['id'])
        result=[]; chars=0
        for ident in ordered:
            c=self.chunks[chosen[ident]]; text=c['text']
            if chars+len(text)>4000: continue
            item=dict(self.docs[ident]); item['retrieval_window']={'start':c['start'],'end':c['end'],'text':text}; result.append(item); chars+=len(text)
            if len(result)>=min(limit,12): break
        return result

    def relevance(self,current,history,quote,citation):
        doc=self.docs.get(citation.get('id'))
        if not doc or not isinstance(quote,str) or not quote.strip() or quote not in doc['text'] or doc['kind']=='figure': raise ValueError('quote not grounded')
        return self._scores(retrieval_query(current,history),[quote])[0]
