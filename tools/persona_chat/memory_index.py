"""Private, pinned memory retrieval. Scores are heuristic and do not establish truth."""
import hashlib
import io
import json
import re
import shutil
import tempfile
from pathlib import Path
import numpy as np
from .semantic import GPU_LOCK, fingerprint
from .search import quote_phrase, rank, terms

REVISION='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'
MODEL_TREE_SHA256='02645d8bfdaddaea7379fc588e140e64c52b1f0e82b897801011c6f803f8e7de'
POLICY={'origin':'production-pinned-qwen','model':'Qwen3-Embedding-0.6B','revision':REVISION,'document_instruction':False,'query_instruction':'Given a question, retrieve relevant passages that answer the question','padding':'left','pooling':'last_nonpadding_token','normalization':'l2','max_tokens':8192,'truncation':False,'batch_max':8,'dtype':'float16','device':'mps'}
ANAPHOR=re.compile(r'그\s*(?:곳|것|거|분|때|사람|나무|다리|이야기|자료|사진)|거기|그런|이(?:곳|것|분)|그는|그녀|해당')
TEST_POLICY={'origin':'injected-test-encoder'}

def digest(b): return hashlib.sha256(b).hexdigest()
def model_hash(path):
    files=fingerprint(path)
    if not files: raise ValueError('empty model')
    return digest(json.dumps(files,sort_keys=True,separators=(',',':')).encode())

def check_vectors(v,n,dim=None):
    a=np.asarray(v)
    if a.ndim!=2 or a.shape[0]!=n or a.shape[1]<1 or (dim is not None and a.shape[1]!=dim) or not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,rtol=1e-4,atol=1e-4): raise ValueError('invalid vectors')
    return a

class LocalEncoder:
    def __init__(self,path): self.path=Path(path); self.model=None; self._snapshot=None
    def __call__(self,texts):
        import torch
        from transformers import AutoModel, AutoTokenizer
        with GPU_LOCK:
            if self.model is None:
                if self.path.name!=REVISION or model_hash(self.path)!=MODEL_TREE_SHA256: raise ValueError('model pin mismatch at load')
                # Copy dereferenced model files into a private directory, then verify
                # exactly those bytes before and after the loaders consume them.
                snapshot=tempfile.TemporaryDirectory(prefix='memory-model-')
                target=Path(snapshot.name)
                for source in sorted(self.path.rglob('*')):
                    if source.is_file():
                        out=target/source.relative_to(self.path); out.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(source,out)
                if model_hash(target)!=MODEL_TREE_SHA256: raise ValueError('model snapshot mismatch')
                tokenizer=AutoTokenizer.from_pretrained(target,local_files_only=True,trust_remote_code=False,padding_side='left')
                model=AutoModel.from_pretrained(target,local_files_only=True,trust_remote_code=False,dtype=torch.float16).to('mps').eval()
                if model_hash(target)!=MODEL_TREE_SHA256: raise ValueError('model snapshot changed during load')
                self._snapshot=snapshot; self.tokenizer=tokenizer; self.model=model
            tokens=self.tokenizer(texts,padding=True,truncation=False,return_tensors='pt')
            if tokens['input_ids'].shape[1]>POLICY['max_tokens']: raise ValueError('document or query exceeds token bound; no truncation')
            tokens=tokens.to('mps')
            with torch.inference_mode():
                hidden=self.model(**tokens).last_hidden_state
                indices=tokens['attention_mask'].shape[1]-1-tokens['attention_mask'].flip(1).argmax(1)
                pooled=hidden[torch.arange(hidden.shape[0],device=hidden.device),indices].float()
                vectors=torch.nn.functional.normalize(pooled,p=2,dim=1)
            return np.array(vectors.cpu().numpy(),copy=True)

def build_memory_index(store,destination:Path,embedding_model_path:Path,*,encoder=None):
    dest=Path(destination); dest.mkdir(parents=True,exist_ok=False)
    docs=[{'id':r['id'],'text':store.query_text(r['id'])} for r in sorted(store.memories,key=lambda x:x['id'])]
    if not docs or len({d['id'] for d in docs})!=len(docs): raise ValueError('invalid documents')
    mh=model_hash(embedding_model_path)
    if encoder is None and (Path(embedding_model_path).name!=REVISION or mh!=MODEL_TREE_SHA256): raise ValueError('model pin mismatch')
    enc=encoder or LocalEncoder(embedding_model_path)
    batches=[]
    for start in range(0,len(docs),8):
        with GPU_LOCK: batch=enc([d['text'] for d in docs[start:start+8]])
        batches.append(check_vectors(batch,min(8,len(docs)-start)))
    vectors=np.concatenate(batches)
    (dest/'documents.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in docs),encoding='utf-8')
    np.save(dest/'vectors.npy',vectors,allow_pickle=False)
    if model_hash(embedding_model_path)!=mh: raise ValueError('model changed during build')
    receipt={'version':1,'dataset_sha256':store.dataset_sha256,'source_corpus_manifest_sha256':store.source_corpus_manifest_sha256,'model_tree_sha256':mh,'encoding_policy':POLICY if encoder is None else TEST_POLICY,'row_count':len(docs),'dimension':int(vectors.shape[1]),'files':{name:digest((dest/name).read_bytes()) for name in ('documents.jsonl','vectors.npy')}}
    (dest/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    return receipt

class MemorySearch:
    def __init__(self,store,index_path,expected_index_sha256,embedding_model_path,*,embedder=None):
        try:
            path=Path(index_path); raw=(path/'receipt.json').read_bytes()
            if digest(raw)!=expected_index_sha256: raise ValueError('receipt mismatch')
            r=json.loads(raw); files={name:(path/name).read_bytes() for name in ('documents.jsonl','vectors.npy')}
            policy=POLICY if embedder is None else TEST_POLICY
            if embedder is None and (Path(embedding_model_path).name!=REVISION or r['model_tree_sha256']!=MODEL_TREE_SHA256): raise ValueError('model pin mismatch')
            if r['version']!=1 or r['dataset_sha256']!=store.dataset_sha256 or r['source_corpus_manifest_sha256']!=store.source_corpus_manifest_sha256 or r['model_tree_sha256']!=model_hash(embedding_model_path) or r['encoding_policy']!=policy or r['files']!={name:digest(v) for name,v in files.items()}: raise ValueError('pin mismatch')
            docs=[json.loads(line) for line in files['documents.jsonl'].splitlines()]
            expected=[{'id':x['id'],'text':store.query_text(x['id'])} for x in sorted(store.memories,key=lambda x:x['id'])]
            if docs!=expected or len(docs)!=r['row_count']: raise ValueError('documents mismatch')
            vectors=check_vectors(np.load(io.BytesIO(files['vectors.npy']),allow_pickle=False),len(docs),r['dimension'])
            self._vectors=np.frombuffer(vectors.tobytes(),dtype=vectors.dtype).reshape(vectors.shape)
            self._docs=tuple((d['id'],d['text']) for d in docs)
            self._lexical_docs=tuple({'id':d['id'],'text':d['text']+'\n'+'\n'.join(e.get('quote','') for e in store.get(d['id'])['evidence'])} for d in docs)
            self.store=store; self.embedder=embedder; self.encoder=LocalEncoder(embedding_model_path)
            self._model_path=Path(embedding_model_path); self._model_hash=r['model_tree_sha256']
        except (OSError,KeyError,TypeError,ValueError,UnicodeError) as e: raise ValueError('invalid memory index') from e
    @property
    def vectors(self): return self._vectors
    @property
    def docs(self): return [{'id':ident,'text':text} for ident,text in self._docs]
    def book_author_scope(self,current):
        """Return explicit author-matched book IDs, or None without an anchor."""
        by_author={}
        for ident,_ in self._docs:
            row=self.store.get(ident)
            if row.get('source_kind')!='book': continue
            for evidence in row.get('evidence',[]):
                author=evidence.get('locator',{}).get('author')
                if isinstance(author,str) and author.strip():
                    by_author.setdefault(author.strip(),set()).add(ident)
        matched=[]
        work=r'(?:책|글|기록)(?=$|[^가-힣A-Za-z0-9]|(?:에서부터|에서의|에서만|이라고|이라는|이라면|으로는|에서도|에서|에는|에게|으로|까지|부터|에도|이며|이고|이란|이라|의|은|는|이|가|을|를|에|과|와|도|만)(?=$|[^가-힣A-Za-z0-9]))'
        author_work=r'(?:(?:님의|씨의|의)\s*|\s+)'+work
        for author in by_author:
            pattern=r'(?<![가-힣A-Za-z0-9])'+re.escape(author)+author_work
            if re.search(pattern,current): matched.append(author)
        if not matched: return None
        mentioned=set(matched)
        links=[]
        for left in by_author:
            for right in by_author:
                if left==right: continue
                pattern=(r'(?<![가-힣A-Za-z0-9])'+re.escape(left)+r'\s*(?:와|과|및|또는|,)\s*'+
                         re.escape(right)+r'(?='+author_work+r'|\s*(?:와|과|및|또는|,))')
                if re.search(pattern,current): links.append((left,right))
        changed=True
        while changed:
            before=len(mentioned)
            for left,right in links:
                if left in mentioned or right in mentioned: mentioned.update((left,right))
            changed=len(mentioned)!=before
        return set().union(*(by_author[a] for a in mentioned))
    def search(self,current:str,history:list[str],limit:int=8,prior_memory_ids:list[str]|None=None,source_kind:str|None=None,story_scope:str|None=None,lexical_reserve:int=0,*,lexical_query:str|None=None):
        if type(limit) is not int or not 0<=limit<=8 or not isinstance(history,list) or any(not isinstance(x,str) for x in history): raise ValueError('invalid search arguments')
        if not isinstance(current,str) or not current.strip(): raise ValueError('empty question')
        if lexical_query is not None and (not isinstance(lexical_query,str) or not lexical_query.strip()):raise ValueError('invalid lexical query')
        if source_kind not in (None,'audio','book','web'):raise ValueError('invalid source kind')
        if story_scope not in (None,'atomic','topic'):raise ValueError('invalid story scope')
        if type(lexical_reserve) is not int or not 0<=lexical_reserve<=2:raise ValueError('invalid lexical reserve')
        dependent=bool(ANAPHOR.search(current) or re.search(r'(?:^|\s)(?:그|이|저|해당|이런|그런|저런)\s+[가-힣]+',current))
        previous=next((h for h in reversed(history) if h.strip()),None)
        query=current+'\n이전 질문의 주제: '+previous if dependent and previous else current
        docs=self.docs
        ids={d['id'] for d in docs}
        if prior_memory_ids is not None and (not isinstance(prior_memory_ids,list) or len(prior_memory_ids)>2 or any(not isinstance(i,str) or i not in ids for i in prior_memory_ids) or len(set(prior_memory_ids))!=len(prior_memory_ids)): raise ValueError('invalid prior memories')
        if not limit: return []
        allowed=set(prior_memory_ids) if prior_memory_ids is not None else ids
        if prior_memory_ids is None:
            author_scope=self.book_author_scope(current)
            if author_scope is not None: allowed &= author_scope
        if source_kind is not None:allowed={i for i in allowed if self.store.get(i)['source_kind']==source_kind}
        if story_scope is not None:allowed={i for i in allowed if self.store.get(i).get('story_scope','atomic')==story_scope}
        if not allowed: return []
        with GPU_LOCK:
            if self.embedder is not None and model_hash(self._model_path)!=self._model_hash: raise ValueError('model changed before use')
            q=np.asarray(self.embedder(query) if self.embedder else self.encoder(['Instruct: '+POLICY['query_instruction']+'\nQuery: '+query])[0],dtype=float)
        if q.ndim!=1 or q.shape[0]!=self.vectors.shape[1] or not np.isfinite(q).all() or np.linalg.norm(q)==0: raise ValueError('invalid query vector')
        scores=self._vectors@(q/np.linalg.norm(q)); dense=[docs[i]['id'] for i in np.argsort(-scores,kind='stable') if docs[i]['id'] in allowed][:50]
        pool=[d for d in self._lexical_docs if d['id'] in allowed]
        lexical=[x['id'] for x in rank(pool,current,limit=50)]
        fused={i:0.0 for i in set(dense+lexical)}
        for rows in (dense,lexical):
            for n,ident in enumerate(rows): fused[ident]+=1/(60+n+1)
        reserved=lexical[:min(lexical_reserve,limit)]
        ordered=(reserved+[i for i in sorted(fused,key=lambda i:(-fused[i],i)) if i not in reserved])[:limit]
        if lexical_query is not None and len(ordered)>len(reserved):
            original=rank(pool,lexical_query,limit=1)
            if original and original[0]['id'] not in ordered:
                ident=original[0]['id']
                query_terms=terms(lexical_query)
                phrases=set(zip(query_terms,query_terms[1:],query_terms[2:]))
                # A rewrite may drop wording that identifies an original excerpt.
                # Require an ordered phrase in one quote before favoring a disagreement.
                row=self.store.get(ident)
                for evidence in row['evidence']:
                    quote_terms=terms(evidence.get('quote',''))
                    if not phrases.isdisjoint(zip(quote_terms,quote_terms[1:],quote_terms[2:])):
                        ordered[-1]=ident
                        fused[ident]=fused.get(ident,0)+1/61
                        break
                else:
                    if lexical and ident==lexical[0]:
                        ordered[-1]=ident
                    elif row.get('story_scope','atomic')=='atomic' and quote_phrase(
                            lexical_query,[e.get('quote','') for e in row['evidence']],
                            (e.get('quote','') for i in ordered for e in self.store.get(i)['evidence'])):
                        ordered[-1]=ident
                        fused[ident]=fused.get(ident,0)+1/61
        result=[]
        for ident in ordered:
            row=self.store.get(ident); row['heuristic_retrieval_score']=fused[ident]; result.append(row)
        return result
