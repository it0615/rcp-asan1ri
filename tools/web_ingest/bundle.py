"""Validate captured bytes; never fetch URLs or execute captured documents."""
import datetime as dt
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

VERSION = 'rcp-web-staging/1.0-draft'
FLAGS = dict.fromkeys(('human_validated','resident_confirmed','public_allowed','chatbot_eligible'), False)
HEX = re.compile(r'[0-9a-f]{64}')
RECORDS = {'sources.jsonl':'web_source', 'evidence.jsonl':'web_evidence',
           'claims.jsonl':'web_claim_candidate', 'assets.jsonl':'web_asset',
           'unresolved.jsonl':'web_unresolved', 'crawl-events.jsonl':'web_crawl_event'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def H(raw):
    return hashlib.sha256(raw).hexdigest()


def J(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def decode_json(raw):
    def pairs(items):
        obj={}
        for k,v in items:
            require(k not in obj, 'duplicate JSON key: '+k)
            obj[k]=v
        return obj
    def bad_number(value):
        raise ValueError('non-finite JSON number: '+value)
    require(not raw.startswith(b'\xef\xbb\xbf'), 'UTF-8 BOM is not allowed')
    return json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=bad_number)


def relative(name):
    require(isinstance(name,str) and bool(name) and '\\' not in name, 'invalid relative path')
    p=PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and p.as_posix()==name and name!='.', 'unsafe path: '+name)
    return p


def read_regular(root, name):
    rel=relative(name);path=Path(root)/rel
    require(not any((Path(root)/Path(*rel.parts[:i])).is_symlink() for i in range(1,len(rel.parts)+1)), 'symlink in bundle')
    require(path.resolve().is_relative_to(Path(root).resolve()), 'path escapes bundle')
    fd=os.open(path,os.O_RDONLY | getattr(os,'O_NOFOLLOW',0) | os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno())
        require(stat.S_ISREG(before.st_mode), 'not a regular file: '+name)
        require(before.st_size<=256*1024*1024, 'file exceeds 256 MiB: '+name)
        raw=f.read(256*1024*1024+1);after=os.fstat(f.fileno())
        identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        require(len(raw)<=256*1024*1024 and identity(before)==identity(after), 'file changed while reading')
        return raw


def http_url(value):
    if not isinstance(value,str) or not value or any(ord(c)<33 for c in value):return False
    try:
        u=urlsplit(value)
        return u.scheme in ('https','http') and bool(u.hostname) and u.username is None and u.password is None and (u.port is None or 0<u.port<65536)
    except ValueError:return False


def timestamp(value):
    try:
        return isinstance(value,str) and 'T' in value and dt.datetime.fromisoformat(value.replace('Z','+00:00')).utcoffset() is not None
    except ValueError:return False


def date_value(value):
    if value is None:return True
    if timestamp(value):return True
    try:
        dt.date.fromisoformat(value)
        return isinstance(value,str)
    except (TypeError,ValueError):return False


def geography(g):
    require(isinstance(g,dict), 'missing geography')
    require(all(isinstance(g.get(k),str) and g[k].strip() for k in ('target_label','subject_region_label')), 'invalid geographic labels')
    require(g.get('administrative_level') in {'administrative_ri','legal_ri','myeon','si','historic_district','unknown'}, 'invalid geographic level')
    require(g.get('target_match') in {'exact','related','out_of_scope','unresolved'}, 'invalid target match')
    require('reference_date' in g and date_value(g['reference_date']) and isinstance(g.get('external_identifiers'),list), 'invalid geography metadata')


def jsonl(raw):
    require(not raw or raw.endswith(b'\n'), 'JSONL must end in LF')
    require(not raw.startswith(b'\xef\xbb\xbf'), 'JSONL has BOM')
    return [decode_json(line) for line in raw.splitlines()]


def evidence_id(e):
    pos=e['locator']['text_position']
    return 'WEV-'+H(J({'source_revision_id':e['source_revision_id'],'text_sha256':e['text_sha256'],
                       'start':pos['start'],'end':pos['end'],'quote_sha256':e['quote_sha256']}))[:24]


def claim_id(c):
    return 'WCL-'+H(J({'source_revision_id':c['source_revision_id'],
                       'evidence_ids':sorted(c['evidence_ids']),'assertion':c['assertion']}))[:24]


@dataclass
class Bundle:
    root: Path
    manifest: dict
    manifest_sha256: str
    files: dict
    records: dict

    @property
    def sources(self):return self.records['sources.jsonl']
    @property
    def evidence(self):return self.records['evidence.jsonl']
    @property
    def claims(self):return self.records.get('claims.jsonl',[])
    @cached_property
    def source_by_revision(self):return {s['source_revision_id']:s for s in self.sources}
    @cached_property
    def evidence_by_id(self):return {e['evidence_id']:e for e in self.evidence}


def _validate(root):
    require(not root.is_symlink(), 'bundle root is symlink')
    root=root.resolve(strict=True)
    raw=read_regular(root,'manifest.json');m=decode_json(raw)
    require(m['schema_version']==VERSION and m['synthetic'] is False, 'unsupported schema or synthetic batch')
    sidecar=read_regular(root,'manifest.sha256').decode('ascii').split()
    require(sidecar in ([H(raw)],[H(raw),'manifest.json']), 'manifest sidecar mismatch')
    require(isinstance(m['files'],dict) and bool(m['files']), 'missing manifest files')
    files={'manifest.json':raw,'manifest.sha256':read_regular(root,'manifest.sha256')}
    inventory=set()
    for p in root.rglob('*'):
        require(not p.is_symlink(), 'symlink in inventory')
        if not p.is_dir():inventory.add(p.relative_to(root).as_posix())
    require(inventory==set(m['files'])|set(files), 'unlisted or missing files')
    total=0
    for name,pin in m['files'].items():
        require(name not in files and isinstance(pin,str) and HEX.fullmatch(pin), 'invalid payload pin')
        files[name]=read_regular(root,name);total+=len(files[name])
        require(total<=2*1024**3, 'batch exceeds 2 GiB')
        require(H(files[name])==pin, 'payload hash mismatch: '+name)
    require({'sources.jsonl','evidence.jsonl','crawl-events.jsonl'}<=set(files), 'missing required JSONL')
    records={}
    for name,kind in RECORDS.items():
        if name not in files:continue
        rows=jsonl(files[name])
        for r in rows:
            require(isinstance(r,dict) and r.get('schema_version')==VERSION and r.get('record_type')==kind, 'invalid record type: '+name)
            require(r.get('synthetic') is False and all(r.get(k) is False for k in FLAGS), 'synthetic or approval flag in '+name)
        records[name]=rows
    sources=records['sources.jsonl'];evs=records['evidence.jsonl'];claims=records.get('claims.jsonl',[])
    by_source={s['source_revision_id']:s for s in sources};by_evidence={e['evidence_id']:e for e in evs}
    require(len(by_source)==len(sources) and len(by_evidence)==len(evs), 'duplicate source/evidence ID')
    require(len({c['claim_id'] for c in claims})==len(claims), 'duplicate claim ID')
    for s in sources:
        require(s['source_kind']=='web', 'web source kind required')
        for key in ('requested_url','final_url','canonical_url'):
            require(http_url(s[key]), 'invalid URL: '+key)
        require(not urlsplit(s['canonical_url']).fragment, 'canonical URL must exclude fragment')
        require(s.get('declared_canonical_url') is None or http_url(s['declared_canonical_url']), 'invalid declared canonical URL')
        require(s['source_id']=='WEB-'+H(s['canonical_url'].encode())[:24], 'source ID mismatch')
        require(timestamp(s['fetched_at']) and date_value(s['published_at']) and date_value(s['modified_at']), 'invalid source date')
        require(type(s['http_status']) is int and 200<=s['http_status']<300, 'error pages are not sources')
        require(isinstance(s['media_type'],str) and '/' in s['media_type'], 'invalid MIME type')
        for key in ('title','publisher','author','charset'):
            require(s.get(key) is None or isinstance(s[key],str), 'invalid source metadata')
        require(isinstance(s['rights'],dict) and isinstance(s['quality_flags'],list), 'invalid source quality metadata')
        if 'topics' in s:
            require(isinstance(s['topics'],list) and all(isinstance(t,str) and t.strip() for t in s['topics']), 'invalid source topics')
        require(isinstance(s['extraction'],dict) and s['extraction'].get('tool') and s['extraction'].get('version'), 'missing extractor lineage')
        require(all(s[k] in ('complete','partial','failed') for k in ('capture_status','parse_status')), 'invalid capture status')
        for key in ('raw_snapshot','text_snapshot'):
            snap=s[key]
            if key=='text_snapshot' and snap is None:continue
            require(isinstance(snap,dict) and set(snap)=={'path','sha256'}, 'invalid snapshot')
            relative(snap['path'])
            require(snap['path'] in m['files'] and snap['sha256']==H(files[snap['path']]), 'snapshot hash mismatch')
        require(s['source_revision_id']==s['source_id']+'@'+s['raw_snapshot']['sha256'], 'source revision mismatch')
        geography(s['geography'])
    for e in evs:
        s=by_source[e['source_revision_id']]
        require(s['capture_status']=='complete' and s['parse_status']=='complete' and s['text_snapshot'] is not None, 'evidence from incomplete source')
        require(e['text_sha256']==s['text_snapshot']['sha256'], 'text hash mismatch')
        require(s['extraction'].get('offset_unit')=='unicode_codepoint', 'offset unit must be unicode_codepoint')
        text=files[s['text_snapshot']['path']].decode('utf-8');q=e['quote'];pos=e['locator']['text_position'];sel=e['locator']['text_quote']
        require(isinstance(q,str) and q.strip() and H(q.encode())==e['quote_sha256'], 'quote hash mismatch')
        start,end=pos['start'],pos['end']
        require(pos['type']=='TextPositionSelector' and type(start) is int and type(end) is int and 0<=start<end<=len(text), 'invalid quote offsets')
        require(text[start:end]==q, 'quote differs from stored text')
        require(sel['type']=='TextQuoteSelector' and sel['exact']==q and isinstance(sel['prefix'],str) and isinstance(sel['suffix'],str) and text[:start].endswith(sel['prefix']) and text[end:].startswith(sel['suffix']), 'quote selector mismatch')
        require(e['evidence_id']==evidence_id(e), 'evidence ID mismatch')
        require(e['validation']=={'status':'unreviewed','quote_eligible':False} and isinstance(e['context'],dict), 'unexpected staging eligibility')
        if 'uncertainty' in e:
            require(isinstance(e['uncertainty'],list) and all(isinstance(u,str) and u.strip() for u in e['uncertainty']), 'invalid evidence uncertainty')
    from tools.knowledge_graph.schema import KINDS,PREDICATES,TIMES,VALUES,SCOPES
    keys={'text','subject','predicate','object','places','times','values','polarity','experience_type','evidence_ids','uncertainty'}
    for c in claims:
        require(c['source_revision_id'] in by_source and c['review_status']=='unreviewed', 'invalid claim scope/status')
        ids=c['evidence_ids'];a=c['assertion']
        require(isinstance(ids,list) and ids and all(isinstance(i,str) for i in ids) and len(ids)==len(set(ids)), 'invalid claim evidence')
        require(all(by_evidence[i]['source_revision_id']==c['source_revision_id'] for i in ids), 'cross-source claim')
        require(isinstance(a,dict) and set(a)==keys and a['evidence_ids']==ids, 'assertion keys/references mismatch')
        require(isinstance(a['text'],str) and a['text'].strip() and a['predicate'] in PREDICATES, 'invalid assertion text/predicate')
        require(a['polarity'] in {'positive','negative','uncertain'} and a['experience_type'] in {'firsthand_report','hearsay_report','author_report','belief','unknown'}, 'invalid assertion mode')
        for field in ('subject','object'):
            o=a[field];require(isinstance(o,dict) and set(o)=={'kind','label'} and o['kind'] in KINDS and isinstance(o['label'],str) and o['label'].strip() and o['label']!='@narrator', 'invalid web entity')
        for field in ('places','uncertainty'):
            require(isinstance(a[field],list) and all(isinstance(x,str) for x in a[field]), 'invalid assertion '+field)
        for field,allowed in (('times',TIMES),('values',VALUES)):
            require(isinstance(a[field],list), 'invalid qualifiers')
            for q in a[field]:require(isinstance(q,dict) and set(q)=={'raw','kind','applies_to'} and isinstance(q['raw'],str) and q['kind'] in allowed and q['applies_to'] in SCOPES, 'invalid qualifier')
        require(c['claim_id']==claim_id(c) and isinstance(c['lineage'],dict), 'claim ID/lineage mismatch')
        geography(c['geography'])
    asset_ids=set()
    for a in records.get('assets.jsonl',[]):
        require(isinstance(a['asset_id'],str) and a['asset_id'].strip() and a['asset_id'] not in asset_ids, 'invalid/duplicate asset ID');asset_ids.add(a['asset_id'])
        require(a['source_revision_id'] in by_source and http_url(a['url']), 'asset source/URL missing')
        snap=a['snapshot'];require(isinstance(snap,dict) and set(snap)=={'path','sha256'}, 'invalid asset snapshot')
        relative(snap['path']);require(snap['path'] in m['files'] and snap['sha256']==H(files[snap['path']]), 'asset snapshot hash mismatch')
        mime=a['media_type'];require(isinstance(mime,str) and '/' in mime and isinstance(a['locator'],dict), 'invalid asset MIME/locator')
        raw_asset=files[snap['path']]
        signatures={'application/pdf':(b'%PDF-',),'image/png':(b'\x89PNG\r\n\x1a\n',),'image/jpeg':(b'\xff\xd8\xff',),'image/gif':(b'GIF87a',b'GIF89a')}
        if mime in signatures:require(raw_asset.startswith(signatures[mime]), 'asset MIME signature mismatch')
        if mime=='image/webp':require(raw_asset.startswith(b'RIFF') and raw_asset[8:12]==b'WEBP', 'asset MIME signature mismatch')
        caption=a['caption_text'];origin=a['caption_origin']
        require(caption is None or isinstance(caption,str), 'invalid asset caption')
        require(origin in (None,'figcaption','alt','nearby_text','OCR','model_generated') and (not caption or origin is not None), 'caption origin missing/invalid')
        if origin=='model_generated':require(isinstance(a.get('lineage'),dict) and isinstance(a['lineage'].get('model'),str) and a['lineage']['model'].strip(), 'model caption lineage missing')
        if origin=='OCR':require(isinstance(a.get('lineage'),dict) and a['lineage'].get('tool') and a['lineage'].get('version'), 'OCR caption lineage missing')
    unresolved_ids=set()
    for u in records.get('unresolved.jsonl',[]):
        require(isinstance(u['unresolved_id'],str) and u['unresolved_id'].strip() and u['unresolved_id'] not in unresolved_ids, 'invalid/duplicate unresolved ID');unresolved_ids.add(u['unresolved_id'])
        require(isinstance(u['reason'],str) and u['reason'].strip(), 'unresolved reason missing')
        revision=u['source_revision_id']
        require(revision in by_source if revision is not None else http_url(u.get('requested_url')), 'unresolved source/URL missing')
        ids=u.get('evidence_ids',[])
        require(isinstance(ids,list) and all(isinstance(i,str) and i in by_evidence and by_evidence[i]['source_revision_id']==revision for i in ids), 'invalid unresolved evidence reference')
    events=records['crawl-events.jsonl'];event_ids=set();outcomes={}
    for event in events:
        require(isinstance(event['event_id'],str) and event['event_id'] not in event_ids, 'duplicate event ID');event_ids.add(event['event_id'])
        require(http_url(event['requested_url']) and timestamp(event['attempted_at']), 'invalid crawl event')
        result=event['result'];require(result in {'success','not_modified','partial','blocked','error','duplicate','skipped'}, 'invalid crawl result')
        require(event.get('source_revision_id') is None or event['source_revision_id'] in by_source, 'event source missing')
        require(event.get('http_status') is None or type(event['http_status']) is int, 'invalid event HTTP status')
        require(isinstance(event['reason'],str), 'missing event reason');outcomes[result]=outcomes.get(result,0)+1
    for k,v in m['counts'].items():require(type(v) is int and v>=0, 'invalid count: '+k)
    expected={'sources':len(sources),'evidence':len(evs),'claim_candidates':len(claims),'attempts':len(events),'requested_urls':len({e['requested_url'] for e in events})}
    for k,v in expected.items():require(m['counts'].get(k)==v, 'count mismatch: '+k)
    for k in ('success','not_modified','partial','blocked','error','duplicate','skipped'):require(m['counts'].get(k,0)==outcomes.get(k,0), 'outcome count mismatch: '+k)
    for name,count in (('assets',len(asset_ids)),('unresolved',len(unresolved_ids))):
        if name in m['counts']:require(m['counts'][name]==count, 'optional count mismatch: '+name)
    return Bundle(root,m,H(raw),files,records)


def validate_bundle(folder):
    try:return _validate(Path(folder))
    except (OSError,KeyError,TypeError,UnicodeError,OverflowError,AttributeError) as exc:
        raise ValueError('invalid web bundle: '+str(exc)) from None
