"""Provenance-preserving extraction of a local, publicly listed facility address."""
from hashlib import sha256
import json
from pathlib import Path

SOURCES=Path(__file__).with_name('sources')


def facilities():
    records={}
    for path in sorted(SOURCES.glob('postal-*.json')):
        raw=path.read_bytes()
        receipt=json.loads(raw)
        fields=dict(zip(receipt['header'],receipt['row'],strict=True))
        name=fields['시군구용건물명']
        house=fields['건물번호본번']
        if fields['건물번호부번'] not in ('','0'):
            house+='-'+fields['건물번호부번']
        address=' '.join(fields[k] for k in ['시도','시군구','읍면','도로명'])+' '+house
        eid='postal:'+fields['건물관리번호']
        text=f"우정사업본부 {receipt['release']} 우편번호 자료에 등록된 건물명은 {name}입니다. {name}의 도로명주소는 {address}입니다."
        records[eid]={'id':eid,'kind':'public_catalog','title':name+' 도로명주소','text':text,
                      'revision':eid+'@'+sha256(raw).hexdigest(),'receipt':receipt}
    return records


NAME_FIELDS=('시군구용건물명','다량배달처명')


def names(record):
    """Every name the facility record carries (not its address text)."""
    receipt=record['receipt']
    fields=dict(zip(receipt['header'],receipt['row'],strict=True))
    return [fields[k] for k in NAME_FIELDS if fields.get(k)]


def resolve(record,start,end):
    text=record['text']
    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(text):
        raise ValueError('Invalid postal source interval')
    eid=record['id']
    receipt=record['receipt']
    return {'id':eid,'evidence_id':eid,'source_id':eid,'revision_id':record['revision'],'source_revision':record['revision'],
            'kind':record['kind'],'source_kind':record['kind'],'role':'document','status':'published','speaker':None,
            'citation_status':'dated_catalog','title':record['title'],'text':text[start:end],'start':start,'end':end,
            'locator':{'release':receipt['release'],'member':receipt['member'],'member_sha256':receipt['member_sha256']},
            'uri':receipt['listing'],'channels':['visitor_reference']}
