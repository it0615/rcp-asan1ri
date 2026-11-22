"""Allowlisted source publication metadata, kept distinct from event chronology."""

def web_source_metadata(source):
    if source.get('kind')!='web':return {}
    result={}
    if isinstance(source.get('title'),str) and source['title'].strip():result['title']=source['title']
    locator=source.get('locator')
    if isinstance(locator,dict):
        for key in ('published_at','modified_at','publisher','url'):
            if isinstance(locator.get(key),str) and locator[key].strip():result[key]=locator[key]
    return result

PUBLICATION_RULE=(' web_source_metadata는 해당 인용의 웹 출처 메타데이터입니다. published_at은 게시·등록일, modified_at은 수정일이며 행사 개최일·건립일·발언일을 뜻하지 않습니다. 출처의 게시일을 물었을 때는 그 의미를 밝혀 사용할 수 있습니다. 사건 날짜는 원문이 직접 밝힌 범위로만 답하고 게시일로 보충하지 마세요. fetched_at 등 수집 시점은 사건이나 게시 시점의 근거가 아닙니다. ')
