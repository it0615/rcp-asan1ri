"""Approved public maps and photos referenced by fixed, same-origin paths."""

import re
from urllib.parse import urlencode

from .public_archive import PROJECT_PHOTO, place_key
from .public_formats import _FORMAT_MARKERS
from .public_ontology import VILLAGE
from .public_personas import PERSONA_ADDRESS
from .search import terms


MAP_ASSET = 'asan1ri.png'
_PREVIOUS_REPLY = (
    r'(?:지금\s*막|방금|직전(?:에|의)?|바로\s*앞(?:에|에서|의)?|앞선|앞의|'
    r'이전(?:에|의)?|위의|위|그|이)(?:의)?\s*'
    r'(?:(?:나온|받은|보여\s*준|들려\s*준|해\s*준|정리해\s*준)\s+)?'
    r'(?:답변|내용|답|설명|안내|이야기|얘기)(?:을|를|도|은|는)?'
)
_FORMATTING_PURPOSE = (
    r'(?:(?:제가|내가|저희가|우리가)\s+)?(?:(?:나중에(?:도)?|다시)\s+)?'
    r'(?:(?:(?:확인|저장|보관|공유)할|읽을|볼|(?:열어|읽어)\s*볼)\s*수\s*있(?:게|도록)|'
    r'(?:(?:확인|저장|보관|공유)하기|읽기|보기)\s*(?:쉽게|좋게|편하게))'
)
_REFORMAT_MARKERS = '|'.join(_FORMAT_MARKERS.values())
_REFORMAT = re.compile(
    rf'(?:{PERSONA_ADDRESS}[!,，\s]+)?{_PREVIOUS_REPLY}\s+'
    rf'(?:(?:다시|그대로|간단히)\s+)?(?:{_FORMATTING_PURPOSE}\s+)?'
    rf'(?:{_REFORMAT_MARKERS})(?:만|도)?'
    r'(?:\s*(?:정리해|요약해|보여|바꿔|변환해|만들어|내보내|저장해|제공해|보내)\s*'
    r'(?:줘(?:요)?|주세요|주실래요|줄래요?)?)?[.!?。！？]?',
    re.I,
)


def citations_for(records, ids):
    return [{key: records[ident][key] for key in ('id', 'title', 'publisher', 'url', 'verified_on')}
            for ident in ids if ident in records]


def referring_to_previous_answer(question):
    return bool(_REFORMAT.fullmatch(question))


def _map_target(place, ontology):
    anchor = 'community-center' if place.id == VILLAGE else place.id
    if point := ontology.map_points.get(anchor):
        lat, lon = point.latitude, point.longitude
        name = '아산1리 경로당 주변' if place.id == VILLAGE else place.name
        url = f'https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=17/{lat}/{lon}'
        return {'label': name, 'map_url': url}, point.evidence_id, ontology.map_preview
    if place.address_source:
        address = ontology.records[place.address_source]['address']
        url = 'https://www.openstreetmap.org/search?' + urlencode({'query': address})
        return {'label': place.name + ' 주소 검색', 'map_url': url}, place.address_source, False
    return None


def _photo(place, photo):
    return {
        'type': 'image', 'title': place.name + ' 사진', 'alt': place.name + ' 건물의 모습',
        'image_url': f'/asan/images/{photo.filename}', 'links': [
            {'label': f'사진: {photo.creator} · Wikimedia Commons', 'url': photo.origin},
            {'label': photo.license, 'url': photo.license_url},
        ],
    }


def _project_photo_card(photo):
    url = '/asan/images/' + photo['filename']
    return {
        'type': 'image', 'title': photo['title'], 'alt': photo['description'], 'caption': photo['description'],
        'image_url': url, 'links': [{'label': '촬영: ' + photo['creator'], 'url': url}],
    }


def project_photo_citation(photo):
    return {'id': photo['id'], 'title': photo['title'], 'publisher': photo['creator'],
            'url': '/asan/images/' + photo['filename'], 'kind': 'photo'}


def _photos_for(place, ontology, archive, question, binding, previous, requested_project):
    place_name = place_key(place.name)
    projects = [row for row in archive.photo_files.values() if place_key(row['place']) == place_name] if archive else []
    project_only = bool(requested_project or
                        (binding.another and any(row['id'] in previous for row in projects)))
    query = set(terms(question)) - set(terms(place.name)) - {'기록팀', '기억이음', '직접', '촬영', '보여', '다른', '장면', '모습'}
    available = [row for row in projects if not binding.another or row['id'] not in previous]

    def relevance(row):
        return 2 * len(query.intersection(terms(row['title']))) + len(query.intersection(terms(row['description'])))

    chosen = sorted(available, key=relevance, reverse=True)
    options = [(_project_photo_card(row), project_photo_citation(row)) for row in chosen]
    if project_only:
        return options
    static = ontology.photos.get(place.id)
    if static and (not binding.another or static.place_evidence_id not in previous):
        options.append((_photo(place, static), static.place_evidence_id))
    return options


def media_cards(bindings, ontology, *, archive=None, question='', previous_photo_ids=()):
    """Return only registered media, its public evidence, and per-place gaps."""
    maps, photos, sources, gaps, photograph_sources = [], {}, {}, [], {}
    previous = set(previous_photo_ids)
    requested_project = bool(PROJECT_PHOTO.search(question))
    preview = False
    for binding in bindings:
        place = ontology.places[binding.place_id]
        if binding.kind == 'map':
            if found := _map_target(place, ontology):
                target, source_id, has_preview = found
                maps.append(target)
                sources[source_id] = None
                preview |= has_preview
            else:
                gaps.append(f'{place.name}의 지도 위치는 확인된 공개 자료에서 찾기 어려워요.')
            continue
        selected = _photos_for(place, ontology, archive, question, binding, previous, requested_project)[:binding.quantity]
        for card, source in selected:
            photos[card['image_url']] = card
            if isinstance(source, str):
                sources[source] = None
            else:
                photograph_sources[source['id']] = source
        if not selected:
            kind = '다른 사진' if binding.another else '사진'
            if requested_project:
                gaps.append(f'{place.name}의 기록팀 {kind}은 공개가 확인된 자료에 없어요.')
            else:
                gaps.append(f'{place.name}의 {kind}은 공개 사용이 확인된 자료에서 찾기 어려워요.')
        elif len(selected) < binding.quantity:
            gaps.append(f'{place.name} 사진 중 공개 사용이 확인된 {len(selected)}장을 골랐어요.')
    cards = []
    if maps:
        card = {'type': 'map', 'title': '장소별 지도', 'targets': maps}
        if preview:
            image_url = f'/asan/maps/{MAP_ASSET}'
            card.update({
                'title': '아산1리 주변 지도', 'image_url': image_url,
                'alt': '영인아산1리경로당과 주변 여민루, 아산향교, 아산리 비석군의 위치',
                'sources': citations_for(ontology.records, (point.evidence_id for point in ontology.map_points.values())),
                'links': [
                    {'label': '지도 이미지 원본', 'url': image_url},
                    {'label': '지도 데이터 © OpenStreetMap contributors', 'url': 'https://www.openstreetmap.org/copyright'},
                ],
            })
        cards.append(card)
    return cards + list(photos.values()), citations_for(ontology.records, sources) + list(photograph_sources.values()), gaps
