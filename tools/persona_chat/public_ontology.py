"""A typed projection of admitted public evidence, independent of the research archive."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256


VILLAGE = 'asan1ri'

_COURTYARD_LOCATORS = ('경내', '안', '안쪽', '마당', '안마당', '절 안', '절 마당', '절 안마당', '대웅전 앞')

# Scope is a record-search dimension. Only reviewed records support spatial statements.
_PLACES = {
    VILLAGE: ('아산1리', '행정리', ('영인면 아산1리', '아산시 영인면 아산1리', '우리 마을',
                                   '이 마을', '우리 동네', '이 동네')),
    'asanri': ('아산리', '법정리', ('영인면 아산리', '법정리 아산리')),
    'youngin': ('영인면', '면', ()),
    'community-center': ('영인아산1리경로당', '공공시설', ('아산1리 마을회관', '영인아산1리 마을회관')),
    'yeominru': ('여민루', '문화유산', ('옛 관아 문루', '옛 관아의 문루')),
    'hyanggyo': ('아산향교', '문화유산', ('영인 향교', '영인면 아산향교')),
    'steles': ('아산리 비석군', '문화유산', (
        '아산리 비석들', '아산리 비석', '영인면에 있는 그 비석들', '영인면에 있는 비석들',
        '영인면 비석군', '영인면 비석들', '면사무소 비석', '면사무소 비석들',
        '면사무소에 있는 비석들',
    )),
    'tojeong-hall': ('토정관', '공공시설', ()),
    'tojeong-library': ('토정도서관', '도서관', ()),
    'youngin-elementary': ('영인초등학교', '학교', ('영인초',)),
    'forest': ('영인산자연휴양림', '휴양림', ('영인산 휴양림',)),
    'gwang-eumsa': ('관음사', '사찰', ()),
    'stone-pagoda': ('영인오층석탑', '문화유산', (
        '영인 오층석탑', '관음사 근처 야산의 석탑', '관음사 근처 야산 석탑', '관음사 근처 야산 오층석탑',
        '관음사 근처 야산의 영인오층석탑', '관음사 인근 야산의 영인오층석탑',
    )),
    'stone-buddha': ('영인석불', '문화유산', ()),
    'temple-buddha': ('관음사석조여래불상', '문화유산', ('관음사 석불',)),
    'temple-pagoda': ('관음사석탑', '문화유산', (
        *(f'관음사 {location}{case} {object_name}'
          for location in _COURTYARD_LOCATORS
          for case in ('', '의', '에 있는')
          for object_name in ('석탑', '돌탑', '탑', '탑신')),
    )),
    'kim-okgyun-site': ('김옥균 선생 유허', '문화유산', ('김옥균 선생 묘', '김옥균 묘')),
    'historical-senior-center': ('아산리 경로당', '채록 장소', ('옛 아산리 경로당',)),
}

_SUBJECTS = {
    'ASAN1RI-ADMIN': (VILLAGE,),
    'ASAN1RI-BOUNDARY': (VILLAGE, 'asanri'),
    'ASANRI-TOJEONGGWAN': ('tojeong-hall',),
    'ASANRI-TOJEONG-LIBRARY-2019': ('tojeong-library',),
    'ASANRI-GWANEUMSA-BUDDHA': ('gwang-eumsa',),
    'ASANRI-GWANEUMSA-PAGODA': ('gwang-eumsa',),
    'YOUNGIN-FOREST': ('forest',),
    'YOUNGIN-HISTORY': ('youngin',),
    'YOUNGIN-TOWNSHIP-OFFICE-HISTORY': ('youngin', 'youngin-elementary'),
}

_RELATIONS = (
    (VILLAGE, '일부를 관할', 'asanri', 'ASAN1RI-BOUNDARY'),
    (VILLAGE, '소속', 'youngin', 'ASAN1RI-ADMIN'),
    ('community-center', '공개 시설', VILLAGE, 'ASAN1RI-CENTER'),
    ('temple-buddha', '소재', 'gwang-eumsa', 'ASANRI-GWANEUMSA-BUDDHA'),
    ('temple-pagoda', '경내 소재', 'gwang-eumsa', 'ASANRI-GWANEUMSA-PAGODA'),
)

_ARCHIVE_RECORDS = {
    'ASANRI-ORAL-STORY-1981': '구술 채록 현장 기록',
    'ASANRI-FUNERAL-SONG-1981': '구술 채록 민요',
    'ASANRI-TOJEONG-FOLKTALE-1981': '구술 채록 설화',
    'YOUNGIN-CENTER-DEVELOPMENT-2015': '사업 보고서',
    'ASAN1RI-BOUNDARY': '자치법규',
}

# Coordinates come from the reviewed vicinity map, with separate official address evidence.
_MAP_POINTS = {
    'community-center': ('36.8521388', '126.9522175', 'ASAN1RI-CENTER', '여민루길 43-4'),
    'yeominru': ('36.8542721', '126.9538831', 'ASANRI-YEOMINRU-LOCATION', '여민루길 20'),
    'hyanggyo': ('36.8496330', '126.9522800', 'ASANRI-HYANGGYO-LOCATION', '여민루길 82'),
    'steles': ('36.85622026', '126.9547124', 'ASANRI-STELE-GROUP', '영인로 78'),
}

_PHOTOS = {
    'yeominru': ('yeominru.jpg', 'ASANRI-YEOMINRU-LOCATION',
                 'https://commons.wikimedia.org/wiki/File:%EC%97%AC%EB%AF%BC%EB%A3%A8.jpg'),
    'hyanggyo': ('asan-hyanggyo.jpg', 'ASANRI-HYANGGYO-LOCATION',
                 'https://commons.wikimedia.org/wiki/File:%EC%95%84%EC%82%B0%ED%96%A5%EA%B5%90.jpg'),
}
PHOTO_FILES = tuple(sorted(asset for asset, _, _ in _PHOTOS.values()))


@dataclass(frozen=True)
class Place:
    id: str
    name: str
    kind: str
    source_ids: tuple[str, ...]
    address_source: str | None


@dataclass(frozen=True)
class MapPoint:
    latitude: str
    longitude: str
    evidence_id: str


@dataclass(frozen=True)
class Photo:
    filename: str
    place_evidence_id: str
    origin: str
    creator: str = '뭘로할까'
    license: str = 'CC BY-SA 4.0'
    license_url: str = 'https://creativecommons.org/licenses/by-sa/4.0/'


class PublicOntology:
    semantics = 'public_place_evidence_v1'

    def __init__(self, records, *, archive_places=(), graph_places=(), graph_place_names=()):
        self.records = records
        definitions = dict(_PLACES)
        subjects, names = defaultdict(dict), defaultdict(set)
        named = {name: ident for ident, (name, _, _) in definitions.items()}
        for row in records.values():
            source_id = row['id']
            for ident in _SUBJECTS.get(source_id, ()):
                if definitions[ident][0] in row['text']:
                    subjects[ident][source_id] = None
            if name := row.get('place'):
                ident = named.setdefault(name, 'record:' + source_id)
                definitions.setdefault(ident, (name, '장소', ()))
                subjects[ident][source_id] = None
                for alias in row.get('place_aliases', ()):
                    names[alias].add(ident)
            if row['scope'] in (VILLAGE, 'asanri', 'youngin'):
                subjects[row['scope']][source_id] = None

        self.places = {}
        for ident, source_ids in subjects.items():
            name, kind, aliases = definitions[ident]
            address = next((source_id for source_id in source_ids
                            if records[source_id].get('address') and records[source_id].get('place') == name), None)
            self.places[ident] = Place(ident, name, kind, tuple(source_ids), address)
            for alias in (name, *aliases):
                names[alias].add(ident)
        for name in dict.fromkeys(archive_places):
            if name not in names:
                ident = 'archive-place:' + sha256(name.encode()).hexdigest()[:16]
                self.places[ident] = Place(ident, name, '마을 아카이브 장소', (), None)
                names[name].add(ident)
        graph_ids = defaultdict(list)
        graph_only = set()
        by_spelling = defaultdict(set)
        for alias, ids in names.items():
            by_spelling[''.join(alias.split())].update(ids)
        for observed in graph_places:
            spelling = ''.join(observed.name.split())
            anchors = by_spelling[spelling]
            if len(anchors) > 1 or len(spelling) < 3:
                continue
            if not anchors:
                if observed.name not in graph_place_names:
                    continue
                ident = 'graph-place:' + sha256(spelling.encode()).hexdigest()[:16]
                anchors.add(ident)
                self.places[ident] = Place(ident, observed.name, '마을 아카이브 장소', (), None)
                names[observed.name].add(ident)
                graph_only.add(ident)
            ident, = anchors
            if ident.startswith(('archive-place:', 'record:')) and observed.name in graph_place_names:
                graph_only.add(ident)
            graph_ids[ident].append(observed.id)
            for alias in observed.aliases:
                key = ''.join(alias.split())
                if len(key) >= 3 and by_spelling[key] <= {ident} and (by_spelling[key] or alias in graph_place_names):
                    names[alias].add(ident)
                    by_spelling[key].add(ident)
        self.graph_place_ids = {place: tuple(ids) for place, ids in graph_ids.items()}
        self.graph_only_places = frozenset(graph_only)
        self.aliases = {alias: tuple(sorted(ids)) for alias, ids in names.items()}
        self.relations = tuple(relation for relation in _RELATIONS
                               if relation[0] in self.places and relation[2] in self.places
                               and relation[3] in self.places[relation[0]].source_ids
                               and self.places[relation[2]].name in records[relation[3]]['text'])
        self.map_points = {ident: MapPoint(lat, lon, ref)
                           for ident, (lat, lon, ref, locator) in _MAP_POINTS.items()
                           if ident in self.places and ref == self.places[ident].address_source
                           and records[ref]['address'].endswith(locator)}
        self.map_preview = len(self.map_points) == len(_MAP_POINTS)
        self.photos = {ident: Photo(asset, ref, url) for ident, (asset, ref, url) in _PHOTOS.items()
                       if ident in self.places and ref == self.places[ident].address_source}

    def packet(self, places, source_ids):
        """Expose only relationships backed by the evidence selected for this answer."""
        evidence = set(source_ids)
        result = []
        for ident in places:
            place = self.places[ident]
            sources = [ref for ref in place.source_ids if ref in evidence]
            if sources:
                result.append({
                    'place': place.name, 'type': place.kind, 'evidence_ids': sources,
                    'archive_records': [{'evidence_id': ref, 'record_type': _ARCHIVE_RECORDS[ref]}
                                        for ref in sources if ref in _ARCHIVE_RECORDS],
                    'relations': [{'predicate': predicate, 'object': self.places[target].name, 'evidence_id': ref}
                                  for subject, predicate, target, ref in self.relations
                                  if subject == ident and ref in evidence],
                })
        return result

    def cited_places(self, source_ids):
        """Recover exact place subjects for dialogue without treating scope as identity."""
        labels = {self.records[ident].get('place') for ident in source_ids if ident in self.records}
        return tuple(ident for ident, place in self.places.items() if place.name in labels)
