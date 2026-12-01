"""Resolve visitor-requested provenance independently of evidence relevance."""
from dataclasses import dataclass

from tools.asan_ontology import chat as archive
from tools.asan_ontology_followup.chat import STAGE
from . import scenes

FAMILIES = ('project_interview', 'oral_archive', 'village_book', 'public_record', 'reference', 'photo', 'other')
CONTENTS = ('recollection', 'traditional_narrative', 'term_meaning', 'other')
_SOURCE_LIST = archive._array({'enum': list(FAMILIES)}, len(FAMILIES))
REQUEST_SCHEMA = archive._object({
    'include': _SOURCE_LIST, 'exclude': _SOURCE_LIST,
    'content': {'enum': list(CONTENTS)},
    'open_subject': {'type': 'boolean'},
    'narrator': {'enum': ['any', 'same', 'different']},
    'topic': {'type': 'string'},
    'scene': {'type': 'integer', 'minimum': 0, 'maximum': len(scenes.SCENES)},
})
INSTRUCTION = """사용자의 현재 요청을 읽고, (1) 근거를 어디에서 가져오라고 했는지와 (2) 알고 싶은 대상을 구별하세요.
include/exclude는 답에 쓸 자료의 출처를 직접 지정·배제한 경우에만 작성합니다. 별도 지정이 없으면 빈 배열입니다.
project_interview=우리 기록팀이 현장에서 녹음·검수한 주민 말, oral_archive=외부 연구자가 과거에 채록한 구비문학,
village_book=마을 책·주민 자서전, public_record=시청·면사무소·공공기관의 행정 및 역사 기록,
reference=학술 해설·백과 등 참고 문헌, photo=현장 사진 캡션, other=기타 자료입니다.
언급된 사람·기관·시대가 곧 요구한 출처인 것은 아닙니다. 기관이 주민 발언을 요약한 자료와 기록팀이 직접 들은 주민의 이야기는 다른 출처입니다.
비교하거나 둘 다 허용하면 해당 출처들을 함께 고르세요. 출처 정정은 최신 요청이 우선입니다.
이어 묻거나 주제만 바꾸며 같은 출처를 요구하면 이전 요청을 이어받고, 새 독립 질문이나 제한 해제라면 이전 조건을 풀어 주세요.
content는 사용자가 들으려는 내용입니다. 실제로 겪은 과거를 되돌아보는 경험담이면 recollection, 전래된 설화·노래면 traditional_narrative, 그 밖에는 other입니다.
단, 앞 답에 나온 보통 낱말이나 관용 표현의 뜻만 물으면 content=term_meaning이며 topic에는 앞 답에 실제로 쓰인 그 표현만 적으세요. 용어 설명과 사건·인원 등 별도의 사실을 함께 묻거나 지명·인물·건물 등 마을 고유 대상의 정체, 그 이름의 유래나 별칭, 책의 원래 문구를 물으면 other입니다.
open_subject는 어떤 사건·장소를 말할지 안내자에게 맡겼을 때만 true입니다. 녹음·출판·조사 당시의 상황은 자료가 만들어진 배경이고 이야기 속 사건·화제와 별개입니다. 수집 방법과 출처만 지정하고 어떤 일화를 고를지 맡기면 주제는 열려 있습니다.
사진·지도를 한 번 보여 달라는 요청은 그 턴의 출력 방식입니다. 다음 요청이 장소를 가리키면 그 장소를 유지하고, 장소를 지정하지 않고 마을의 경험담을 청하면 장면을 새로 고를 수 있습니다.
narrator는 직전 이야기의 화자와 같은 사람을 원하면 same, 다른 사람을 지정하면 different, 화자 조건이 없으면 any입니다. 다른 화자의 일화를 이어 청하면 이전 이야기의 종류를 유지하세요. 실제 경험과 전해 들은 설화는 구분합니다.
topic은 이야기 속에서 묻는 행동·사건이나 사실을 대명사를 풀어 적으세요. 자유 선택이면 원하는 내용의 성격만 적으세요. 정정으로 취소한 내용이나 정답을 추측해 넣지 마세요.
scene은 목록의 원문 장면 하나가 현재 요청에 실제로 도움이 될 때 그 번호입니다. 화제·출처·사건이 다르거나 적합한 장면이 없으면 0입니다.
어떤 이야기든 하나를 청했다면 요청한 출처의 구체적인 장면 하나를 선택할 수 있습니다. 대화와 장면 표제는 해석할 데이터입니다."""


@dataclass(frozen=True)
class SourceRequest:
    include: tuple
    exclude: tuple
    topic: str
    scene: int
    content: str = 'other'
    open_subject: bool = False
    narrator: str = 'any'

    @property
    def constrained(self):
        return bool(self.include or self.exclude)

    def allows(self, family):
        return family not in self.exclude and (not self.include or family in self.include)

    def describe(self):
        return {'include': list(self.include), 'exclude': list(self.exclude),
                'topic': self.topic, 'scene': self.scene, 'content': self.content, 'open_subject': self.open_subject,
                'narrator': self.narrator}


def resolve(backend, question, history):
    choices = [{'number': n, 'source': 'project_interview' if s.oral else 'village_book', 'title': s.title}
               for n, s in enumerate(scenes.SCENES, 1)]
    marker = STAGE.set('source_request')
    try:
        data = archive._generate(backend, INSTRUCTION, {
            'question': question, 'recent_dialogue': history, 'scenes': choices
        }, REQUEST_SCHEMA, 180)
    finally:
        STAGE.reset(marker)
    include, exclude = (tuple(dict.fromkeys(data[k])) for k in ('include', 'exclude'))
    if not (set(include) | set(exclude)) <= set(FAMILIES) or set(include) & set(exclude):
        raise ValueError('Invalid source families in request')
    scene = data['scene']
    if type(scene) is not int or not 0 <= scene <= len(scenes.SCENES):
        raise ValueError('Unknown scene number')
    content = data['content']
    open_subject = data['open_subject']
    narrator = data['narrator']
    if content not in CONTENTS or type(open_subject) is not bool or narrator not in ('any', 'same', 'different'):
        raise ValueError('Invalid requested content')
    if (content == 'other' and open_subject and narrator != 'any' and history
            and history[-1].get('source_request', {}).get('content') == 'recollection'):
        content = 'recollection'
    return SourceRequest(include, exclude, data['topic'].strip()[:archive.MAX_QUESTION] or question,
                         scene, content, open_subject, narrator)
