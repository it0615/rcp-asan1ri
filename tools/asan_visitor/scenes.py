"""A topical finding aid: titles select archived passages, never substitute for their wording."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    title: str
    passages: tuple
    oral: bool = True
    first_quote_start: str = ''


SCENES = (
    Scene('한 주민이 기억하는 옛 시장 거리와 장터의 이동', ('SRC003-SEG001154', 'SRC003-SEG001155'), first_quote_start='이 길이 시장 기능을 했었고'),
    Scene('약수터에서 줄을 서서 물을 떠 오던 기억 · 인터뷰 질문과 답', ('SRC002-SEG003379', 'SRC002-SEG003380', 'SRC002-SEG003384')),
    Scene('마을 공간 토정관을 준비하고 완공하기까지 · 주민 인터뷰', ('SRC003-SEG000623',)),
    Scene('계곡 양쪽에서 야영하던 젊은 시절 · 주민 인터뷰', ('SRC001-SEG001166', 'SRC001-SEG001167', 'SRC001-SEG001168', 'SRC001-SEG001170')),
    Scene('마을 책 28쪽 · 여민루의 관아 출입문과 어르신들이 어릴 때 하던 놀이', ('T-IMG-7e2c4084d28c88b3',), False),
)


def bind(engine):
    """All answerable oral excerpts in a scene must be reviewed and share one interviewee."""
    output = []
    for scene in SCENES:
        rows = []
        speakers = set()
        for ident in scene.passages:
            stored = engine.index.execute('SELECT text FROM record WHERE id=?', (ident,)).fetchone()
            if stored is None:
                raise ValueError(f'Missing scene passage: {ident}')
            start = stored['text'].index(scene.first_quote_start) if not rows and scene.first_quote_start else 0
            row = engine.resolve(ident, start, min(len(stored['text']), start+280))
            if not scene.oral and row['citation_status'] not in {'source_document', 'unreviewed_ocr'}:
                raise ValueError(f'Cannot quote the selected document revision: {ident}')
            if scene.oral:
                if row['role'] == 'resident' and row['citation_status'] == 'reviewed_resident':
                    speakers.add((row['source_id'], row['speaker_id']))
                elif row['role'] != 'interviewer' or row['citation_status'] != 'context_only':
                    raise ValueError(f'Invalid speaker or review for {ident}')
            rows.append(row)
        if scene.oral and (len(speakers) != 1 or not next(iter(speakers))[1]):
            raise ValueError(f'No single reviewed speaker in {scene.title}')
        output.append(rows)
    return output
