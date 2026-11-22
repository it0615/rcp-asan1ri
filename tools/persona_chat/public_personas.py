"""Public names and accepted ways of addressing the two fictional guides."""

# Keep the original internal IDs in dialogue history and signed state tokens.
PERSONA_IDS = {'aru': 'doyun', 'daon': 'seoyeon', 'doyun': 'doyun', 'seoyeon': 'seoyeon'}
PERSONA_NAMES = {'doyun': '아루', 'seoyeon': '다온'}

# The original names still work when visitors address a guide.
PERSONA_NAME = '(?:' + '|'.join((*PERSONA_NAMES.values(), '도윤', '서연')) + ')'
PERSONA_ADDRESS = rf'{PERSONA_NAME}(?:야|아|님|씨)?'

ARCHIVE_COLLECTION_VOICES = {
    'doyun': '아산1리 기록팀은 주민 인터뷰를 녹음하고 글로 옮겨 마을 이야기를 모았어요. '
             '장소와 마을의 변화가 담긴 공개 발췌문에는 원래 녹음의 시각을 함께 남겼어요.',
    'seoyeon': '아산1리에서 지내 온 주민들의 이야기를 기록팀이 인터뷰로 듣고 녹음했어요. '
               '그 일상의 기억을 글로 옮겼고, 공개된 대목마다 원래 녹음의 시각도 남겨 뒀어요.',
}
