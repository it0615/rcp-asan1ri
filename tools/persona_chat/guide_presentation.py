"""Fixed, facts-free guide language around an immutable reviewed story body."""
import hashlib

GUIDE_FRAMES={
    'doyun':(
        '기록을 기준으로 차근차근 살펴보겠습니다. ',
        '남아 있는 대목을 정리해 말씀드리겠습니다. ',
        '먼저 자료에 적힌 내용을 짚어보겠습니다. ',
        '확인할 수 있는 기록부터 말씀드리겠습니다. ',
    ),
    'seoyeon':(
        '이 기록을 같이 읽어볼까요? ',
        '궁금하신 대목을 함께 살펴봐요. ',
        '이야기를 한 대목씩 같이 따라가 봐요. ',
        '남아 있는 이야기에 함께 귀 기울여 봐요. ',
        '이 부분은 저와 함께 천천히 읽어봐요. ',
        '어떤 말씀이 남았는지 같이 살펴볼게요. ',
        '이야기의 실마리를 함께 찾아봐요. ',
        '기록에 남은 이야기를 같이 만나봐요. ',
    ),
}


def presented_voice(ident,persona,body):
    if persona not in GUIDE_FRAMES or not isinstance(ident,str) or not ident or not isinstance(body,str) or not body:
        raise ValueError('invalid guide presentation')
    frames=GUIDE_FRAMES[persona]
    index=int.from_bytes(hashlib.sha256((persona+':'+ident).encode()).digest()[:8],'big')%len(frames)
    return frames[index]+body
