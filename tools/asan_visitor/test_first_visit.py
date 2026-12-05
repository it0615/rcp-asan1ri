import pytest

from tools.asan_visitor import first_visit as fv


@pytest.mark.parametrize('text', ['안녕', '안녕!', '안녕하세요', '안녕하세요~~', 'ㅎㅇ', 'ㅎㅇㅋㅋ', '하이', '헬로', 'hi', 'Hello!', '반가워',
                                  '반가워요', ' 안녕  ', '안녕 😊', '아루야 안녕', '안녕하세요 다온아', '안녕…'])
def test_greeting(text):
    assert fv.quick_kind(text) == 'greeting'


@pytest.mark.parametrize('text', ['너는 누구야?', '너 누구야', '넌 뭐야', '누구세요?', '너 AI야?', '너 사람이야?', '로봇이야?', '챗봇이야?',
                                  '너는 누구니', '자기소개 해줘', 'AI야', '너 ai야ㅋㅋ'])
def test_identity(text):
    assert fv.quick_kind(text) == 'identity'


@pytest.mark.parametrize('text', ['뭐 물어보면 돼?', '뭘 물어볼 수 있어?', '뭐 할 수 있어?', '뭘 알려줄 수 있어?', '어떻게 쓰는 거야?',
                                  '도와줘', '도와주세요', '뭐 물어봐도 돼', '뭐 하면 돼?', '사용법 알려줘'])
def test_help(text):
    assert fv.quick_kind(text) == 'help'


@pytest.mark.parametrize('text', ['오늘 날씨 어때?', '날씨', '지금 비 와?', '미세먼지 어때', '지금 몇 시야?', '오늘 며칠이야?',
                                  '오늘 무슨 요일이야', '내일 날씨 알려줘', '기온 몇 도야'])
def test_realtime(text):
    assert fv.quick_kind(text) == 'realtime'


@pytest.mark.parametrize('text', ['안녕, 여민루가 뭐야?', '안녕 여민루 어디 있어', '누구야 그 말 한 사람이?', '날씨가 좋으면 어디 가면 좋아?',
                                  '너는 누구야 그리고 여민루는 뭐야', '여민루가 뭐야?', '', '   ', '!!!', '안녕히 가세요',
                                  '오늘 날씨 좋으면 어디 가볼까', '비 오는 날 가볼 만한 곳', '그 사람 AI야?', '뭐 물어보면 돼? 여민루 말고',
                                  '사람', '도와줘서 고마워', '몇 시에 열어?', '날씨 때문에 무슨 일이 있었어?',
                                  '안녕' * 100, '😀', None, 7])
def test_not_quick(text):
    assert fv.quick_kind(text) is None


@pytest.mark.parametrize('persona', ['아루', '다온', None, '다른'])
@pytest.mark.parametrize('kind', ['greeting', 'identity', 'help', 'realtime'])
def test_replies_exist_and_are_plain(persona, kind):
    text = fv.quick_reply(kind, persona)
    assert text and '발췌' not in text and '이 자료' not in text


def test_greeting_reply_uses_existing_intro():
    from tools.asan_ontology import chat as archive
    for name in ('아루', '다온'):
        assert fv.quick_reply('greeting', name).startswith(archive._INTRO[name])


def test_reply_texts_differ_by_persona_and_follow_brief():
    assert fv.quick_reply('help', '아루') != fv.quick_reply('help', '다온')
    help_text = fv.quick_reply('help', '다온')
    assert help_text.count('‘') >= 3 and '지도' in help_text and '사진' in help_text
    assert '재밌는 옛이야기' in help_text
    assert '가볼 만한 곳' in fv.quick_reply('help', '아루')
    ident = fv.quick_reply('identity', '아루')
    assert 'AI' in ident and '가상 안내자' in ident and '기록' in ident
    assert '실시간' in fv.quick_reply('realtime', '아루') or '지금 바뀌는' in fv.quick_reply('realtime', '아루')


@pytest.mark.parametrize('text', ['다른 얘기도 해줘', '다른 이야기', '하나 더', '또 들려줘', '다른 옛날얘기 해줘',
                                  '다른 얘기 없어?', '하나 더 해줘', '다른 이야기도 들려줘', '또 다른 얘기 해줘', '딴 얘기 해줘',
                                  '한 번 더 해줘', '다른 이야기 해주세요', '또 해줘', '다른 얘기도 해줘요', '음 다른 얘기도 해줘 ㅋㅋ',
                                  '그럼 하나 더', '또 얘기해줘', '다른 스토리 있어?'])
def test_story_request(text):
    assert fv.is_story_request(text)


@pytest.mark.parametrize('text', ['다른 얘기 말고 아까 그 길 얘기 계속해줘', '다른 곳 추천해줘', '이 얘기 누가 했어?', '다른 얘기도 해줘 향교 말고 약수터', '하나 더 물어볼게 향교는?', '다른 거 말고 향교',
                                  '더 자세히 알려줘', '', None, '얘기해줘', '다른 사람 얘기는 어때?'])
def test_not_story_request(text):
    assert not fv.is_story_request(text)


@pytest.mark.parametrize('text', ['더 자세히 알려줘', '더 자세히 말해줘', '자세히', '좀 더 알려줘', '더 얘기해줘', '그래서?', '그 다음은?',
                                  '계속', '더 자세히', '자세히 알려줘', '그다음은요', '계속해줘', '더 말해줘'])
def test_elaboration(text):
    assert fv.is_elaboration(text)


@pytest.mark.parametrize('text', ['더 자세히 알려줘 향교에 대해', '다른 얘기 말고 아까 그 길 얘기 계속해줘', '향교 자세히', '그래서 어디야',
                                  '더 알려줘 여민루', '', None, '안녕'])
def test_not_elaboration(text):
    assert not fv.is_elaboration(text)


def test_elaboration_target_uses_previous_turn_and_skips_elaboration_questions():
    previous = [{'question': '옛날엔 어땠어?', 'answer': 'a', 'citations': [{'id': 'X'}]}]
    assert fv.elaboration_target('더 자세히 알려줘', previous) == {'turn': 1, 'query': '옛날엔 어땠어?'}
    previous.append({'question': '더 자세히', 'answer': 'b', 'citations': [{'id': 'Y'}]})
    assert fv.elaboration_target('계속', previous) == {'turn': 2, 'query': '옛날엔 어땠어?'}
    assert fv.elaboration_target('여민루가 뭐야?', previous) is None
    assert fv.elaboration_target('계속', []) is None
    assert fv.elaboration_target('계속', [{'question': '안녕', 'answer': 'x', 'citations': []}]) is None
    assert fv.elaboration_target('계속', [{'question': '계속', 'answer': 'x', 'citations': [{'id': 'A'}]}]) is None


def test_cited_scene_and_ids():
    scenes = [[{'id': 'A'}, {'id': 'B'}], [{'id': 'C'}]]
    assert fv.cited_scene({'citations': [{'id': 'C'}]}, scenes) == 2
    assert fv.cited_scene({'citations': [{'id': 'Z'}]}, scenes) == 0
    assert fv.cited_scene({}, scenes) == 0
    assert fv.cited_ids([{'citations': [{'id': 'A'}, {}]}, {'citations': None}, {}]) == {'A'}


# --- plain wording ---------------------------------------------------------------------------

L1 = '‘오늘 날씨’에 관해서는 이 발췌에서 확인하기 어려워요.'


def test_rule1_removes_quotes_and_jargon():
    out = fv.plain('영인산이 있어요. ' + L1, 'partial', '아루')
    assert out == '영인산이 있어요. 오늘 날씨에 대해서는 제가 가진 기록에서 찾지 못했어요.'


def test_rule2():
    assert fv.plain('카페가 있어요. 일부 설명은 원문 인용과 대조해 확인하기 어려워요.', 'partial') == \
        '카페가 있어요. 더 자세한 내용은 기록에서 확인하지 못했어요.'


def test_rule3():
    out = fv.plain('주민은 말했어요. 방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요.', 'partial')
    assert out == '주민은 말했어요. 지금도 그런지는 가기 전에 한 번 확인해 보세요.'


def test_rule4_and_suggestion_for_uncertain():
    out = fv.plain('이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.', 'uncertain', '다온')
    assert out.startswith('그건 제가 가진 기록에서 찾지 못했어요. ')
    assert '재밌는 옛이야기' in out
    out = fv.plain('이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.', 'uncertain', '아루')
    assert '가볼 만한 곳' in out


def test_rule5_probe_weather_case():
    answer = '방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요. ' + L1
    out = fv.plain(answer, 'uncertain', '아루')
    assert out.startswith('오늘 날씨에 대해서는 제가 가진 기록에서 찾지 못했어요. ')
    assert '지금도 그런지' not in out and '발췌' not in out
    assert out.count('찾지 못했어요') == 1


def test_rule5_kind3_alone_in_empty_answer_becomes_a_limit():
    out = fv.plain('방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요.', 'uncertain', '아루')
    assert out.startswith('그건 제가 가진 기록에서 찾지 못했어요. ') and '가기 전에' not in out


def test_rule5_one_limit_only_and_exact_repeats_and_kind2_loses_to_kind1():
    answer = ('내용이에요. 일부 설명은 원문 인용과 대조해 확인하기 어려워요. ' + L1 + ' ' + L1 + ' '
              '‘주차’에 관해서는 이 발췌에서 확인하기 어려워요.')
    out = fv.plain(answer, 'partial', '아루')
    assert out == '내용이에요. 오늘 날씨에 대해서는 제가 가진 기록에서 찾지 못했어요.'
    twice = fv.plain('내용이에요. ' + '일부 설명은 원문 인용과 대조해 확인하기 어려워요. ' * 2, 'partial')
    assert twice == '내용이에요. 더 자세한 내용은 기록에서 확인하지 못했어요.'


def test_rule5_no_suggestion_when_content_exists_or_mode_is_not_uncertain():
    assert '대신' not in fv.plain('있어요. ' + L1, 'partial', '아루')
    assert '대신' not in fv.plain(L1, 'partial', '아루')


def test_rule6_leaked_lead_in():
    leak = "방문객이 물은 '어디서 나온 얘기야?'에 대해, 아산1리는 행정리라는 설명은 공개 기록에 나와 있어요."
    assert fv.plain(leak, 'answer') == '아산1리는 행정리라는 설명은 공개 기록에 나와 있어요.'
    assert fv.plain('방문객이 물은 “뭐야”에 대해, 답이에요.', 'answer') == '답이에요.'
    assert fv.plain('방문객이 물은 ‘뭐야’에 대해, 답이에요.', 'answer') == '답이에요.'
    two = '첫 문장이에요. 방문객이 물은 "뭐야"에 대해, 답이에요.'
    assert fv.plain(two, 'answer') == '첫 문장이에요. 답이에요.'
    assert fv.plain('그가 방문객이 물은 "뭐야"에 대해, 라고 했어요.', 'answer') == '그가 방문객이 물은 "뭐야"에 대해, 라고 했어요.'


LONG = ('영인면 영인초등학교로 들어가는 길, 여느 초등학교의 교문과는 다른 누각이 눈길을 사로잡았다. '
        '바로 조선 시대, 아산현 관아 입구에 세워졌던 문루(門樓)인 ‘여민루(慮民樓)’다. 100년이 넘는 영인초등학교 역사의 일부인 이곳은 '
        '마을 어르신들께는 어린 시절 기둥을 타고 올라가 딱지치기를 하고, 부채 들고 선비 놀음을 하기도 했던 친숙하고 소중한 공간이다.')


def test_rule7_long_quote_is_a_prefix_with_ellipsis():
    answer = f'해당 기록에는 “{LONG}”라고 나와요.'
    out = fv.plain(answer, 'answer')
    quote = out[len('해당 기록에는 “'):out.index('”라고')]
    assert quote.endswith('…') and LONG.startswith(quote[:-1]) and len(quote) <= 121
    assert quote[:-1].endswith('다.') and out.endswith('”라고 나와요.')


def test_rule7_short_quotes_and_other_quotes_untouched():
    short = '해당 기록에는 “짧은 말이에요.”라고 나와요.'
    assert fv.plain(short, 'answer') == short
    other = f'기록에는 이렇게 적혀 있어요. “{LONG}”'
    assert fv.plain(other, 'answer') == other
    said = f'인터뷰 당시 한 주민은 “{LONG}”라고 말했어요.'
    out = fv.plain(said, 'answer')
    assert out != said and out.endswith('…”라고 말했어요.')


def test_rule7_hard_cut_when_first_sentence_is_long_and_stays_balanced():
    text = '가' * 100 + '(' + '나' * 60 + ')' + '다' * 50
    out = fv.plain(f'해당 기록에는 “{text}”라고 나와요.', 'answer')
    quote = out[len('해당 기록에는 “'):out.index('”라고')]
    assert quote == '가' * 100 + '…'
    assert text.startswith(quote[:-1])


def test_limits_inside_quotes_are_not_touched():
    answer = '“일부 설명은 원문 인용과 대조해 확인하기 어려워요.” 라고 적혀 있어요. ' + L1
    out = fv.plain(answer, 'partial', '아루')
    assert out.startswith('“일부 설명은 원문 인용과 대조해 확인하기 어려워요.”')
    assert out.endswith('오늘 날씨에 대해서는 제가 가진 기록에서 찾지 못했어요.')


def test_plain_is_total_and_idempotent():
    for odd in ['', '   ', None, 5, '😀' * 500, '“', '”라고 나와요.', '‘’에 관해서는 이 발췌에서 확인하기 어려워요.']:
        fv.plain(odd, 'uncertain', None)
    for text, mode in [(L1, 'uncertain'), ('내용. ' + L1, 'partial'), (f'해당 기록에는 “{LONG}”라고 나와요.', 'answer')]:
        once = fv.plain(text, mode, '아루')
        assert fv.plain(once, mode, '아루') == once
    assert fv.plain('평범한 답이에요.', 'answer') == '평범한 답이에요.'


def test_rule7_hard_cut_prefers_a_word_boundary():
    text = ' '.join(['단어' + str(i) for i in range(60)])
    out = fv.shorten_quote(text)
    assert out.endswith('…') and text.startswith(out[:-1]) and not text[len(out) - 1:].startswith('어')
    assert len(out) <= 121 and out[:-1] == out[:-1].rstrip()


@pytest.mark.parametrize('text', ['또 다른 거', '다른 건 없어?', '다른 거 해줘', '다른 거', '딴 거'])
def test_bare_another_counts_only_in_story_context(text):
    assert not fv.is_story_request(text)
    assert fv.is_story_request(text, story_context=True)


def test_story_context_from_previous_turns():
    story = [{'question': '재밌는 얘기 해줘', 'answer': 'a', 'citations': [{'id': 'X'}]}]
    place = [{'question': '카페 있어?', 'answer': 'a', 'citations': [{'id': 'Y'}]}]
    assert fv.story_context(story)
    assert not fv.story_context(place)
    assert fv.story_context(place, lambda ident: 'audio')
    assert not fv.story_context(place, lambda ident: 'public_catalog')
    assert not fv.story_context([{'question': '옛날얘기', 'answer': 'a', 'citations': []}])
    assert not fv.story_context([])


@pytest.mark.parametrize('text', ['안녕하세용', '누구세요?', '너 누구야용', '뭐 물어보면 돼요?', '뭘 물어봐야 해?', '뭘 할 수 있는데?',
                                  '음 안녕 ㅋㅋ', 'ㅋㅋ 너 누구야', '그럼 도와줘요', '아 너 AI야?', '지금 몇 시야 ㅎㅎ', '그러면 오늘 날씨 어때요'])
def test_natural_variants(text):
    assert fv.quick_kind(text) is not None


@pytest.mark.parametrize('text', ['그 뒤는?', '그 후는?', '그 다음은?', '좀 더 얘기해 주세요', '더 설명해줘', '더 알려주세요', '음 계속 ㅋㅋ',
                                  '자세히 알려주세요', '그럼 더 자세히'])
def test_elaboration_variants(text):
    assert fv.is_elaboration(text)


@pytest.mark.parametrize('text', ['자세히 보면 뭐가 있어?', '하나 더 물어볼게 향교는?', '주말에 가도 돼?', '내일 가면 뭐 해?', '오늘 뭐 해?',
                                  '계속 살았어?'])
def test_additional_negatives_trigger_nothing(text):
    for mid in (False, True):
        assert fv.quick_kind(text, mid) is None
    assert not fv.is_story_request(text, True) and not fv.is_elaboration(text)


@pytest.mark.parametrize('text', ['이름이 뭐야?', '몇 시야?', '며칠이야?', '날짜 알려줘', '어떻게 이용하면 돼?', '뭐 하면 돼?', '가짜야?',
                                  '사람이야?', '무슨 요일이야?', '사용법 알려줘'])
def test_unanchored_forms_are_followups_mid_topic(text):
    assert fv.quick_kind(text, mid_topic=True) is None
    assert fv.quick_kind(text, mid_topic=False) is not None


@pytest.mark.parametrize('text', ['안녕', '너 누구야', '너 AI야?', '오늘 날씨 어때?', '지금 몇 시야?', '오늘 며칠이야?', '뭐 물어보면 돼?',
                                  '도와줘', '미세먼지 어때', '누구세요'])
def test_anchored_forms_fire_mid_topic(text):
    assert fv.quick_kind(text, mid_topic=True) is not None


def test_rule6_quote_prefix_is_never_degenerate():
    for text in ['1. ' + '가나다라 ' * 40, '1973. 12. 2. ' + '마을 회관 ' * 40, 'A는 ‘' + '나다라마 ' * 40]:
        out = fv.shorten_quote(text)
        assert text.startswith(out[:-1]) and out.endswith('…')
        assert len(out) >= 40 and len(out) <= 121
        assert out[:-1] == out[:-1].rstrip()


def test_rule6_sentence_boundary_needs_forty_characters():
    text = '짧은 문장이에요. ' + '길게 이어지는 설명이 계속돼요 ' * 8 + '끝났어요. 그리고 더 있어요 ' + '말 ' * 80
    out = fv.shorten_quote(text)
    assert out.startswith('짧은 문장이에요.') and len(out) > 40


def test_rule7_lead_in_inside_a_quotation_is_kept():
    text = "“방문객이 물은 '뭐야'에 대해, 라고 적혀 있어요.” 입니다."
    assert fv.plain(text, 'answer') == text


def test_rule8_line_breaks_survive():
    text = '첫 줄이에요.\n둘째 줄이에요. 일부 설명은 원문 인용과 대조해 확인하기 어려워요.\n셋째 줄이에요.'
    assert fv.plain(text, 'partial') == '첫 줄이에요.\n둘째 줄이에요. 더 자세한 내용은 기록에서 확인하지 못했어요.\n셋째 줄이에요.'
    dropped = '첫 줄이에요.\n일부 설명은 원문 인용과 대조해 확인하기 어려워요. ‘뭐’에 관해서는 이 발췌에서 확인하기 어려워요.\n끝.'
    out = fv.plain(dropped, 'partial')
    assert out == '첫 줄이에요.\n뭐에 대해서는 제가 가진 기록에서 찾지 못했어요.\n끝.'
