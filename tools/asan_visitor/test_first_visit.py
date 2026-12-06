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
                                  '너는 누구야 그리고 여민루는 뭐야', '여민루가 뭐야?', '', '   ', '!!!',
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
    assert fv.plain('그가 방문객이 물은 "뭐야"에 대해, 라고 했어요.', 'answer') == '그가 물으신 "뭐야"에 대해, 라고 했어요.'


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
                                  '도와줘', '오늘 미세먼지 어때', '누구세요', '날씨 어때?'])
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


# --- fix round 2 -----------------------------------------------------------------------------

@pytest.mark.parametrize('text', ['고마워', '고마워요', '감사합니다', '감사해요', 'ㄱㅅ', '땡큐', '잘 있어', '안녕히 계세요', '안녕히 가세요', '잘 가', '바이',
                                  '수고해요', '고마워용 ㅎㅎ', '음 감사합니다'])
def test_closing_thanks_and_bye_fire_anywhere(text):
    for mid in (False, True):
        assert fv.quick_kind(text, mid_topic=mid, after_question=True) == 'closing'


@pytest.mark.parametrize('text', ['응', '네', '넵', '알겠어', '알겠어요', '알았어', '오키', 'ㅇㅋ', '네네'])
def test_bare_acknowledgement_only_outside_a_topic(text):
    assert fv.quick_kind(text) == 'closing'
    assert fv.quick_kind(text, mid_topic=True) is None
    assert fv.quick_kind(text, after_question=True) is None


@pytest.mark.parametrize('text', ['고마워 근데 여민루는 뭐야?', '감사합니다 그런데 향교는?', '네 여민루 알려줘', '잘 가는 길 알려줘', '응 그래서?'])
def test_closing_never_with_a_real_question(text):
    assert fv.quick_kind(text) is None


def test_closing_replies():
    assert '다시 찾아' in fv.quick_reply('closing', '다온', '고마워')
    assert '또 놀러' in fv.quick_reply('closing', '아루', '잘 가')
    assert '네' in fv.quick_reply('closing', '아루', '알겠어')
    assert '찾지 못' not in fv.quick_reply('closing', '아루', '고마워')


@pytest.mark.parametrize('text', ['심심해', '심심해요', '지루해', '외로워', '우울해', '졸려', '배고파', '심심해ㅠㅠ', '아 심심해'])
def test_mood(text):
    for mid in (False, True):
        assert fv.quick_kind(text, mid_topic=mid) == 'mood'


@pytest.mark.parametrize('text', ['심심한데 재밌는 얘기 해줘', '배고픈데 맛집 있어?', '졸려서 못 가겠어 어디가 좋아'])
def test_mood_not_with_content(text):
    assert fv.quick_kind(text) is None


def test_mood_replies_fit_the_persona():
    assert '옛이야기 하나 들려드릴까요' in fv.quick_reply('mood', '다온', '심심해')
    assert '‘재밌는 얘기 해줘’' in fv.quick_reply('mood', '다온', '심심해')
    assert '가볼 만한 곳' in fv.quick_reply('mood', '아루', '심심해')
    assert '맛집' in fv.quick_reply('mood', '아루', '배고파')
    assert fv.quick_reply('mood', '아루', '외로워').startswith('마음이')


@pytest.mark.parametrize('text', ['이게 뭐야?', '이건 뭐예요', '이거 뭐하는 거야', '여기 뭐야', '이 사이트 뭐야', '이 챗봇 뭐야',
                                  'QR 찍고 들어왔는데 이게 뭐야?', '큐알 찍었는데 여기 뭐야', '링크 눌렀는데 이거 뭐하는 거야', '들어왔는데 이게 뭐예요'])
def test_whatis(text):
    assert fv.quick_kind(text, first_turn=True) == 'whatis'
    assert fv.quick_kind(text, mid_topic=True, first_turn=True) is None


@pytest.mark.parametrize('text', ['여기 뭐하는 데야?', '여기가 어디야?', '여기 뭐 있어?', '이게 뭐야 여민루?', '이 건물 뭐야'])
def test_whatis_leaves_village_questions_alone(text):
    assert fv.quick_kind(text) is None


def test_whatis_reply_introduces_the_service():
    text = fv.quick_reply('whatis', '다온')
    assert '가상 안내자 다온' in text and '아산1리 마을 기록' in text and text.count('‘') >= 3


@pytest.mark.parametrize('text', ['네 뭐야?', '네 사람이야', '네 누구야', '네 AI야'])
def test_bare_ne_is_yes_not_a_self_anchor(text):
    for mid in (False, True):
        assert fv.quick_kind(text, mid_topic=mid) is None


def test_ne_possessive_forms_still_identity():
    assert fv.quick_kind('네가 누구야?') == 'identity' and fv.quick_kind('네 이름이 뭐야?', mid_topic=True) == 'identity'


@pytest.mark.parametrize('text', ['거기 날씨 어때?', '눈이 와?', '비가 내려?', '기온은?', '미세먼지 어때'])
def test_weather_without_a_now_anchor_is_a_followup_mid_topic(text):
    assert fv.quick_kind(text, mid_topic=True) is None


@pytest.mark.parametrize('text', ['오늘 날씨 어때?', '내일 날씨 알려줘', '모레 날씨', '주말 날씨 어때', '이번 주 날씨 어때', '요즘 날씨 어때', '지금 비 와?',
                                  '날씨 어때?', '날씨는?', '오늘 눈 와?'])
def test_weather_with_a_now_anchor_fires_mid_topic(text):
    assert fv.quick_kind(text, mid_topic=True) == 'realtime'


def test_scene_chain_walks_back_through_one_scene_only():
    rows = [[{'id': 'A'}, {'id': 'B'}, {'id': 'C'}], [{'id': 'X'}]]
    turns = [{'citations': [{'id': 'X'}]}, {'citations': [{'id': 'A'}]}, {'citations': [{'id': 'B'}]}, {'citations': [{'id': 'C'}]}]
    assert fv.scene_chain(turns, rows) == (1, {'A', 'B', 'C'})
    turns.insert(3, {'citations': []})
    assert fv.scene_chain(turns, rows) == (1, {'C'})
    assert fv.scene_chain([{'citations': [{'id': 'Z'}]}], rows) == (0, set())
    assert fv.scene_chain([], rows) == (0, set())


def test_no_more_detail_says_the_story_ends_here_and_offers_another():
    for name in ('아루', '다온'):
        text = fv.no_more_detail(name)
        assert '여기까지만 남아 있어요' in text and '‘다른 얘기 해줘’' in text and '대신' not in text
    assert fv.is_story_request('다른 얘기 해줘')


def test_d1_visitor_asked_becomes_polite_outside_quotes():
    out = fv.plain("방문객이 물은 '아산1리는 행정리'라는 내용은 공개 기록에 나와 있어요.", 'answer')
    assert out == "물으신 '아산1리는 행정리'라는 내용은 공개 기록에 나와 있어요."
    quoted = '“방문객이 물은 것”이라고 했어요.'
    assert fv.plain(quoted, 'answer') == quoted


def test_d2_at_most_three_quote_frames():
    frames = ' '.join(f'인터뷰 당시 한 주민은 “말{i}”라고 말했어요.' for i in range(6))
    out = fv.plain('앞 문장이에요. ' + frames + ' 끝 문장이에요.', 'answer')
    assert out == '앞 문장이에요. ' + ' '.join(f'인터뷰 당시 한 주민은 “말{i}”라고 말했어요.' for i in range(3)) + ' 끝 문장이에요.'
    three = ' '.join(f'인터뷰 당시 한 주민은 “말{i}”라고 말했어요.' for i in range(3))
    assert fv.plain(three, 'answer') == three


def test_d3_redundant_limit_is_dropped():
    answer = ('아산1리 이장 개인 전화번호는 제가 가진 기록에서 확인되지 않아요. 면사무소 번호는 있어요. '
              '‘이장 개인 전화번호’에 관해서는 이 발췌에서 확인하기 어려워요.')
    out = fv.plain(answer, 'partial', '아루')
    assert out == '아산1리 이장 개인 전화번호는 제가 가진 기록에서 확인되지 않아요. 면사무소 번호는 있어요.'
    other = '영인산이 있어요. ‘특산물’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert fv.plain(other, 'partial').endswith('특산물에 대해서는 제가 가진 기록에서 찾지 못했어요.')
    positive_only = '이장 전화번호 안내가 있어요. ‘이장 전화번호’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert '찾지 못했어요' in fv.plain(positive_only, 'partial')


def test_d4_jargon_outside_quotes():
    assert fv.plain('이장 번호는 이 발췌에서 확인하기 어려워요.', 'partial') == '이장 번호는 제가 가진 기록에서 확인하기 어려워요.'
    assert fv.plain('이 발췌는 짧아요.', 'answer') == '이 기록은 짧아요.'
    assert fv.plain('“이 발췌에서”라고 해요.', 'answer') == '“이 발췌에서”라고 해요.'


def test_d5_suggestion_skips_asked_questions_and_rotates():
    limit = '이번에 찾은 자료로는 물으신 내용을 확인하기 어려워요.'
    first = fv.plain(limit, 'uncertain', '아루', asked=[], turns=0)
    assert '가볼 만한 곳 추천해줘' in first and '여민루가 뭐야?' in first
    later = fv.plain(limit, 'uncertain', '아루', asked=['가볼 만한 곳 추천해줘', '여민루가 뭐야'], turns=0)
    assert '가볼 만한 곳' not in later and '여민루가 뭐야?' not in later
    assert fv.plain(limit, 'uncertain', '아루', asked=[], turns=2) != first
    everything = list(fv._SUGGESTIONS['아루'])
    assert fv.plain(limit, 'uncertain', '아루', asked=everything) == '그건 제가 가진 기록에서 찾지 못했어요.'


def test_d5_limit_before_the_visit_note():
    answer = ('영인산에서 철쭉제가 열렸어요. 방문할 때도 같은 상황인지는 이 자료로 확인하기 어려워요. '
              '‘주차’에 관해서는 이 발췌에서 확인하기 어려워요.')
    out = fv.plain(answer, 'partial', '아루')
    assert out.index('주차에 대해서는') < out.index('가기 전에 한 번')


# --- fix round 3 -----------------------------------------------------------------------------

def test_d3_needs_two_topic_words_all_present_and_a_records_negative():
    one_word = '주차장 옆 매점은 지금은 없어요. ‘주차’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert fv.plain(one_word, 'partial').endswith('주차에 대해서는 제가 가진 기록에서 찾지 못했어요.')
    plain_absence = '예전에는 버스가 없어요. ‘버스 시간표’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert fv.plain(plain_absence, 'partial').endswith('버스 시간표에 대해서는 제가 가진 기록에서 찾지 못했어요.')
    partial_words = '버스 노선은 제가 가진 기록에 있어요. 시간표 내용은 알 수 없어요. ‘버스 시간표’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert '시간표에 대해서는' in fv.plain(partial_words, 'partial')
    substring = '시간표를 말한 사람은 없어요. 버스터미널은 있어요. ‘버스 시간표’에 관해서는 이 발췌에서 확인하기 어려워요.'
    assert '시간표에 대해서는' in fv.plain(substring, 'partial')
    real = ('아산1리 이장 개인 전화번호는 제가 가진 기록에서 확인되지 않아요. 면사무소 번호는 있어요. '
            '‘이장 개인 전화번호’에 관해서는 이 발췌에서 확인하기 어려워요.')
    assert fv.plain(real, 'partial', '아루') == ('아산1리 이장 개인 전화번호는 제가 가진 기록에서 확인되지 않아요. 면사무소 번호는 있어요.')
    assert fv.plain('이장 개인 전화번호는 자료에 없어요. ‘이장 전화번호’에 관해서는 이 발췌에서 확인하기 어려워요.', 'partial').count('찾지 못') == 0


@pytest.mark.parametrize('text', ['이게 뭐야?', '여기 뭐야?', '이건 뭐예요?', '향교 사진 찍었는데 이게 뭐야', '여민루 왔는데 이게 뭐야'])
def test_generic_whatis_needs_the_first_turn_and_a_real_arrival_clause(text):
    assert fv.quick_kind(text, first_turn=False) is None
    if '왔는데' in text or '찍었는데' in text:
        assert fv.quick_kind(text, first_turn=True) is None


@pytest.mark.parametrize('text', ['이게 뭐야?', '여기 뭐야?', 'QR 찍고 들어왔는데 이게 뭐야?', '링크 눌렀는데 이게 뭐야', '주소 치고 접속했는데 여기 뭐야'])
def test_generic_whatis_on_the_first_turn(text):
    assert fv.quick_kind(text, first_turn=True) == 'whatis'


@pytest.mark.parametrize('text', ['이 사이트 뭐야', '이 챗봇 뭐야', '이 페이지 뭐야?'])
def test_service_whatis_on_any_turn_without_citations(text):
    assert fv.quick_kind(text, first_turn=False) == 'whatis'
    assert fv.quick_kind(text, mid_topic=True, first_turn=False) is None


def test_offered_questions():
    assert fv.offered_question('mood', '다온', '심심해') == '재밌는 얘기 해줘'
    assert fv.offered_question('mood', '아루', '심심해') == '가볼 만한 곳 추천해줘'
    assert fv.offered_question('mood', '아루', '배고파') == '맛집 있어?'
    assert all(fv.offered_question(k, n) is None for k in ('greeting', 'help', 'whatis') for n in ('아루', '다온'))
    assert fv.offered_question('closing', '아루', '고마워') is None and fv.offered_question('identity', '아루') is None
    for text in ['응', '네', '넵', '좋아', '그래', '어', 'ㅇㅇ', '해줘', '들려줘', '좋아요']:
        assert fv.is_accept(text)
    assert not fv.is_accept('여민루가 뭐야?') and not fv.is_accept('네 그런데 향교는?')


@pytest.mark.parametrize('text', ['이 발췌는 짧아요.', '이 발췌가 짧아요.', '이 발췌를 봐요.', '이 발췌로는 몰라요.', '이 발췌에는 없어요.', '이 발췌도 있어요.'])
def test_d4_particles_follow_the_new_noun(text):
    expected = {'이 발췌는 짧아요.': '이 기록은 짧아요.', '이 발췌가 짧아요.': '이 기록이 짧아요.', '이 발췌를 봐요.': '이 기록을 봐요.',
                '이 발췌로는 몰라요.': '이 기록으로는 몰라요.', '이 발췌에는 없어요.': '이 기록에는 없어요.', '이 발췌도 있어요.': '이 기록도 있어요.'}
    assert fv.plain(text, 'answer') == expected[text]


def test_d4_and_d1_skip_every_kind_of_quotation():
    for text in ['‘이 발췌에서’ 라고 했어요.', '"이 발췌" 라고 했어요.', '“이 발췌”라고 했어요.', '‘방문객이 물은’ 말이에요.']:
        assert fv.plain(text, 'answer') == text


@pytest.mark.parametrize('text', ['고맙다', 'ㄱㅅㄱㅅ', '네 감사합니다', '감사합니다 수고하세요', '갈게요 고마워요'])
def test_more_closing_forms(text):
    assert fv.quick_kind(text, mid_topic=True, after_question=True) == 'closing'
    assert fv.closing_kind(text) in {'thanks', 'bye'}


# --- fix round 4 -----------------------------------------------------------------------------

@pytest.mark.parametrize('text', [
    '‘어머니가 “가자”라고 했다’고 말했어요.',
    '“그가 ‘간다’고 했다”고 해요.',
    '"그는 “간다”고 했다"고 해요.',
    '‘가 “나 ‘다’ 라” 마’ 라고요.',
    '앞 “일 ‘이 “삼” 사’ 오” 뒤 ‘육 “칠”’ 끝.',
    '짝이 없는 “따옴표 ‘와 이 발췌',
    '짝이 없는 ‘따옴표 “와 이 발췌에서 확인',
    '“여는 따옴표만 있고',
])
def test_nested_and_unbalanced_quotes_come_back_intact(text):
    out = fv.plain(text, 'answer')
    assert not any('\ue000' <= c <= '\uf8ff' for c in out)
    for part in ('“가자”', '‘간다’', '“삼”', '“칠”', '‘다’'):
        if part in text:
            assert part in out
    if '발췌' not in text:
        assert out == text


def test_nested_quote_example_from_review():
    text = '‘어머니가 “가자”라고 했다’고 말했어요.'
    assert fv.plain(text, 'answer') == text
    assert fv.plain('이 발췌에서는 ' + text, 'answer') == '제가 가진 기록에서는 ' + text


def test_private_use_characters_in_the_answer_return_the_original():
    text = '이상한 \ue000 글자가 있는 이 발췌는 짧아요. 일부 설명은 원문 인용과 대조해 확인하기 어려워요.'
    assert fv.plain(text, 'partial') == text
    assert fv.plain('\ue0010\ue000 “따옴표”', 'answer') == '\ue0010\ue000 “따옴표”'


@pytest.mark.parametrize('before,after', [
    ('이 발췌와 같아요.', '이 기록과 같아요.'), ('이 발췌로 봐요.', '이 기록으로 봐요.'), ('이 발췌로는 몰라요.', '이 기록으로는 몰라요.'),
    ('이 발췌로서 말해요.', '이 기록으로서 말해요.'), ('이 발췌가 짧아요.', '이 기록이 짧아요.'), ('이 발췌는 짧아요.', '이 기록은 짧아요.'),
    ('이 발췌를 봐요.', '이 기록을 봐요.'), ('이 발췌랑 비교해요.', '이 기록이랑 비교해요.'), ('이 발췌라고 해요.', '이 기록이라고 해요.'),
    ('이 발췌나 저 기록', '이 기록이나 저 기록'), ('이 발췌든 말든', '이 기록이든 말든'), ('이 발췌야.', '이 기록이야.'),
    ('이 발췌에 있어요.', '이 기록에 있어요.'), ('이 발췌에는 없어요.', '이 기록에는 없어요.'), ('이 발췌도 있어요.', '이 기록도 있어요.'),
    ('이 발췌만 봐요.', '이 기록만 봐요.'), ('이 발췌의 끝', '이 기록의 끝'), ('이 발췌까지 봐요.', '이 기록까지 봐요.'),
    ('이 발췌부터 봐요.', '이 기록부터 봐요.'), ('이 발췌처럼 봐요.', '이 기록처럼 봐요.'), ('이 발췌보다 길어요.', '이 기록보다 길어요.'),
    ('이 발췌 자체가', '이 기록 자체가'), ('이 발췌.', '이 기록.'), ('이 발췌', '이 기록'),
])
def test_particles_after_the_new_noun(before, after):
    assert fv.plain(before, 'answer') == after


def test_a_following_ordinary_word_is_not_taken_for_a_particle():
    # An unknown tail leaves the whole sentence unedited (never a half-rewritten one).
    assert fv.plain('이 발췌가운데 하나예요.', 'answer') == '이 발췌가운데 하나예요.'
    assert fv.plain('이 발췌가운데', 'answer') == '이 발췌가운데'


def test_offers_exist_only_for_shall_i_replies_and_match_the_reply_text():
    for kind in ('greeting', 'help', 'whatis', 'identity', 'closing'):
        assert fv.offered_question(kind, '다온', '고마워') is None
    for persona in ('아루', '다온'):
        for kind, question in (('mood', '심심해'), ('realtime', '오늘 날씨'), ('mood', '배고파')):
            offered = fv.offered_question(kind, persona, question)
            assert '‘' + offered + '’' in fv.quick_reply(kind, persona, question)


@pytest.mark.parametrize('text', ['네?', '어?', '그래?', '응??', '좋아?', '네 ?'])
def test_a_question_mark_is_never_an_acknowledgement_or_acceptance(text):
    assert not fv.is_accept(text)
    assert fv.quick_kind(text) is None and fv.quick_kind(text, first_turn=True) is None


# --- fix round 5 ---------------------------------------------------------------------------------

@pytest.mark.parametrize('tail,expected', [('와는', '과는'), ('로부터', '으로부터'), ('예요', '이에요'), ('였어요', '이었어요'),
                                           ('라도', '이라도'), ('라면', '이라면'), ('는요', '은요'), ('를요', '을요')])
def test_known_tails_follow_the_batchim_rule(tail, expected):
    out = fv.plain(f'이 발췌{tail} 달라요.', 'answer', '다온')
    assert '이 발췌' not in out and f'기록{expected}' in out


@pytest.mark.parametrize('text', ['이 발췌가나다는 달라요.', '이 발췌뭐라고요 다르죠.'])
def test_unknown_tails_leave_the_sentence_unedited(text):
    assert fv.plain(text, 'answer', '다온') == text


@pytest.mark.parametrize('text', ['“열린 인용 이야기예요. 이 발췌에서 끝.', '“가 “나” 다” 이 발췌에서 끝.', '“가” ” 이 발췌에서 끝.'])
def test_unbalanced_or_nested_quotes_return_the_answer_unchanged(text):
    assert fv.plain(text, 'answer', '다온') == text


@pytest.mark.parametrize('quote', ['「이 발췌에서 확인하기 어려워요」', '『제공된 자료에는』', '〈이 발췌〉', '‘제공된 자료에는 [청취불명]’'])
def test_other_quotation_marks_protect_their_contents(quote):
    assert quote in fv.plain(f'{quote}라고 해요.', 'answer', '다온')


def test_transcription_markers_go_outside_quotes_only():
    out = fv.plain('그때는 [청취불명] 어려웠대요 [웃음] 정말요. “그래 [청취불명] 맞아”', 'answer', '다온')
    assert out == '그때는 어려웠대요 정말요. “그래 [청취불명] 맞아”'
    assert fv.plain('배열 [1] 과 [abc] 예요.', 'answer', '다온') == '배열 [1] 과 [abc] 예요.'


def test_a_not_found_content_sentence_makes_the_limit_sentence_go():
    out = fv.plain('이장 전화번호는 제가 가진 기록에서 확인되지 않았어요. ‘이장 번호’에 관해서는 이 발췌에서 확인하기 어려워요.', 'answer', '다온')
    assert out.count('확인') == 1 and '찾지 못했어요' not in out and out.endswith('수 있어요.')


def test_a_found_content_sentence_keeps_its_limit_sentence():
    out = fv.plain('여민루는 누각이에요. ‘주차’에 관해서는 이 발췌에서 확인하기 어려워요.', 'answer', '다온')
    assert '주차에 대해서는 제가 가진 기록에서 찾지 못했어요.' in out


def test_provided_material_wording_is_replaced():
    out = fv.plain('제공된 자료에는 언급이 없어요. 제공된 자료에서 찾지 못했어요.', 'answer', '다온')
    assert '제공된' not in out and '제가 가진 기록에는' in out and '제가 가진 기록에서' in out
    assert '“제공된 자료에는”' in fv.plain('“제공된 자료에는”이라고 적혀 있어요.', 'answer', '다온')


def test_adjacent_record_frames_become_also_frames_but_resident_frames_do_not():
    out = fv.plain('해당 기록에는 “가”라고 나와요. 해당 기록에는 “나”라고 나와요. 해당 기록에는 “다”라고 나와요.', 'answer', '다온')
    assert out == '해당 기록에는 “가”라고 나와요. 또 “나”라고도 나와요. 또 “다”라고도 나와요.'
    resident = '인터뷰 당시 한 주민은 “가”라고 말했어요. 인터뷰 당시 한 주민은 “나”라고 말했어요.'
    assert fv.plain(resident, 'answer', '다온') == resident
    apart = '해당 기록에는 “가”라고 나와요. 그리고 좋아요. 해당 기록에는 “나”라고 나와요.'
    assert fv.plain(apart, 'answer', '다온') == apart


def test_oral_turn_and_chain():
    audio = lambda i: 'audio'
    t = lambda ids, content=None: {'citations': [{'id': i} for i in ids], **({'source_request': {'content': content}} if content else {})}
    assert fv.oral_turn(t(['a'], 'recollection'), audio) and fv.oral_turn(t(['a'], 'traditional_narrative'), audio)
    assert not fv.oral_turn(t(['a'], 'facts'), audio) and not fv.oral_turn(t([], 'recollection'), audio)
    assert not fv.oral_turn(t(['a']), audio) and not fv.oral_turn(t(['a'], 'recollection'))
    assert not fv.oral_turn(t(['a', 'b'], 'recollection'), lambda i: 'audio' if i == 'a' else 'catalog')
    assert not fv.oral_turn(None, audio) and not fv.oral_turn({'citations': 'x'}, audio)
    chain = fv.oral_chain([t(['z']), t(['a', 'b'], 'recollection'), t(['c'], 'recollection')], audio)
    assert set(chain) == {'a', 'b', 'c'}
    assert not fv.oral_chain([t(['a'], 'recollection'), t(['z'])], audio)


def test_only_listed_markers_go_and_only_outside_every_quote_style():
    assert fv.plain('저는 [일반] 주민이에요 [웃음].', 'answer', '다온') == '저는 [일반] 주민이에요.'
    assert fv.plain('[청취 불명] 그래요 [중략] 끝.', 'answer', '다온') == '그래요 끝.'
    for text in ['"가 [웃음] 나" 다.', "'가 [웃음] 나' 다.", '‘가 [웃음] 나’ 다.', '「가 [웃음]」 다.']:
        assert fv.plain(text, 'answer', '다온') == text
    assert fv.plain('[웃음]', 'answer', '다온') == '[웃음]'


def test_the_not_found_limit_is_dropped_only_right_after_a_records_not_found_sentence():
    limit = '‘약수터 위치’에 관해서는 이 발췌에서 확인하기 어려워요.'
    kept = fv.plain('이장 전화번호는 확인되지 않았어요. ' + limit, 'answer', '다온')
    assert '약수터 위치에 대해서는 제가 가진 기록에서 찾지 못했어요.' in kept
    kept = fv.plain('이장 번호는 제가 가진 기록에서 확인되지 않았어요. 여민루는 누각이에요. ' + limit, 'answer', '다온')
    assert '약수터 위치에 대해서는' in kept


# --- Task 11: starter answers ------------------------------------------------------------------------

BUTTONS = [('아루', '여민루는 어떤 곳인가요?', 'aru_yeominru'), ('아루', '아산1리의 옛 풍경을 들려주세요.', 'aru_old_scenes'),
           ('다온', '마을 주민의 기억을 어떻게 모았나요?', 'daon_how_collected'),
           ('다온', '기록집에는 어떤 이야기가 담겨 있나요?', 'daon_book_contents')]


@pytest.mark.parametrize('persona,question,key', BUTTONS)
def test_starter_answer_matches_its_own_persona_only(persona, question, key):
    other = '다온' if persona == '아루' else '아루'
    assert fv.starter_answer(question, persona)[0] == key
    assert fv.starter_answer('  ' + question.rstrip('.?') + ' ?! ', persona)[0] == key
    assert fv.starter_answer(question, other) is None
    assert fv.starter_answer(question + ' 자세히', persona) is None
    assert fv.starter_answer('음 ' + question, persona) is None


@pytest.mark.parametrize('bad', [None, 5, '', [], b'x'])
def test_starter_answer_never_raises(bad):
    assert fv.starter_answer(bad, '아루') is None and fv.starter_answer('여민루는 어떤 곳인가요?', bad) is None


@pytest.mark.parametrize('persona,question,key', BUTTONS)
def test_plain_wording_leaves_starter_answers_alone(persona, question, key):
    text = fv.starter_answer(question, persona)[1]
    assert fv.plain(text, 'answer', persona) == text
