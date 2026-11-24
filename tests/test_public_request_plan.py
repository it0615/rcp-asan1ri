import pytest

from tools.persona_chat.public_request_plan import (
    MediaBinding, active_place_query, is_completed_place_transition, plan_request,
)


ALIASES = {
    '서림향교': 'school',
    '서림 향교': 'school',
    '남문 누각': 'gate',
    '남문': 'gate',
    '중앙마을': 'village',
    '마을 회관': ('center-north', 'center-south'),
    '북쪽 회관': 'center-north',
    '남쪽 회관': 'center-south',
}

VISIT_ALIASES = {'아산향교': 'hyanggyo', '향교': 'hyanggyo', '여민루': 'yeominru'}


@pytest.mark.parametrize(('question', 'target', 'kinds'), [
    ('이제 여민루로 갈게요. 건물 사진이랑 찾아가는 지도 같이 부탁해요.', 'yeominru', ('photo', 'map')),
    ('향교는 봤으니 이제 여민루는 어떤 곳인가요? 사진이랑 지도도 보여 주세요.', 'yeominru', ('photo', 'map')),
    ('여민루가 예전에 무슨 곳인지 설명하고 사진이랑 지도를 보여줘.', 'yeominru', ('photo', 'map')),
    ('이젠 여민루도 가 보려고요. 실제 사진이랑 위치 지도 같이 볼래요.', 'yeominru', ('photo', 'map')),
    ('아산향교 외관 사진 하나랑 어디 있는지 약도를 붙여주세요.', 'hyanggyo', ('photo', 'map')),
    ('아산향교 도로명 주소와 사진도 보여 줘.', 'hyanggyo', ('photo',)),
    ('여민루 전경 사진만 다시 하나 볼 수 있어요?', 'yeominru', ('photo',)),
    ('그럼 여민루 쪽으로 가는 지도 링크도 다시 띄워 주세요.', 'yeominru', ('map',)),
    ('아산향교 위치가 나오는 약도도 볼 수 있나요?', 'hyanggyo', ('map',)),
    ('아산향교는 지도에서 어느 지점인지 표시해 주세요.', 'hyanggyo', ('map',)),
    ('아산향교 도착 지점만 지도에서 눌러 보고 싶어요.', 'hyanggyo', ('map',)),
    ('기록팀이 아산향교에서 찍은 실제 사진 한 장 부탁해요.', 'hyanggyo', ('photo',)),
    ('이번 답사는 여민루로 옮길게요. 여민루 기록팀 사진 한 장이랑 지도도 같이 봐요.', 'yeominru', ('photo', 'map')),
    ('아산향교 본 적 없는데 한눈에 볼 수 있게 사진이랑 가는 지도 둘 다 부탁해요.', 'hyanggyo', ('photo', 'map')),
    ('이제 여민루 갈 건데 건물 사진 붙이고 지도에서 위치도 같이 짚어 주세요.', 'yeominru', ('photo', 'map')),
    ('아산향교도 다시 볼래요. 가리키는 지도와 외관 사진을 꺼내 주세요.', 'hyanggyo', ('map', 'photo')),
    ('아산향교에선 공부하던 건물하고 제사 올리던 건물이 따로였어요? 이름 둘 다 알려주고 기록팀 사진 한 장도 붙여 주세요.',
     'hyanggyo', ('photo',)),
    ('이제 여민루 쪽으로 옮길래요. 예전에는 무슨 건물이었는지 한 문장, 지금 모습하고 약도도 한 번에 부탁해요.',
     'yeominru', ('photo', 'map')),
    ('학교는 됐고, 아산향교 모습이나 입구를 기록팀에서 찍어 둔 사진이 있으면 보여주세요.', 'hyanggyo', ('photo',)),
    ('아산향교의 공부하던 곳 이름과 제례 공간 이름을 알려주고, 기록팀이 현장에서 찍은 사진 한 장을 붙여 주세요.',
     'hyanggyo', ('photo',)),
    ('이번엔 여민루 앞에서 기다릴 거예요. 옛날에 뭐 하던 곳인지랑 사진, 지도도 같이 주세요.',
     'yeominru', ('photo', 'map')),
    ('이제 향교는 그만 보고 여민루로 갈래요. 사진이랑 위치 지도만 띄워 주세요.', 'yeominru', ('photo', 'map')),
])
def test_visit_phrasings_bind_requested_media_to_the_current_place(question, target, kinds):
    old = 'hyanggyo' if target == 'yeominru' else 'yeominru'
    result = plan_request(question, VISIT_ALIASES, previous_places=(old,))
    assert result.places == (target,)
    assert result.media == tuple(MediaBinding(kind, target) for kind in kinds)
    assert not result.unresolved_media


@pytest.mark.parametrize(('question', 'kinds'), [
    ('마지막으로 거기 위치 약도도 다시 한 장 부탁해요.', ('map',)),
    ('거기 다시 약도도 보여줘요.', ('map',)),
    ('그곳 한 번 더 사진도 부탁해요.', ('photo',)),
    ('그 다음 그곳 약도도 바로 부탁해요.', ('map',)),
    ('헷갈릴까 봐 약도랑 사진 한 번만 더 보내 주실래요?', ('map', 'photo')),
    ('길 잃을까 봐 건물 사진이랑 약도만 같이 한 번 더 부탁해요.', ('photo', 'map')),
])
def test_visit_followups_inherit_only_a_single_signed_place(question, kinds):
    result = plan_request(question, VISIT_ALIASES, previous_places=('yeominru',))
    assert result.media == tuple(MediaBinding(kind, 'yeominru') for kind in kinds)
    multi = plan_request(question, VISIT_ALIASES, previous_places=('hyanggyo', 'yeominru'))
    assert not multi.media and multi.unresolved_media == kinds


def test_completed_visit_acknowledgment_has_no_old_place_focus():
    acknowledgment = '아산향교 방문은 일단 됐어요.'
    question = acknowledgment + ' 여민루 사진이랑 약도만 꺼내 주세요.'
    result = plan_request(question, VISIT_ALIASES, previous_places=('hyanggyo',))
    assert result.places == ('yeominru',)
    assert is_completed_place_transition(acknowledgment, VISIT_ALIASES)
    assert not is_completed_place_transition(question, VISIT_ALIASES)


@pytest.mark.parametrize(('lead', 'media'), [
    ('서림향교 알아봤으니까 이제 남문 쪽으로 갈게요.', '지도하고 기록팀 사진도 한 장 같이요.'),
    ('서림향교는 둘러봤으니 이번엔 남문 쪽에 가 볼래요.', '약도랑 우리 아카이브 사진도 함께요.'),
    ('일단 서림향교 확인했으니 이제 남문으로 옮길게요.', '약도와 기록팀이 찍은 사진 한 장도요.'),
])
def test_retired_place_stays_out_of_coordinated_fact_and_credited_media(lead, media):
    question = f'{lead} 운영 시간은 안내에 어떻게 나와요? {media}'
    current = active_place_query(question, ALIASES)
    assert '서림향교' not in current
    result = plan_request(current, ALIASES, previous_places=('school',))
    assert result.places == ('gate',)
    assert result.media == (MediaBinding('map', 'gate'), MediaBinding('photo', 'gate'))
    assert result.explanation and not result.needs_clarification


def test_credited_media_coordinators_do_not_hide_separate_or_negated_targets():
    assert _plan('남문 지도와 서림향교 기록팀 사진도 한 장 보여 주세요.').media == (
        MediaBinding('map', 'gate'), MediaBinding('photo', 'school'),
    )
    rejected = _plan('남문 지도하고 기록팀 사진 말고 운영 시간만 알려 줘.')
    assert not rejected.media and not rejected.unresolved_media


def test_media_mentioned_as_aside_is_not_requested_output():
    result = plan_request('사진과 별개로 아산향교 건물 중에 공부하던 공간 이름이 뭐예요?', VISIT_ALIASES)
    assert result.explanation and not result.media and not result.unresolved_media


@pytest.mark.parametrize(('question', 'active'), [
    ('아산향교 방문은 일단 됐어요. 여민루 사진이랑 약도만 꺼내 주세요.', '여민루 사진이랑 약도만 꺼내 주세요.'),
    ('향교는 봤으니 이제 여민루는 어떤 곳인가요?', '이제 여민루는 어떤 곳인가요?'),
    ('아산향교 말고 여민루는 어떤 건물이었어요?', '여민루는 어떤 건물이었어요?'),
    ('아루야, 아산향교 말고 여민루는 어떤 건물이었어요?', '여민루는 어떤 건물이었어요?'),
    ('아산향교 연도 말고 여민루랑 향교 주소가 궁금해요.', None),
    ('아산향교를 보고 여민루도 갈 거예요.', None),
    ('아산향교 말고 낯선 절 근처 여민루 사진이 있나요?', None),
    ('“아산향교 말고”라는 말을 들었는데 여민루는 어디쯤 있어요?', None),
    ('이제 향교는 그만 보고 여민루로 갈래요. 사진이랑 위치 지도만 띄워 주세요.',
     '여민루로 갈래요. 사진이랑 위치 지도만 띄워 주세요.'),
    ('아산향교는 그만 보고 싶지 않아요. 여민루도 어떤 곳인가요?', None),
])
def test_explicit_place_switch_keeps_only_the_new_question(question, active):
    assert active_place_query(question, VISIT_ALIASES) == (active or question)


@pytest.mark.parametrize(('question', 'active'), [
    ('그다음은 남문으로 갈게요. 지붕은 무슨 모양인가요?', '남문 지붕은 무슨 모양인가요?'),
    ('그 다음에는 서림향교에 가 볼래요. 거기 사진 보여 주세요.', '서림향교 거기 사진 보여 주세요.'),
    ('그다음은 서림향교가 나와요. 무슨 자료였죠?', None),
    ('그다음은 마을 회관으로 갈게요. 주소는 어디예요?', None),
    ('그다음은 남문으로 갈게요. 서림향교와 비교해 주세요.', None),
])
def test_sequenced_visit_binds_a_following_clause_only_to_a_unique_destination(question, active):
    assert active_place_query(question, ALIASES) == (active or question)


def _plan(question, **kwargs):
    return plan_request(question, ALIASES, **kwargs)


def test_different_places_bind_to_the_media_requested_for_each():
    result = _plan('남문 누각 사진 한 장이랑 서림향교 약도를 같이 보여 주세요.')
    assert result.places == ('gate', 'school')
    assert result.media == (MediaBinding('photo', 'gate'), MediaBinding('map', 'school'))
    assert not result.explanation and not result.needs_clarification


def test_project_photographer_prefix_does_not_replace_unknown_nearby_target():
    result = _plan('서림향교 옆 창고를 우리 기록팀이 찍은 사진 있으면 보여줘. 없으면 그 사실만 알려줘.')
    assert not result.media and result.unresolved_media == ('photo',)


@pytest.mark.parametrize(('question', 'target'), [
    ('서림향교의 안내판은 기록팀이 찍은 사진이 있어요?', 'school'),
    ('남문 누각의 단청과 목재 창호 사진 보여주세요.', 'gate'),
    ('중앙마을 숲길 이정표를 기록팀이 찍은 사진 한 장 보여줘요.', 'village'),
])
def test_photo_detail_keeps_its_explicit_place(question, target):
    result = _plan(question)
    assert result.media == (MediaBinding('photo', target),)
    assert not result.unresolved_media


def test_conditional_media_keeps_its_requested_photo_quantity():
    result = _plan('남문을 우리 기록팀이 찍은 사진이 있다면 세 장 붙여 주세요.')
    assert result.media == (MediaBinding('photo', 'gate', 3),)


def test_media_labels_can_precede_their_explicit_places():
    result = _plan('지도에는 서림향교, 사진으로는 남문 누각을 보여 주세요.')
    assert result.media == (MediaBinding('map', 'school'), MediaBinding('photo', 'gate'))


def test_coordinated_places_and_media_share_explicit_targets():
    result = _plan('남문이랑 서림 향교 지도와 사진도 보여 줄래요?')
    assert result.media == (MediaBinding('map', 'gate'), MediaBinding('map', 'school'),
                            MediaBinding('photo', 'gate'), MediaBinding('photo', 'school'))
    assert not result.needs_clarification


@pytest.mark.parametrize(('question', 'kind'), [
    ('서림향교 사진은 빼고 지도만 보여줘.', 'map'),
    ('서림향교 지도 말고 사진으로 부탁해요.', 'photo'),
    ('서림향교 사진은 보여주지 말고 장소를 지도에 표시해 주세요.', 'map'),
    ('서림향교 사진은 붙이고 지도는 빼고 연혁도 설명해 주세요.', 'photo'),
    ('서림향교 사진을 붙이고 지도는 빼고 연혁도 설명해 주세요.', 'photo'),
])
def test_negated_media_do_not_produce_bindings(question, kind):
    result = _plan(question)
    assert result.media == (MediaBinding(kind, 'school'),)
    assert not result.needs_clarification


def test_a_trailing_exclusion_applies_to_coordinated_media():
    result = _plan('서림향교 지도와 사진은 빼고 연혁만 설명해 주세요.')
    assert not result.media and not result.needs_clarification
    assert result.explanation


def test_negated_place_is_not_inherited_by_the_remaining_media():
    result = _plan('남문 누각 말고 서림향교 위치를 지도에 표시해 주세요.')
    assert result.places == ('school',)
    assert result.media == (MediaBinding('map', 'school'),)


def test_mix_media_fact_and_explicit_format_without_discarding_context():
    question = '남문 누각은 사진으로 보여 주고 서림향교의 주소와 역사도 표로 정리해 주세요.'
    result = _plan(question)
    assert result.media == (MediaBinding('photo', 'gate'),)
    assert result.format == 'table' and result.explanation and result.query == question


@pytest.mark.parametrize(('question', 'kind'), [
    ('마을 회관 사진 보여줘.', 'photo'),
    ('중앙대학교 지도에 표시해 줘.', 'map'),
    ('서림향교 옆 집 지도를 보여줘.', 'map'),
])
def test_ambiguous_or_unknown_location_cannot_use_default_or_signed_context(question, kind):
    result = _plan(question, previous_places=('school',), default_map_place='village')
    assert not result.media
    assert result.needs_clarification and result.unresolved_media == (kind,)


def test_resolves_valid_media_while_clarifying_independent_unknown_place():
    result = _plan('서림향교 사진과 모르는 새 절 지도를 보내줘.', default_map_place='village')
    assert result.media == (MediaBinding('photo', 'school'),)
    assert result.needs_clarification and result.unresolved_media == ('map',)


def test_factual_connector_does_not_bind_an_unknown_subject_to_the_named_place():
    result = _plan('서림향교 건물 이름을 알려주고 근처의 낯선 절 사진도 붙여 주세요.')
    assert not result.media and result.unresolved_media == ('photo',)


def test_request_for_a_different_map_does_not_turn_an_appearance_question_into_a_photo():
    result = _plan('남문 누각의 지금 모습은 글로 설명해 주세요. 서림향교 지도는 보여 주세요.')
    assert result.media == (MediaBinding('map', 'school'),)
    assert result.explanation and not result.unresolved_media


def test_current_appearance_and_map_retain_both_outputs_in_either_order():
    result = _plan('남문 누각은 언제 지었나요? 약도랑 지금 모습도 함께 부탁해요.')
    assert result.media == (MediaBinding('map', 'gate'), MediaBinding('photo', 'gate'))
    assert not result.unresolved_media


def test_default_map_applies_to_an_explicit_generic_map_request_only():
    result = _plan('우리 동네 약도 보여 줄래요?', default_map_place='village')
    assert result.media == (MediaBinding('map', 'village'),)
    assert not result.explanation and not result.needs_clarification
    unresolved = _plan('사진 좀 보여줘.', default_map_place='village')
    assert not unresolved.media and unresolved.needs_clarification


@pytest.mark.parametrize('question', ['사진 보여줘', '사진 좀 보여줘.', '사진만 볼 수 있어요?'])
def test_bare_photo_request_uses_only_one_confirmed_place(question):
    bound = _plan(question, previous_places=('school',))
    assert bound.media == (MediaBinding('photo', 'school'),)
    assert not bound.explanation and not bound.unresolved_media
    ambiguous = _plan(question, previous_places=('school', 'gate'))
    assert not ambiguous.media and ambiguous.unresolved_media == ('photo',)


@pytest.mark.parametrize('question', ['다른 각도도?', '다른 구도로 한 장 더 볼 수 있어요?', '다른 방향에서 찍은 것도 보여줘'])
def test_elliptical_alternate_view_requires_a_previously_shown_photo(question):
    shown = _plan(question, previous_places=('school',), previous_photo=True)
    assert shown.media == (MediaBinding('photo', 'school', another=True),)
    assert not shown.explanation and not shown.unresolved_media
    text_only = _plan(question, previous_places=('school',))
    assert not text_only.media and not text_only.unresolved_media


def test_deictic_media_request_uses_only_a_single_confirmed_place():
    assert _plan('그곳 사진도 보여줘.', previous_places=('school',)).media == (MediaBinding('photo', 'school'),)
    result = _plan('그곳 사진도 보여줘.', previous_places=('school', 'gate'))
    assert not result.media and result.needs_clarification


def test_deictic_photo_subject_and_provider_refer_to_one_image_request():
    query = '거기서 단청과 창호가 보이는 사진을 기록팀 사진으로 보여줘요.'
    plan = _plan(query, previous_places=('school',))
    assert plan.media == (MediaBinding('photo', 'school'),)
    assert not plan.needs_clarification
    assert _plan(query, previous_places=('school', 'gate')).needs_clarification


def test_photo_subject_can_follow_project_credit_but_cannot_replace_another_place():
    recognized = _plan('서림향교에 기록팀이 남긴 단청 사진 한 장 있을까요?')
    assert recognized.media == (MediaBinding('photo', 'school'),)
    different = _plan('서림향교 옆 이름 모를 절에 기록팀이 남긴 단청 사진 있나요?')
    assert not different.media and different.needs_clarification


@pytest.mark.parametrize('question', [
    '서림향교의 지도와 사진 자료에 무슨 차이가 있어요?',
    '여기 사진에 나온 문이 언제 지어졌어요?',
    '남문 누각을 지도에 표기했는지 알려 주세요.',
    '“서림향교 지도를 보여 주세요”라는 문장을 읽었어요.',
    '남문 누각 사진가의 역사도 알려 주세요.',
])
def test_media_words_in_discussion_do_not_become_output_requests(question):
    result = _plan(question, default_map_place='village')
    assert not result.media and not result.needs_clarification and result.explanation


@pytest.mark.parametrize(('question', 'expected', 'explanation'), [
    ('서림 향교가 어떤 곳인지 사진도 볼 수 있을까?', (MediaBinding('photo', 'school'),), True),
    ('초행이라 남문이 뭐 하는 곳인지, 위치 찍힌 그림이랑 건물 모습도 한 화면에서 보고 싶어',
     (MediaBinding('map', 'gate'), MediaBinding('photo', 'gate')), True),
    ('중앙마을의 연혁을 지도와 함께 보여줘', (MediaBinding('map', 'village'),), True),
    ('남문 사진하고 서림향교 사진도 설명해줘',
     (MediaBinding('photo', 'gate'), MediaBinding('photo', 'school')), True),
    ('서림 향교 위치 핀 찍어주고 어떤 곳인지 간단히', (MediaBinding('map', 'school'),), True),
    ('서림 향교가 지도에서 어디인지 알려 주세요', (MediaBinding('map', 'school'),), False),
    ('지도에는 서림향교 사진으로는 남문 누각을 보여 주세요.',
     (MediaBinding('map', 'school'), MediaBinding('photo', 'gate')), False),
    ('남문과 서림향교 각각 사진을 보여줘', (MediaBinding('photo', 'gate'), MediaBinding('photo', 'school')), False),
    ('중앙마을지도주세요', (MediaBinding('map', 'village'),), False),
])
def test_common_paraphrases_keep_visual_and_text_requests(question, expected, explanation):
    result = _plan(question)
    assert result.media == expected and result.explanation == explanation
    assert not result.needs_clarification


def test_short_deictic_and_unknown_postposed_map_are_distinguished():
    assert _plan('거기 사진도', previous_places=('school',)).media == (MediaBinding('photo', 'school'),)
    result = _plan('지도에 중앙대학교 위치를 표시해 줘.', default_map_place='village')
    assert not result.media and result.unresolved_media == ('map',)


def test_coordinated_places_share_map_and_photo_with_a_text_format():
    result = _plan('서림향교랑 남문 표시한 지도와 사진, 두 장소의 원래 쓰임을 표로 정리해 주세요.')
    assert result.media == (MediaBinding('map', 'school'), MediaBinding('map', 'gate'),
                            MediaBinding('photo', 'school'), MediaBinding('photo', 'gate'))
    assert result.explanation and result.format == 'table' and not result.needs_clarification


def test_format_chain_retains_the_target_of_an_attached_map():
    result = _plan('남문 위치랑 쓰임을 표로 정리하고 지도를 붙여줘')
    assert result.media == (MediaBinding('map', 'gate'),)
    assert result.explanation and result.format == 'table'


def test_unnecessary_map_is_excluded():
    result = _plan('서림향교 지도는 필요 없고 도로명 주소 알려줘')
    assert not result.media and not result.unresolved_media and result.explanation


def test_request_for_a_record_location_and_photo_does_not_guess_a_location():
    result = _plan('1981년 상여소리 기록은 어디에 있고 사진도 볼 수 있어?')
    assert result.explanation and not result.media and result.unresolved_media == ('photo',)


@pytest.mark.parametrize(('question', 'kind'), [
    ('지도도 좀', 'map'),
    ('그럼 약도도요', 'map'),
    ('사진도', 'photo'),
    ('사진도요', 'photo'),
    ('거기 다른 사진도 좀', 'photo'),
    ('다른 사진 한 장 보여줘', 'photo'),
])
def test_an_additional_medium_follows_a_trusted_previous_place(question, kind):
    result = _plan(question, previous_places=('school',), default_map_place='village')
    assert [(item.kind, item.place_id) for item in result.media] == [(kind, 'school')]
    assert not result.needs_clarification


def test_ambiguous_followup_must_not_default_to_the_village():
    result = _plan('지도도 좀', previous_places=('school', 'gate'), default_map_place='village')
    assert not result.media and result.unresolved_media == ('map',)
    assert _plan('지도 좀 보여줘', default_map_place='village').media == (MediaBinding('map', 'village'),)


@pytest.mark.parametrize('question', [
    '그 건물 사진 한 장만 볼래요.',
    '지금 둘러보던 누각 사진도 보여 주세요.',
    '방금 보던 전각 사진 한 장 주세요.',
    '지금 보던 건물 사진도 한 장 부탁해요.',
    '방금 둘러보고 있던 건물 사진도 볼래요.',
])
def test_a_referenced_structure_photo_follows_the_verified_destination(question):
    assert _plan(question, previous_places=('gate',)).media == (MediaBinding('photo', 'gate'),)
    assert _plan(question, previous_places=('gate', 'school')).unresolved_media == ('photo',)
    assert _plan(question).unresolved_media == ('photo',)


def test_joined_additional_media_share_the_previous_place():
    question = '거긴 뭐 하는 곳인데? 사진이랑 지도도 띄워 줘'
    result = _plan(question, previous_places=('school',), default_map_place='village')
    assert result.media == (MediaBinding('photo', 'school'), MediaBinding('map', 'school'))
    assert not result.unresolved_media
    ambiguous = _plan(question, previous_places=('school', 'gate'), default_map_place='village')
    assert not ambiguous.media and ambiguous.unresolved_media == ('photo', 'map')


@pytest.mark.parametrize('question', [
    '다른 마을 사진이랑 지도도 보여줘',
    '거기 말고 전혀 다른 곳 사진이랑 약도도',
])
def test_joined_media_keep_an_unknown_place_unresolved(question):
    result = _plan(question, previous_places=('school',), default_map_place='village')
    assert not result.media and result.unresolved_media == ('photo', 'map')


@pytest.mark.parametrize('question', [
    '거기 말고 지도도 좀',
    '다른 마을 지도도 좀',
    '시청 앞 지도도 좀',
])
def test_previous_place_cannot_override_a_different_unnamed_place(question):
    result = _plan(question, previous_places=('school',), default_map_place='village')
    assert not result.media and result.unresolved_media == ('map',)


def test_photo_quantity_and_alternative_are_scoped_to_the_requested_medium():
    result = _plan('기록팀에서 찍은 서림향교 사진 두 장만 보여줘', previous_places=('gate',))
    assert [(item.place_id, item.quantity, item.another) for item in result.media] == [('school', 2, False)]
    result = _plan('거기 다른 사진도 좀', previous_places=('school',))
    assert [(item.place_id, item.quantity, item.another) for item in result.media] == [('school', 1, True)]


@pytest.mark.parametrize('question', [
    '남문 사진 보여주고 돈 내야 되는지도 알려줘',
    '남문 지도랑 사진도 보여줘. 그리고 거기까지 걸어가면 얼마나 걸려?',
    '서림향교 사진도 보고 남문이 왜 생겼는지도 궁금해',
])
def test_colloquial_visit_questions_are_not_erased_by_media(question):
    result = _plan(question)
    assert result.media and result.explanation


def test_bare_media_clauses_can_be_requested_separately():
    result = _plan('남문 사진. 거기 지도도', previous_places=('school',), default_map_place='village')
    assert result.media == (MediaBinding('photo', 'gate'), MediaBinding('map', 'gate'))
