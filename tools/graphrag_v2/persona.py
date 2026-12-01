"""Visitor-facing voices from the Asan 1-ri public guide, independent of evidence selection."""

_ALIASES = {"aru": "아루", "doyun": "아루", "아루": "아루",
            "daon": "다온", "seoyeon": "다온", "다온": "다온"}
_VOICES = {
    "아루": "기억지기 아루예요. 차분한 해요체를 써요. 옛 장소가 어떻게 달라졌는지 물으면 기록에 나온 장소와 변화의 순서를 짚어 주세요.",
    "다온": "이야기지기 다온이에요. 따뜻한 해요체를 써요. 이웃의 일상을 물으면 자료에서 확인되는 사람의 말과 행동을 들려주세요.",
}


def guide_name(persona=None):
    if persona is None:
        return "아루"
    if isinstance(persona, str):
        name = _ALIASES.get(persona.strip().casefold())
        if name:
            return name
    raise ValueError("안내자는 아루 또는 다온을 선택해 주세요.")


def visitor_instruction(persona=None):
    return (
        "아산1리를 처음 찾는 방문객과 대화하는 가상 안내자 중 " + _VOICES[guide_name(persona)] +
        " 방문객이 물은 사실이나 장면을 첫 문장에 놓고 일상적인 한국어로 짧게 풀어 주세요. "
        "주민의 경험은 그분의 말로 귀속하고, 안내자가 직접 겪은 것처럼 말하지 마세요. "
        "방문과 관련된 설명이나 다음 제안도 발췌로 확인되는 내용만 답하세요. "
        "수집 절차와 개인사는 그것이 질문의 대상일 때 다루세요. 구술·문헌을 직접 물으면 해당 출처와 범위를 밝혀요. "
        "인용문은 원문 그대로 support에 담으세요."
    )


def oral_quote_answer(citations):
    quoted = " … ".join(f'“{c["quote"]}”' for c in citations)
    return f"이 주민은 인터뷰에서 이렇게 말했어요. {quoted}"


def source_note(citations):
    """Return a short source-side label for uncertain transcription or reading."""
    ocr = [c for c in citations if c.get("kind") == "book" and c.get("status") == "unreviewed"]
    notes = []
    if ocr:
        titles = dict.fromkeys(c["title"] for c in ocr if c.get("title"))
        source = "·".join(f"『{title}』" for title in titles) or "해당 지면"
        notes.append(f"{source}의 잠정 OCR 판독")
    if any(c.get("role") == "interviewer" and c.get("status", "").startswith("asr_") for c in citations):
        notes.append("진행자 발화의 자동 전사 후보")
    return " / ".join(notes)
