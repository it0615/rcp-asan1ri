"""Compose a requested visit recap from two independently verified prior sources."""
import re


_ANCHOR = re.compile(r"([가-힣0-9]{2,})\s*(?:의\s*)?(앞|옆|뒤|입구|건너편|맞은편)(?:에서|에|의|을|\s)")
_LIVED = re.compile(r"(?:었|았|했|갔|왔|졌|됐|셨)(?:어요|죠|다|거든|잖|지)|(?:하|가|보|타|먹|들|신|싣|걷|길|일하|팔|모이)러")
_ROLE = re.compile(r"관아|출입문|옛날|이었던|쓰였|사용했|역할|만들었|세웠")
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def visit_recap(question, history):
    if not (re.search(r"아까|앞서|방금|처음에|지금까지",question)
            and re.search(r"엮|묶|요약|정리",question)
            and re.search(r"두\s*문장|2\s*문장",question)
            and re.search(r"주민|어르신|마을\s*사람",question)):
        return None
    anchor = _ANCHOR.search(question)
    if not anchor:
        return None
    word = anchor[1]
    location = re.compile(re.escape(word) + r"\s*(?:의\s*)?" + re.escape(anchor[2]))
    docs, spoken = [], []
    for turn, items in enumerate(history):
        for item in items:
            if item.get("status") != "model_checked":
                continue
            witnesses = item.get("quotes", ())
            place_item = any(location.search(q.get("quote", "")) for q in witnesses)
            for quote in witnesses:
                text = quote.get("quote","").strip()
                for sentence in _SPLIT.split(text):
                    if not 6 <= len(sentence) <= 170:
                        continue
                    if place_item and quote["kind"] in {"web","web_capture","public_catalog"} and word in sentence:
                        docs.append((bool(_ROLE.search(sentence)), -turn, -len(sentence), sentence, quote))
                    if (quote["kind"]=="audio" and quote.get("role")=="resident"
                            and quote.get("status") in {"reviewed","reviewed_ready","human_reviewed"}
                            and _LIVED.search(sentence)):
                        # A description of someone doing something supplies a scene.
                        action = bool(re.search(r"(?:서서|싣고|모여|떠다|하며|해서|타고|걸어|하러|보러|나가|가서)",sentence))
                        spoken.append((action, bool(re.search(r"(?:어요|아요|였죠|했죠|했지)[.!]?$", sentence)),
                                       -len(sentence), sentence, quote))
    if not docs or not spoken:
        return [], ["앞서 확인한 답에서 그 장소와 주민의 생활 장면을 함께 찾지 못했어요. 장소나 장면을 하나 짚어 주세요."]
    def best(choices):
        return max(choices,key=lambda v:v[:3])[-2:]
    place, source = best(docs)
    memory, resident = best(spoken)
    place = re.sub(r"\([\u3400-\u9fff\s]+\)","",place)
    place = re.sub(r"있다[.!]?$","있어요.",place)
    place = re.sub(r"였다[.!]?$","였어요.",place)
    place = re.sub(r"이다[.!]?$","이에요.",place)
    return [
        {"answer":place,"quotes":[source],"evidence_ids":[source["id"]],"status":"model_checked"},
        {"answer":f'한 주민은 “{memory.rstrip(".!?")}”라고 회고했어요.',"quotes":[resident],
         "evidence_ids":[resident["id"]],"status":"model_checked"},
    ], []
