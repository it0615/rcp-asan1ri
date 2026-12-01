"""Experimental guide with separate handling for nearby and explicitly resumed topics."""

from dataclasses import replace
import re

from tools.graphrag_v2.evidence_guard import check_claims
from tools.graphrag_v2.exports import format_name
from tools.graphrag_v2.persona import guide_name
from tools.graphrag_v2.retrieval import _messages, _object, _response
from tools.graphrag_v2.scope import compact
from tools.graphrag_v2.time_scope import guard_current_status
from tools.graphrag_v3 import ground
from tools.graphrag_v3.intent import recent_turns
from .focus import _prior_dialogue, _SCHEMA
from .guide import VisitorGuide


_CONTRAST = re.compile(r"(?:아니라|아니고|말고|대신에?)\s*[,，]?\s*")
_PICK_SCHEMA = _object({"scope": {"enum": ["new", "continue", "return"]}, **_SCHEMA["properties"]})
_RETURN_SCHEMA = _object({"allows_return": {"type": "boolean"}})
_PICK = """자료 검색에 쓸 방문객의 지칭을 정하세요. prior_dialogue는 최근 방문객 질문이고 visitor_subject는
방문객이 직접 언급해 검색에 이용한 이름입니다. 현재 질문이 새 대상을 직접 지정하면 scope=new입니다.
scope=continue는 가까운 대상을 계속 가리킬 때입니다. 정정 뒤 대명사나 대상의 일부를 물으면 방문객이 고친 새 이름을 유지하세요.
연속된 질문에서 같은 대상을 생략하면 visitor_subject를 이어가세요. 직전 안내자가 답하지 못해도 방문객의 대상은 유효합니다.
scope=return은 현재 발화에서 앞의 다른 화제를 다시 집어내는 단서를 실제로 제시했을 때입니다. 장소의 역사나 과거 시점 자체를 묻는 것은 복귀 단서가 아닙니다.
turns에는 근거가 되는 턴 번호, subject에는 그 방문객이 긍정한 이름이나 visitor_subject를 그대로 쓰세요.
reference에는 이번 question에서 실제로 그 대상을 가리키거나 화제를 되짚은 구절을 그대로 옮기세요.
terms에는 마지막 question에 적힌 속성과 조건만 그대로 옮기세요. scope=new라면 나머지 필드는 비우세요."""
_RETURN_CHECK = """이전의 다른 화제로 돌아가야 하는지 독립 판정하세요. current_focus는 가장 최근 방문객 화제,
candidate는 다른 과거 화제입니다. 마지막 question 속 cue가 이전 화제를 실제로 특정하는지
방문객들의 말과 문맥을 보고 판단하세요. 현재 화제의 일부나 위치를 가리키는 표현, 단순한 대명사,
조사 대상 자체의 옛날을 언급한 것만으로 앞의 다른 화제로 바꾸면 false입니다. 실제 지칭 전환이면 true입니다."""


def _positive(question):
    return _CONTRAST.split(question)[-1].strip()


def _corrected_subject(positive):
    clause = re.split(r"[.!?。！？]", positive, maxsplit=1)[0].strip(" ,")
    return re.sub(r"(?:이었어요|였어요|이에요|예요|입니다|이었죠|였죠)$", "", clause).strip()


def _dialogue(session):
    turns, grounded = _prior_dialogue(session)
    questions = {t["turn"]: t["question"] for t in turns}
    memory = {e["turn"]: e for e in session.get("revision_focus_history", [])
              if e["persona"] == session.get("persona") and questions.get(e["turn"]) == e["question"]
              and questions.get(e["turn"]-1) == e["previous_question"]}
    if session.get("revision_focus_history"):
        if memory:
            session["revision_focus_history"] = list(memory.values())
        else:
            session.pop("revision_focus_history")
    dialogue = []
    for t in turns:
        entry = memory.get(t["turn"])
        subject = entry["subject"] if entry and entry["question"] == t["question"] else ""
        dialogue.append({"turn": t["turn"], "visitor_question": t["question"],
                         "selected_clause": _positive(t["question"]), "visitor_subject": subject})
    return dialogue, grounded


def remember_focus(session, question, subject):
    """Store a retrieval reference only if attested in a visitor's own words."""
    dialogue, _ = _dialogue(session)
    if (not subject or len(subject) > 100 or
            not (subject in _positive(question) or any(subject in t["selected_clause"] or
                                                        subject == t["visitor_subject"] for t in dialogue))):
        return
    number = max(len(session.get("answer_history", [])), len(session.get("questions", []))) + 1
    prior = [e for e in session.get("revision_focus_history", []) if e["turn"] < number and e["persona"] == session.get("persona")]
    session["revision_focus_history"] = [*prior[-9:], {"turn": number, "persona": session.get("persona"),
                                                      "previous_question": dialogue[-1]["visitor_question"] if dialogue else None,
                                                      "question": question, "subject": subject}]


def _aligned_items(items, subject, turn):
    if turn["visitor_question"] == turn["selected_clause"]:
        return items
    # A previous guide may have answered about the discarded entity even after
    # the visitor corrected it. Its sources should not boost a new search.
    return [item for item in items if any(subject in s for s in [item["answer"], *(q["quote"] for q in
            item.get("quotes", []) if q.get("quote"))])]


def resolve_revision_focus(guide, question, session, plan):
    if plan.action != "lookup" or plan.reference_scope != "open":
        return plan, []
    positive = _positive(question)
    proposed = compact(plan.subject)
    if positive != question and proposed:
        if proposed in compact(positive):
            return plan, []
        if proposed in compact(question):
            target = _corrected_subject(positive)
            if target:
                return replace(plan, subject=target, search_query=positive, continuity="new"), []
    dialogue, grounded = _dialogue(session)
    if not dialogue:
        return plan, []
    choices = {t["turn"]: t for t in dialogue}
    near = dialogue[-1]
    recent = near["visitor_subject"]
    if near["selected_clause"] != near["visitor_question"]:
        recent = (plan.subject if proposed and proposed in compact(near["selected_clause"])
                  else _corrected_subject(near["selected_clause"]))
    elif not recent and proposed and proposed in compact(near["selected_clause"]):
        recent = plan.subject
    payload = {"question": question, "prior_dialogue": dialogue}
    try:
        choice = guide._generate(_messages(_PICK, payload), _PICK_SCHEMA, 220)
    except (OSError, ValueError, KeyError, TypeError):
        choice = {}
    if isinstance(choice, dict) and choice.get("scope") == "new":
        return plan, []
    if isinstance(choice, dict):
        ids, subject, cue, terms = (choice.get(k) for k in ("turns", "subject", "reference", "terms"))
        if (isinstance(ids, list) and 1 <= len(ids) <= 3 and all(type(i) is int and i in choices for i in ids)
                and isinstance(subject, str) and 0 < len(subject.strip()) <= 100
                and any(subject in choices[i]["selected_clause"] or subject == choices[i]["visitor_subject"] for i in ids)
                and isinstance(cue, str) and cue.strip() and cue in question and isinstance(terms, list)
                and 1 <= len(terms) <= 5 and all(isinstance(t, str) and t.strip() and t in question for t in terms)):
            rest = question.replace(cue, " ")
            for term in terms:
                rest = rest.replace(term, " ")
            if proposed and proposed != compact(subject) and proposed in compact(rest):
                return plan, []
            local = subject in near["selected_clause"] or subject == recent
            if recent and subject != recent and recent in near["selected_clause"]:
                local = False
            use = local and choice.get("scope") in ("continue", "return")
            if not local and choice.get("scope") == "return":
                verify = {**payload, "cue": cue, "current_focus": recent or near["visitor_question"],
                          "candidate": subject, "proposed_turns": ids}
                try:
                    verdict = guide._generate(_messages(_RETURN_CHECK, verify), _RETURN_SCHEMA, 32)
                    use = isinstance(verdict, dict) and verdict.get("allows_return") is True
                except (OSError, ValueError, KeyError, TypeError):
                    use = False
            if use:
                selected_ids = [near["turn"]] if local else list(dict.fromkeys(ids))
                items = [item for i in selected_ids for item in _aligned_items(grounded.get(i, []), subject, choices[i])]
                query = " ".join(dict.fromkeys([subject.strip(), *(t.strip() for t in terms)]))
                return replace(plan, subject=subject.strip(), search_query=query, continuity="same"), items
    if recent and len(recent) <= 100 and plan.continuity != "new" and not (proposed and proposed in compact(positive)):
        items = _aligned_items(grounded.get(near["turn"], []), recent, near)
        return replace(plan, subject=recent, search_query=f"{recent} {question}", continuity="same"), items
    return plan, []


class RevisionGuide(VisitorGuide):
    def ask(self, question, session=None, *, persona=None):
        if session and session.get("revision_focus_history"):
            name = guide_name(persona if persona is not None else session.get("persona"))
            if name != session.get("persona"):
                session.pop("revision_focus_history")
            else:
                _dialogue(session)
        return super().ask(question, session, persona=persona)

    def _respond(self, question, session, persona, plan):
        if plan.action != "lookup" or plan.reference_scope != "open" or plan.output_format or format_name(question):
            return super()._respond(question, session, persona, plan)
        from .recovery import answer_or_recover

        if plan.reference_turn:
            history = session.get("answer_history", [])
            if not 0 < plan.reference_turn <= len(history) or not history[plan.reference_turn - 1]:
                return _response([], ["그 답에는 확인한 자료가 없어요. 어느 답을 가리키셨나요?"], [], None, mode="clarify")
            previous = history[plan.reference_turn - 1]
        else:
            plan, previous = resolve_revision_focus(self, question, session, plan)
        remember_focus(session, question, plan.subject)
        scope = self._requested_scope(question, previous, plan)
        if scope.clarification:
            return _response([], [scope.clarification], [], None, mode="clarify")
        session["source_focus"] = scope.payload()
        hits = self._lookup(question, plan, scope, previous)
        packet, lookup, *_ = ground._packet(self, hits, question, plan, scope, None)
        candidates = [row.id for row in hits]
        try:
            items, missing = answer_or_recover(self, question, recent_turns(session), packet, lookup, persona,
                                               subject=plan.subject)
        except (OSError, ValueError, KeyError, TypeError):
            result = _response([], ["답을 만드는 중에 문제가 생겼어요. 잠시 뒤 다시 말씀해 주세요."],
                               candidates, None, mode="unavailable")
            result["diagnostic"] = "direct_generation_unavailable"
            return result
        items, missing = check_claims(question, items, missing)
        items, missing = guard_current_status(question, items, missing)
        result = _response(items, missing, candidates, None)
        result.update(search_query=plan.search_query, retrieval_subject=plan.subject, source_scope=scope.payload())
        return result
