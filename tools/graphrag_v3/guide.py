"""Experimental visitor dialogue on the existing evidence ledger."""
from collections import defaultdict
from dataclasses import asdict

from tools.graphrag_v2.evidence_guard import check_claims
from tools.graphrag_v2.exports import _ORDINAL, format_name, prepare_export
from tools.graphrag_v2.persona import guide_name
from tools.graphrag_v2.retrieval import ResearchGuide, _remember, _response, normalized
from tools.graphrag_v2.scope import SourceScope, compact, family
from tools.graphrag_v2.time_scope import guard_current_status
from tools.graphrag_v2.visitor_display import render_visit

from .ground import answer_from_passages
from .intent import plan_turn, recent_turns


class ConversationGuide(ResearchGuide):
    def ask(self, question, session=None, *, persona=None):
        session = {} if session is None else session
        name = guide_name(persona if persona is not None else session.get("persona"))
        if session.get("persona") and session["persona"] != name:
            for key in ("questions", "answer_history", "last_items", "source_focus", "dialogue_history"):
                session.pop(key, None)
        question = normalized(question)
        session["persona"] = name
        if not question:
            return {**_response([], ["어떤 이야기가 궁금하세요?"], [], None, mode="clarify"), "persona": name}

        try:
            if self.generator is None:
                raise ValueError("generation not configured")
            plan = plan_turn(self._generate, question, session, name)
        except (OSError, ValueError, TypeError, KeyError):
            result = _response([], ["지금 질문을 처리하지 못했어요. 잠시 뒤 다시 말씀해 주세요."], [], None, mode="unavailable")
            result["diagnostic"] = "turn_planner_unavailable"
        else:
            result = self._respond(question, session, name, plan)
            result["turn_plan"] = asdict(plan)
        result["persona"] = name
        result = render_visit(result)
        _remember(session, question, result["items"])
        session["dialogue_history"] = [*session.get("dialogue_history", [])[-9:], result["answer"]]
        return result

    def _respond(self, question, session, persona, plan):
        if plan.action in ("conversation", "clarify"):
            return {"mode": plan.action, "answer": plan.reply, "items": [], "unanswered": [], "candidates": []}
        fmt = format_name(question) or plan.output_format or None
        history = session.get("answer_history", [])
        previous = None
        if plan.reference_turn:
            if 0 < plan.reference_turn <= len(history):
                previous = history[plan.reference_turn - 1]
            if not previous:
                return _response([], ["그 답에는 확인한 자료가 없어요. 어느 답을 가리키셨나요?"], [], None, mode="clarify")
        if plan.action == "export":
            if not fmt:
                return _response([], ["어떤 형식으로 정리할까요?"], [], None, mode="clarify")
            if previous:
                # Source selection was already resolved in conversation. Project
                # rows and columns from that answer, preserving their own ordinals.
                request = _ORDINAL.sub("직전 답", question)
                items, missing, artifact = prepare_export(request, fmt, {"last_items": previous, "answer_history": [previous]})
            else:
                items, missing, artifact = prepare_export(question, fmt, session)
            if missing:
                return _response([], [missing], [], None, mode="clarify")
            return {**_response(items, [], [], fmt, mode="conversion"), **artifact}

        if previous is None:
            evidence_turns = [turn for turn in history if turn]
            if plan.reference_scope != "open" and len(evidence_turns) > 1:
                return _response([], ["어느 자료를 가리키셨나요? 제목이나 앞서 나눈 이야기를 짚어 주세요."], [], None, mode="clarify")
            previous = evidence_turns[-1] if evidence_turns else []
        scope = self._requested_scope(question, previous, plan)
        if scope.clarification:
            return _response([], [scope.clarification], [], None, mode="clarify")
        session["source_focus"] = scope.payload()
        ranges = None
        if plan.action == "recap":
            hits, ranges = self._recap_sources(session)
            hits = [row for row in hits if scope.allows(row)]
            if not hits:
                return _response([], ["어느 이야기를 다시 들려드릴까요? 앞에서 확인한 내용이 아직 없어요."], [], None, mode="clarify")
        else:
            hits = self._lookup(question, plan, scope, previous)
        ids = [row.id for row in hits]
        if hits:
            try:
                items, missing = answer_from_passages(self, question, plan, hits, persona,
                                                      recent_turns(session), scope, allowed_ranges=ranges)
            except (OSError, ValueError, TypeError, KeyError):
                result = _response([], ["답을 만드는 중에 문제가 생겼어요. 잠시 뒤 다시 말씀해 주세요."], ids, None, mode="unavailable")
                result["diagnostic"] = "grounding_unavailable"
                return result
        else:
            items, missing = [], []
        items, missing = check_claims(question, items, missing)
        items, missing = guard_current_status(question, items, missing)
        if not items and not missing:
            missing = ["찾아본 자료로는 그 부분까지 확인하기 어려워요."]
        result = _response(items, missing, ids, fmt)
        result["source_scope"] = scope.payload()
        if ranges is not None:
            result["reply_basis"] = "verified_prior_turns"
        else:
            result["search_query"] = plan.search_query
        return result

    def _requested_scope(self, question, previous, plan):
        if plan.reference_scope != "open":
            prior = [self.evidence[i] for item in previous for i in item.get("evidence_ids", ())
                     if i in self.evidence and (not plan.source_family or family(self.evidence[i]) == plan.source_family)]
            revisions = {row.revision_id for row in prior}
            if len(revisions) != 1:
                return SourceScope(clarification="어느 자료를 이어 볼까요? 제목을 알려 주세요.")
            page = None
            if plan.reference_scope == "previous_page":
                pages = {row.locator.get("pdf_page_number") for row in prior}
                if len(pages) != 1 or (None in pages and any(".pdf" in row.uri.lower() for row in prior)):
                    return SourceScope(clarification="어느 쪽을 이어 볼까요? 책이나 문서의 쪽수를 알려 주세요.")
                page = pages.pop()
            return SourceScope(revisions=tuple(revisions), pdf_page=page)
        # Resolve literal source titles against the ledger. Ordinary follow-ups use
        # the conversational subject and can bring in evidence from a new record.
        title = plan.source_title.strip("『』《》 ")
        if title and compact(title) in compact(question):
            matches = self.source_resolver.resolve(f"『{title}』", {})
            if matches.clarification:
                return matches
            return SourceScope((plan.source_family,) if plan.source_family else (), titles=matches.titles)
        explicit = self.source_resolver.resolve(question, {})
        if explicit.titles or ("『" in question or "《" in question) and explicit.clarification:
            return explicit
        return SourceScope((plan.source_family,)) if plan.source_family else SourceScope()

    def _lookup(self, question, plan, scope, previous):
        hits = self.search(question, rewrite=plan.search_query, scope=scope)
        query = f"{plan.subject} {plan.search_query} {question}"
        previous = previous if plan.continuity == "same" else []
        heritage = self.heritage.resolve(query, previous, scope)
        spatial = self.places.resolve(question, previous, allows=scope.allows)
        # Catalog relations can promote a few passages. They never replace the
        # semantic results or choose which question the visitor intended to ask.
        rows = [*heritage[:4], *spatial[:3], *hits]
        return list({row.id: row for row in rows}.values())[:16]

    def _recap_sources(self, session):
        ranges = defaultdict(list)
        for turn in session.get("answer_history", []):
            for item in turn:
                for q in item.get("quotes", ()):
                    row = self.evidence.get(q.get("id"))
                    if not row or row.revision_id != q.get("source_revision"):
                        continue
                    start, end = q["offset_in_evidence"]
                    if 0 <= start < end <= len(row.text) and row.text[start:end] == q["quote"]:
                        interval = (start, end)
                        if interval not in ranges[row.id]:
                            ranges[row.id].append(interval)
        return [self.evidence[i] for i in ranges], dict(ranges)
