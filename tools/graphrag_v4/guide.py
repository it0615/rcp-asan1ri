"""Local visitor candidate. Resolve the search context, then answer the visitor directly."""
from tools.graphrag_v2.evidence_guard import check_claims
from tools.graphrag_v2.exports import format_name
from tools.graphrag_v2.retrieval import _response
from tools.graphrag_v2.time_scope import guard_current_status
from tools.graphrag_v2.scope import SourceScope
from tools.graphrag_v2.oral import coordinates
from tools.graphrag_v3 import ground
from tools.graphrag_v3.guide import ConversationGuide
from tools.graphrag_v3.intent import recent_turns

from .refined import answer_refined
from .focus import resolve_focus


class VisitorGuide(ConversationGuide):
    def _respond(self, question, session, persona, plan):
        # Document-bound turns and artifacts already have a defined source or
        # output contract. Their existing projection and range checks still apply.
        if plan.action != "lookup" or plan.reference_scope != "open" or plan.output_format or format_name(question):
            return super()._respond(question, session, persona, plan)

        history = session.get("answer_history", [])
        previous = next((turn for turn in reversed(history) if turn), [])
        if plan.reference_turn:
            if not 0 < plan.reference_turn <= len(history) or not history[plan.reference_turn - 1]:
                return _response([], ["그 답에는 확인한 자료가 없어요. 어느 답을 가리키셨나요?"], [], None, mode="clarify")
            previous = history[plan.reference_turn - 1]
        plan, selected = resolve_focus(self, question, session, plan)
        if selected:
            previous = selected
        scope = self._requested_scope(question, previous, plan)
        if scope.clarification:
            return _response([], [scope.clarification], [], None, mode="clarify")
        session["source_focus"] = scope.payload()
        hits = self._lookup(question, plan, scope, previous)
        packet, lookup, *_ = ground._packet(self, hits, question, plan, scope, None)
        candidates = [row.id for row in hits]
        try:
            items, missing = answer_refined(self, question, recent_turns(session), packet, lookup, persona)
        except (OSError, ValueError, KeyError, TypeError):
            result = _response([], ["답을 만드는 중에 문제가 생겼어요. 잠시 뒤 다시 말씀해 주세요."], candidates,
                               None, mode="unavailable")
            result["diagnostic"] = "direct_generation_unavailable"
            return result
        items, missing = check_claims(question, items, missing)
        items, missing = guard_current_status(question, items, missing)
        result = _response(items, missing, candidates, None)
        result["search_query"] = plan.search_query
        result["retrieval_subject"] = plan.subject
        result["source_scope"] = scope.payload()
        return result


    def _requested_scope(self, question, previous, plan):
        scope = super()._requested_scope(question, previous, plan)
        if plan.continuity != "same" or scope.revisions or scope.titles or scope.clarification or not scope.families:
            return scope
        prior_ids = {ident for item in previous for ident in item.get("evidence_ids", ())}
        # An inferred change of medium must not make the speaker of an ongoing
        # interview unreachable. A source the visitor actually specified wins.
        if prior_ids and all(i in self.evidence and self.evidence[i].kind == "audio" for i in prior_ids):
            explicit = self.source_resolver.resolve(question, {})
            if "oral" not in scope.families and not explicit.families:
                return SourceScope()
        return scope

    def _lookup(self, question, plan, scope, previous):
        ranked = super()._lookup(question, plan, scope, previous)
        if not self.use_graph:
            return ranked
        # A short utterance may finish its thought in the very next recorded
        # turn. Keep all original search hits and a bounded set of such neighbors.
        prior_ids = dict.fromkeys(i for item in previous for i in item.get("evidence_ids", ()))
        carry = [self.evidence[i] for i in prior_ids if i in self.evidence
                 and self.evidence[i].kind == "audio" and scope.allows(self.evidence[i])] if plan.continuity == "same" else []
        seeds = list({row.id:row for row in [*carry[:3], *ranked]}.values())
        related = {}
        for row in seeds[:10]:
            pos = coordinates(row)
            if not pos or row.role != "resident":
                continue
            nearby = []
            for neighbor_id, relation in self.graph.get(row.id, ()):
                if relation not in ("next_turn", "previous_turn"):
                    continue
                neighbor = self.evidence.get(neighbor_id)
                if not neighbor or neighbor.revision_id != row.revision_id or neighbor.role != row.role:
                    continue
                other = coordinates(neighbor)
                if not other or other["speaker_id"] != pos["speaker_id"] or other["sample_rate"] != pos["sample_rate"]:
                    continue
                gap = max(0, pos["start_sample"] - other["end_sample"], other["start_sample"] - pos["end_sample"])
                if (gap <= 12 * pos["sample_rate"] and scope.allows(neighbor) and neighbor.text
                        and neighbor.status in {"reviewed","reviewed_ready","human_reviewed"}):
                    nearby.append((gap, relation, neighbor.id, neighbor))
            directions = set()
            for _, relation, _, neighbor in sorted(nearby):
                if relation not in directions:
                    related.setdefault(neighbor.id, neighbor)
                    directions.add(relation)
        return list({r.id:r for r in [*seeds, *list(related.values())[:14]]}.values())
