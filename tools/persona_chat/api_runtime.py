"""GraphRAG with API text inference and no native generative-model owners."""
import copy

from .conversation import ConversationRouter, PersonaConversation
from .graph_plan import SourceAnswerPlanner
from .graph_persona import GraphPersonaEngine, GraphPersonaComposer, GraphPersonaVerifier


def _bounded(payload):
    result=copy.deepcopy(payload)
    result['history']=result.get('history',[])[-3:]
    result['dialogue']=[{k:turn[k] for k in ('user','assistant') if k in turn}
                        for turn in result.get('dialogue',[])[-3:]]
    return result


class APIPlanner(SourceAnswerPlanner):
    def plan(self,payload):
        return super().plan(_bounded(payload))


class APIVerifier(GraphPersonaVerifier):
    def inspect(self,payload):
        return super().inspect(_bounded(payload))


def build_api_only_engine(store,retriever,profiles,generator,*,request_coverage=True):
    topics=[t['label'] for t in sorted(store.topics(),key=lambda t:(-t['count'],t['label']))
            if t['label'] not in ('웹 자료','아산1리')]
    return GraphPersonaEngine(store,retriever,
        GraphPersonaComposer(None,generator=generator,direct_plan_delivery=True),
        APIVerifier(None,generator=generator),profiles,
        question_router=ConversationRouter(None,generator=generator,topics=topics),
        answer_planner=APIPlanner(None,generator=generator,request_coverage=request_coverage,
                                 conversational_voice=True,persona_reaction=True),
        conversation=PersonaConversation(None,generator=generator,topics=topics))
