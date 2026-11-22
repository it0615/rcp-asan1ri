"""Bounded server-only Responses API transport for source-grounded planning.

No corpus upload, tools, automatic retries, raw prompt logging or client keys.
The caller still applies canonical citation and local support verification.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request


_CALLS = ContextVar('openai_generation_calls', default=None)
MAX_REQUEST_BYTES = 128 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024


@contextmanager
def capture_calls():
    calls = []
    token = _CALLS.set(calls)
    try:
        yield calls
    finally:
        _CALLS.reset(token)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _transport(request, timeout):
    # A redirect must never forward the Authorization header to another origin.
    return urllib.request.build_opener(_NoRedirect()).open(request, timeout=timeout)


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate response field')
        out[key] = value
    return out


class ResponsesGenerator:
    def __init__(self, settings, *, transport=None):
        allowed = {'model', 'timeout_seconds', 'max_output_tokens', 'reasoning_effort'}
        if not isinstance(settings, dict) or set(settings) - allowed:
            raise ValueError('invalid OpenAI settings')
        self.model = settings.get('model', 'gpt-6-luna')
        self.timeout = settings.get('timeout_seconds', 60)
        self.max_output_tokens = settings.get('max_output_tokens', 2048)
        self.reasoning_effort = settings.get('reasoning_effort', 'none')
        if (not isinstance(self.model, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', self.model)
                or type(self.timeout) is not int or not 5 <= self.timeout <= 90
                or type(self.max_output_tokens) is not int or not 640 <= self.max_output_tokens <= 8192
                or self.reasoning_effort not in (None, 'none', 'low', 'medium', 'high')):
            raise ValueError('invalid OpenAI settings')
        self.transport = transport or _transport

    @property
    def available(self):
        return bool(os.environ.get('OPENAI_API_KEY', '').strip())

    def generate_json(self, messages, schema, max_tokens):
        if not self.available:
            raise ValueError('OpenAI generation unavailable')
        body = {'model': self.model, 'input': messages, 'store': False,
                'max_output_tokens': max(max_tokens, self.max_output_tokens),
                'text': {'format': {'type': 'json_schema', 'name': 'source_answer', 'strict': True, 'schema': schema}}}
        if self.reasoning_effort is not None:
            body['reasoning'] = {'effort': self.reasoning_effort}
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError('OpenAI context exceeds byte limit')
        request = urllib.request.Request('https://api.openai.com/v1/responses', data=data, method='POST',
                    headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY'].strip(), 'Content-Type': 'application/json'})
        receipt = {'provider': 'openai', 'requested_model': self.model, 'status': 'error'}
        calls = _CALLS.get()
        if calls is not None:
            calls.append(receipt)
        started = time.monotonic()
        try:
            with self.transport(request, self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError('oversized OpenAI response')
            result = json.loads(raw, object_pairs_hook=_unique)
            if not isinstance(result, dict):
                raise ValueError('invalid OpenAI response')
            for field in ('id', 'model'):
                if isinstance(result.get(field), str) and re.fullmatch(r'[A-Za-z0-9._:-]{1,160}', result[field]):
                    receipt['response_id' if field == 'id' else 'model'] = result[field]
            usage = result.get('usage', {})
            if isinstance(usage, dict):
                receipt['usage'] = {k: usage[k] for k in ('input_tokens', 'output_tokens', 'total_tokens') if type(usage.get(k)) is int and usage[k] >= 0}
            if result.get('status') != 'completed':
                receipt['status'] = 'incomplete'
                raise ValueError('incomplete OpenAI response')
            texts = []
            for item in result.get('output', []):
                if not isinstance(item, dict):
                    raise ValueError('invalid OpenAI response item')
                if item.get('type') != 'message':
                    continue
                for content in item.get('content', []):
                    if content.get('type') == 'refusal':
                        receipt['status'] = 'refused'
                        raise ValueError('OpenAI refused generation')
                    if content.get('type') == 'output_text':
                        if item.get('role') != 'assistant' or item.get('status') != 'completed':
                            raise ValueError('incomplete OpenAI message')
                        texts.append(content.get('text'))
            if len(texts) != 1 or not isinstance(texts[0], str):
                raise ValueError('missing OpenAI output')
            # Validate syntax here so the receipt also records malformed JSON.
            json.loads(texts[0], object_pairs_hook=_unique)
            receipt['status'] = 'completed'
            return texts[0], 'stop'
        except urllib.error.HTTPError as exc:
            receipt.update(status='http_error', http_status=exc.code)
            code=None
            try:
                error=json.loads(exc.read(8192)).get('error',{})
                candidate=error.get('code') if isinstance(error,dict) else None
                if candidate in ('invalid_api_key','insufficient_quota','credit_balance_exhausted','model_not_found','rate_limit_exceeded',
                                 'slow_down','server_is_overloaded','invalid_json_schema','invalid_value',
                                 'unsupported_value','account_deactivated','insufficient_permissions'):
                    code=candidate;receipt['error_code']=code
            except (OSError,ValueError,TypeError,AttributeError):
                pass
            logging.getLogger(__name__).warning('openai_http_failure status=%s code=%s',exc.code,code or 'unspecified')
            exc.close()
            raise ValueError('OpenAI request failed') from None
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            raise ValueError('OpenAI generation failed') from None
        finally:
            receipt['elapsed_seconds'] = round(time.monotonic() - started, 3)


def build_openai_engine(local_engine, generator):
    """Share retrieval and local checks, replacing only grounded fact generation."""
    from .graph_plan import SourceAnswerPlanner
    from .graph_persona import GraphPersonaEngine, GraphPersonaComposer

    class BoundedPlanner(SourceAnswerPlanner):
        def plan(self, payload):
            if not payload['records']:
                return {'facts': []}
            bounded = copy.deepcopy(payload)
            bounded['history'] = bounded.get('history', [])[-3:]
            bounded['dialogue'] = [{k: turn[k] for k in ('user', 'assistant') if k in turn}
                                   for turn in bounded.get('dialogue', [])[-3:]]
            return super().plan(bounded)

    if local_engine.question_router is None:
        raise ValueError('OpenAI generation requires local routing')
    conversation=None
    if local_engine.conversation is not None:
        from .conversation import PersonaConversation
        conversation=PersonaConversation(None,generator=generator,topics=local_engine.conversation.topics)
    return GraphPersonaEngine(local_engine.store, local_engine.retriever,
        GraphPersonaComposer(local_engine.composer.owner, direct_plan_delivery=True),
        local_engine.verifier, local_engine.profiles,
        question_router=local_engine.question_router,
        answer_planner=BoundedPlanner(None, generator=generator,
            request_coverage=getattr(local_engine.answer_planner, 'request_coverage', False),
            conversational_voice=getattr(local_engine.answer_planner,'conversational_voice',False),
            persona_reaction=getattr(local_engine.answer_planner,'persona_reaction',False)),
        conversation=conversation)
