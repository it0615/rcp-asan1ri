"""Schema-constrained generation on a local llama-server process."""

from contextvars import ContextVar
import http.client
import json
import re
from threading import Event
import urllib.error
import urllib.request

from .openai_generation import MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, _NoRedirect, _unique

READINESS_TIMEOUT_SECONDS = 1
MAX_READINESS_RESPONSE_BYTES = 16 * 1024
REQUEST_DISCONNECTED: ContextVar[Event | None] = ContextVar('public_guide_request_disconnected', default=None)


class RequestDisconnected(Exception):
    """The public chat client disconnected before the next generation call."""


def _loopback_transport(request, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(request, timeout=timeout)


class LlamaCppGenerator:
    def __init__(self, settings, *, transport=None):
        if not isinstance(settings, dict) or set(settings) - {'port', 'model', 'timeout_seconds'}:
            raise ValueError('invalid llama.cpp settings')
        self.port = settings.get('port')
        self.model = settings.get('model')
        self.timeout = settings.get('timeout_seconds', 45)
        if (type(self.port) is not int or not 1 <= self.port <= 65535
                or not isinstance(self.model, str)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', self.model)
                or type(self.timeout) is not int or not 5 <= self.timeout <= 90):
            raise ValueError('invalid llama.cpp settings')
        self.transport = transport or _loopback_transport

    def _readiness_document(self, path):
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', method='GET')
        with self.transport(request, READINESS_TIMEOUT_SECONDS) as response:
            raw = response.read(MAX_READINESS_RESPONSE_BYTES + 1)
        if len(raw) > MAX_READINESS_RESPONSE_BYTES:
            raise ValueError('oversized readiness response')
        return json.loads(raw, object_pairs_hook=_unique)

    def backend_ready(self):
        """Check the running model without using a generation slot."""
        try:
            health = self._readiness_document('/health')
            if not isinstance(health, dict) or health.get('status') != 'ok':
                return False
            models = self._readiness_document('/v1/models')
        except urllib.error.HTTPError as exc:
            exc.close()
            return False
        except (OSError, ValueError, http.client.HTTPException, RecursionError):
            return False
        if not isinstance(models, dict) or models.get('object') != 'list':
            return False
        data = models.get('data')
        return (isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict)
                and data[0].get('id') == self.model and isinstance(data[0].get('meta'), dict))

    def generate_json(self, messages, schema, max_tokens):
        body = {
            'model': self.model, 'messages': messages, 'max_tokens': max_tokens,
            'temperature': 0, 'seed': 0, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False},
            'response_format': {'type': 'json_schema',
                                'json_schema': {'name': 'guide_response', 'schema': schema}},
        }
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > MAX_REQUEST_BYTES:
            raise ValueError('llama.cpp context exceeds byte limit')
        request = urllib.request.Request(
            f'http://127.0.0.1:{self.port}/v1/chat/completions', data=data,
            headers={'Content-Type': 'application/json'}, method='POST')
        disconnected = REQUEST_DISCONNECTED.get()
        if disconnected is not None and disconnected.is_set():
            raise RequestDisconnected()
        try:
            with self.transport(request, self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError('oversized completion')
            result = json.loads(raw, object_pairs_hook=_unique)
            if result['model'] != self.model or len(result['choices']) != 1:
                raise ValueError('unexpected completion')
            choice = result['choices'][0]
            message = choice['message']
            content = message['content']
            if (choice['finish_reason'] != 'stop' or message['role'] != 'assistant'
                    or message.get('tool_calls') or message.get('reasoning_content')
                    or not isinstance(content, str)):
                raise ValueError('invalid completion')
            json.loads(content, object_pairs_hook=_unique)
            return content, 'stop'
        except urllib.error.HTTPError as exc:
            exc.close()
            raise ValueError('llama.cpp generation failed') from None
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise ValueError('llama.cpp generation failed') from None

    def warmup(self):
        schema = {'type': 'object', 'properties': {'ready': {'type': 'boolean'}},
                  'required': ['ready'], 'additionalProperties': False}
        result, _ = self.generate_json(
            [{'role': 'user', 'content': 'Return readiness as {"ready": true}.'}], schema, 32)
        parsed = json.loads(result)
        if parsed != {'ready': True} or type(parsed['ready']) is not bool:
            raise ValueError('invalid llama.cpp readiness')
