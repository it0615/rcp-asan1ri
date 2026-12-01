"""Adapt only the retrieval invocation and source serialization of the frozen chat."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from tools.asan_ontology import chat as frozen
from tools.asan_ontology.build import DEFAULT
from tools.graphrag_v6.chat import GENERATOR_HASH, _server_json, _endpoint
from tools.persona_chat.llama_cpp_generation import (
    LlamaCppGenerator,
    _loopback_transport,
)
from tools.persona_chat.openai_generation import MAX_RESPONSE_BYTES
from . import SEARCH_SHA256


DEFAULT_TRACES = DEFAULT.parent / "eval/followup-replay/model-requests"
RUN = ContextVar("asan_followup_turn")
STAGE = ContextVar("asan_followup_stage")
COMMON = ("kind", "role", "speaker", "source", "title", "use")
FIELDS = ("ref", "text", "kind", "role", "speaker", "source", "title", "label", "use")
GROUP_NOTE = """sources 배열은 원래 순서대로 필드가 같은 연속 구절을 묶었어요.
각 묶음의 metadata에 있는 kind, role, speaker, source, title, use는 그 안의 모든 spans에 적용됩니다.
각 span의 ref는 전체 자료의 고유 번호이고 text와 label(시점·판독 상태)은 해당 ref에만 적용돼요.
인용에는 span의 ref와 그 text 안의 연속된 원문을 쓰세요. 묶음 경계나 다른 ref의 발화를 합치지 마세요."""


def wire(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def hash_json(value):
    return sha256(wire(value)).hexdigest()


def private_bytes(folder, name, data):
    if folder is None:
        return
    path = folder / name
    fd = os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(data)


def group_sources(sources):
    groups = []
    for row in sources:
        if set(row) != set(FIELDS):
            raise ValueError(
                "Unexpected source metadata; preserve new fields before grouping"
            )
        metadata = {k: row[k] for k in COMMON}
        if not groups or groups[-1]["metadata"] != metadata:
            groups.append({"metadata": metadata, "spans": []})
        groups[-1]["spans"].append({k: row[k] for k in ("ref", "text", "label")})
    return groups


def flatten(groups):
    flat = []
    for group in groups:
        for span in group["spans"]:
            combined = {**group["metadata"], **span}
            flat.append({k: combined[k] for k in FIELDS})
    return flat


class OriginalQuestionSearch:
    """The base chat's positional argument is the resolver output; preserve the visitor wording separately."""

    def __init__(self, retriever):
        self.engine = retriever

    @property
    def db(self):
        return self.engine.db

    def resolve(self, *args):
        return self.engine.resolve(*args)

    def writer_packet(self, rows):
        final, metadata = self.engine.writer_packet(rows)
        RUN.get()["packet_intervals"] = [
            {
                "id": r["evidence_id"],
                "source_id": r["source_id"],
                "source_revision": r["revision_id"],
                "role": r["role"],
                "start": r["start"],
                "end": r["end"],
            }
            for r in final
        ]
        return final, metadata

    def search(self, resolved, **options):
        turn = RUN.get()
        request = {
            "original_question": turn["question"].strip(),
            "resolved_query": resolved,
            **options,
        }
        data = wire(request)
        private_bytes(turn["directory"], "retrieval-request.json", data)
        start = monotonic()
        rows, trace = self.engine.search_resolved(
            request["original_question"], resolved, **options
        )
        trace["candidate_retrieval_request_sha256"] = sha256(data).hexdigest()
        trace["candidate_seed_search_seconds"] = monotonic() - start
        return rows, trace


class GroupedGenerator:
    def __init__(self, backend):
        self.backend = backend

    def generate_json(self, messages, schema, max_tokens):
        if schema is frozen._DRAFT:
            stage = "writer"
            data = json.loads(messages[1]["content"])
            original = data["sources"]
            groups = group_sources(original)
            flat = flatten(groups)
            if wire(flat) != wire(original):
                raise ValueError(
                    "Source grouping changed a field, ref, timestamp or visible excerpt"
                )
            RUN.get()["grouping"] = {
                "rows": len(flat),
                "groups": len(groups),
                "flat_sha256": hash_json(flat),
                "grouped_sha256": hash_json(groups),
                "flat_bytes": len(wire(flat)),
                "grouped_bytes": len(wire(groups)),
            }
            # Metadata is a named object; the instruction states exactly how to inherit its keys.
            data["sources"] = groups
            messages = [
                {
                    "role": "system",
                    "content": messages[0]["content"] + "\n" + GROUP_NOTE,
                },
                {"role": "user", "content": wire(data).decode()},
            ]
        elif schema is frozen._PLAN:
            stage = "resolver"
        else:
            raise ValueError("Unrecognized frozen model stage")
        token = STAGE.set(stage)
        try:
            return self.backend.generate_json(messages, schema, max_tokens)
        finally:
            STAGE.reset(token)


class WireCapture:
    """Record the bytes sent to and received from the selected loopback model."""

    def __init__(self, identity, transport=_loopback_transport):
        self.identity = identity
        self.transport = transport

    @contextmanager
    def __call__(self, request, timeout):
        turn = RUN.get()
        stage = STAGE.get()
        folder = turn["directory"] / stage if turn["directory"] is not None else None
        if folder is not None:
            folder.mkdir(mode=0o700)
        body = json.loads(request.data)
        private_bytes(folder, "request.json", request.data)
        params = {
            k: v
            for k, v in body.items()
            if k not in {"messages", "response_format", "model"}
        }
        stats = {
            "stage": stage,
            "utc": datetime.now(timezone.utc).isoformat(),
            "request_sha256": sha256(request.data).hexdigest(),
            "messages_sha256": hash_json(body["messages"]),
            "response_format_sha256": hash_json(body["response_format"]),
            "sampler_options_sha256": hash_json(params),
            "seed": body["seed"],
            "model": body["model"],
            "model_identity_sha256": hash_json(self.identity),
            "request_bytes": len(request.data),
        }
        start = monotonic()
        try:
            with self.transport(
                request, 600 if request.get_method() == "POST" else timeout
            ) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Oversized local completion")
            private_bytes(folder, "response.json", raw)
            stats["response_sha256"] = sha256(raw).hexdigest()
            result = json.loads(raw)
            stats["usage"] = result.get("usage")
            stats["timings"] = result.get("timings")
            stats["finish_reasons"] = [
                choice.get("finish_reason") for choice in result.get("choices", [])
            ]
            yield BytesIO(raw)
        except Exception as exc:
            stats["transport_or_response_error"] = type(exc).__name__
            raise
        finally:
            stats["wall_seconds"] = monotonic() - start
            private_bytes(folder, "metrics.json", wire(stats))
            turn["calls"].append(stats)


class FollowupChat(frozen.ArchiveChat):
    def __init__(self, retriever, generator, directory, identity):
        super().__init__(OriginalQuestionSearch(retriever), GroupedGenerator(generator))
        self.directory = Path(directory) if directory is not None else None
        if self.directory is not None:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.identity = identity

    def ask(self, question, session=None, *, persona=None, graph=True):
        ident = uuid4().hex
        folder = self.directory / ident if self.directory is not None else None
        if folder is not None:
            folder.mkdir(mode=0o700)
        turn = {"question": question, "directory": folder, "calls": []}
        token = RUN.set(turn)
        try:
            result = super().ask(question, session, persona=persona, graph=graph)
            summary = {
                "id": ident,
                "model_identity_sha256": hash_json(self.identity),
                "generator_calls": turn["calls"],
                "source_grouping": turn.get("grouping"),
                "raw_trace_saved": folder is not None,
            }
            result["retrieval_trace"]["followup_run"] = summary
            result["retrieval_trace"]["candidate_sha256"] = self.identity[
                "search_code_sha256"
            ]
            result["retrieval_trace"]["packet_intervals"] = turn.get(
                "packet_intervals", []
            )
            private_bytes(folder, "model-identity.json", wire(self.identity))
            private_bytes(folder, "outcome.json", wire(result))
            return result
        finally:
            RUN.reset(token)


@contextmanager
def open_followup(model_port, embedding_port, graph_path=None, trace_dir=None):
    from .search import FollowupRetriever

    _endpoint(model_port, "mtp", frozen.GENERATOR_MODEL, "b12774-171527522")
    _endpoint(
        embedding_port, frozen.MODEL_ALIAS, frozen.EMBEDDING_MODEL, "b9140-1e4579fbb"
    )
    props = _server_json(model_port, "/props")
    stored_search = Path(__file__).with_name("search.py").read_bytes()
    if sha256(stored_search).hexdigest() != SEARCH_SHA256:
        raise ValueError(
            "Packaged follow-up retrieval changed after the development seal"
        )
    identity = {
        "model_alias": props["model_alias"],
        "model_file": str(props["model_path"]).replace("\\", "/").split("/")[-1],
        "expected_model_sha256": GENERATOR_HASH,
        "llama_build": props["build_info"],
        "model_port": model_port,
        "chat_template_sha256": hash_json(props.get("chat_template")),
        "embedding_port": embedding_port,
        "embedding_model": frozen.MODEL_ALIAS,
        "mtp_verified": True,
        "search_code_sha256": SEARCH_SHA256,
    }
    model = LlamaCppGenerator(
        {"model": "mtp", "port": model_port, "timeout_seconds": 90},
        transport=WireCapture(identity),
    )
    with FollowupRetriever(
        graph_path=graph_path, embedding_port=embedding_port
    ) as engine:
        yield FollowupChat(engine, model, trace_dir, identity)
