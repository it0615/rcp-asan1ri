"""Start the localhost archive, reusing active model servers or loading the pinned Mac weights."""
import argparse
from contextlib import ExitStack
from functools import partial
import signal
import socket
import subprocess
import sys

import uvicorn

from tools.graphrag_v6.chat import (
    EMBEDDER, EMBEDDING_MODEL, GENERATOR_HASH, GENERATOR_MODEL, RUNTIME, _service,
)
from tools.persona_chat.public_semantic import MODEL_ALIAS, MODEL_SHA256
from .build import DEFAULT
from .chat import EMBEDDING_PORT, MODEL_PORT, open_chat
from .serve import create_app


def _running(requested, preferred):
    if requested is not None:
        return requested
    try:
        with socket.create_connection(("127.0.0.1", preferred), timeout=.5):
            return preferred
    except OSError:
        return None


def _start_vector_store():
    if _running(None, 19976) is None:
        provisioner = DEFAULT.parent / "runtime/start_qdrant.py"
        subprocess.run([sys.executable, str(provisioner)], check=True)


def main():
    parser = argparse.ArgumentParser(
        description="아루·다온 서버를 엽니다. 기본 포트의 모델을 재사용하고, 없으면 로컬 가중치를 로드합니다.",
        epilog="예: python -m tools.asan_ontology.launch --model-port 19831 (기존 RTX 터널 사용)")
    parser.add_argument("--model-port", type=int, help="가동 중인 27B MTP 루프백 포트 (기본 탐색 19973)")
    parser.add_argument("--embedding-port", type=int, help="가동 중인 Qwen3 임베딩 루프백 포트 (기본 탐색 19974)")
    parser.add_argument("--port", type=int, default=8000, help="로컬 대화 화면과 API 포트 (기본 8000)")
    args = parser.parse_args()
    if any(p is not None and not 1 <= p <= 65535 for p in (args.model_port, args.embedding_port, args.port)):
        parser.error("포트는 1–65535 사이여야 합니다.")

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    # Also unwind a just-started child when interrupted during weight loading.
    with ExitStack() as services:
        for sig in (signal.SIGTERM, signal.SIGHUP):
            original = signal.signal(sig, interrupt)
            services.callback(signal.signal, sig, original)
        _start_vector_store()
        local = _running(args.model_port, MODEL_PORT)
        model = services.enter_context(_service(
            local, alias="mtp", model=GENERATOR_MODEL, digest=GENERATOR_HASH, executable=RUNTIME,
            build="b12774-171527522", flags=[
                "--jinja", "--reasoning", "off", "--ctx-size", "16384", "--parallel", "1",
                "--batch-size", "1024", "--ubatch-size", "256", "--n-gpu-layers", "all",
                "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on",
                "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
                "--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0",
                "--no-cache-prompt", "--cache-ram", "0", "--metrics",
            ]))
        embed = services.enter_context(_service(
            _running(args.embedding_port, EMBEDDING_PORT), alias=MODEL_ALIAS, model=EMBEDDING_MODEL,
            digest=MODEL_SHA256, executable=EMBEDDER, build="b9140-1e4579fbb",
            flags=["--embeddings", "--pooling", "last", "--ctx-size", "8192", "--parallel", "1",
                   "--batch-size", "8192", "--ubatch-size", "1024", "--n-gpu-layers", "99"]))
        print(f"로컬 대화 http://127.0.0.1:{args.port} · 생성 {model} · 임베딩 {embed}", flush=True)
        uvicorn.run(create_app(partial(open_chat, model, embed)), host="127.0.0.1",
                    port=args.port, access_log=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
