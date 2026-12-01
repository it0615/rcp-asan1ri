"""Interactive private Aru/Daon chat using the v6 archive and 27B MTP."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import Request

from tools.graphrag_v5.__main__ import BASE
from tools.persona_chat.llama_cpp_generation import (
    LlamaCppGenerator,
    _loopback_transport,
)
from tools.persona_chat.public_semantic import MODEL_ALIAS, MODEL_SHA256
from .__main__ import open_guide

RUNTIME = BASE / "v6-live/runtime/llama-b12774/llama-server"
GENERATOR_MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Qwen3.8-27B-GGUF"
    / "snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-IQ4_XS.gguf"
)
GENERATOR_HASH = "4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38"
EMBEDDER = Path("/opt/homebrew/Cellar/llama.cpp/9140/bin/llama-server")
EMBEDDING_MODEL = (
    BASE.parent / "v31-hybrid-ab-20261129/models/Qwen3-Embedding-0.6B-Q8_0.gguf"
)


def _server_json(port, path):
    req = Request(f"http://127.0.0.1:{port}{path}")
    with _loopback_transport(req, 3) as conn:
        return json.load(conn)


def _endpoint(port, alias, model, build, *, owned=False):
    if _server_json(port, "/health").get("status") != "ok":
        raise ConnectionError(f"실험 서버가 아직 준비되지 않았습니다 ({port}).")
    props = _server_json(port, "/props")
    filename = str(props.get("model_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
    if (
        props.get("model_alias") != alias
        or filename != model.name
        or props.get("build_info") != build
    ):
        raise ValueError(
            f"실험 설정과 다른 서버입니다 (포트 {port}, 모델 {filename}, 빌드 {props.get('build_info')})."
        )
    if alias == "mtp":
        slots = _server_json(port, "/slots")
        if not slots or any(s.get("speculative") is not True for s in slots):
            raise ValueError(f"포트 {port}의 서버에 추측 디코딩 슬롯이 없습니다.")
        # Unused slots may still carry the default per-request params. An owned
        # process was explicitly launched with draft-mtp; a borrowed one must
        # advertise it on at least one slot that has handled a request.
        types = {
            t
            for s in slots
            for t in s.get("params", {}).get("speculative.types", "").split(",")
        }
        if "draft-mtp" not in types and not owned and types.issubset({"", "none"}):
            body = {
                "model": alias,
                "messages": [{"role": "user", "content": "한 글자로 답하세요."}],
                "temperature": 0,
                "max_tokens": 2,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            request = Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with _loopback_transport(request, 90) as result:
                result.read()
            slots = _server_json(port, "/slots")
            types = {
                t
                for s in slots
                for t in s.get("params", {}).get("speculative.types", "").split(",")
            }
        if "draft-mtp" not in types and not (owned and types.issubset({"", "none"})):
            raise ValueError(f"포트 {port}에서 내장 MTP 설정을 확인할 수 없습니다.")


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def _service(port, *, alias, model, digest, executable, flags, build):
    if port is not None:
        _endpoint(port, alias, model, build)
        yield port
        return
    if not executable.is_file():
        raise FileNotFoundError(f"실험용 실행 파일을 찾을 수 없습니다: {executable}")
    with model.open("rb") as src:
        if file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError(f"가중치 SHA-256가 실험 설정과 다릅니다: {model}")
    port = _free_port()
    cmd = [
        str(executable),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(model),
        "--alias",
        alias,
        "--no-webui",
        "--offline",
        *flags,
    ]
    with TemporaryDirectory(prefix="asan-v6-chat-") as folder:
        log = Path(folder) / "server.log"
        with log.open("wb") as out:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = log.read_text(errors="replace").splitlines()[-7:]
                    raise RuntimeError(
                        f"{alias} 실행 종료 ({proc.returncode})\n" + "\n".join(tail)
                    )
                try:
                    _endpoint(port, alias, model, build, owned=True)
                except OSError:
                    time.sleep(0.4)
                    continue
                break
            else:
                raise TimeoutError(f"{alias} 서버 준비 시간 초과 (포트 {port})")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _talk(guide, persona):
    session = {}
    last = {}
    print(
        f"안내자 {persona}입니다. 직전 답의 출처를 보려면 /근거, 대화를 마치려면 /종료를 입력하세요."
    )
    while True:
        try:
            line = input("질문 > ").strip()
        except EOFError:
            return
        if line in ("/종료", "/quit"):
            return
        if line == "/근거":
            quotes = [
                q for item in last.get("items", []) for q in item.get("quotes", [])
            ]
            for title, ident, quote in dict.fromkeys(
                (q["title"], q["id"], q["quote"]) for q in quotes
            ):
                print(f"[{title} · {ident}] {quote}")
            if not quotes:
                print("직전 답에 표시된 인용이 없습니다.")
        elif line:
            last = guide.ask(line, session, persona=persona)
            print(f"{persona} > {last['answer']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--persona", choices=("아루", "다온"), default="아루")
    p.add_argument("--model-port", type=int, help="기존 실험용 27B MTP의 루프백 포트")
    p.add_argument(
        "--embedding-port", type=int, help="기존 Qwen 임베딩 서버의 루프백 포트"
    )
    args = p.parse_args()
    if any(
        n is not None and not 1 <= n <= 65535
        for n in (args.model_port, args.embedding_port)
    ):
        p.error("포트는 1–65535 사이여야 합니다.")

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        with ExitStack() as resources:
            model_port = resources.enter_context(
                _service(
                    args.model_port,
                    alias="mtp",
                    model=GENERATOR_MODEL,
                    digest=GENERATOR_HASH,
                    executable=RUNTIME,
                    build="b12774-171527522",
                    flags=[
                        "--jinja",
                        "--reasoning",
                        "off",
                        "--ctx-size",
                        "16384",
                        "--parallel",
                        "1",
                        "--batch-size",
                        "1024",
                        "--ubatch-size",
                        "256",
                        "--n-gpu-layers",
                        "all",
                        "--cache-type-k",
                        "q8_0",
                        "--cache-type-v",
                        "q8_0",
                        "--flash-attn",
                        "on",
                        "--spec-type",
                        "draft-mtp",
                        "--spec-draft-n-max",
                        "2",
                        "--spec-draft-type-k",
                        "q8_0",
                        "--spec-draft-type-v",
                        "q8_0",
                        "--no-cache-prompt",
                        "--cache-ram",
                        "0",
                        "--metrics",
                    ],
                )
            )
            embed_port = resources.enter_context(
                _service(
                    args.embedding_port,
                    alias=MODEL_ALIAS,
                    model=EMBEDDING_MODEL,
                    digest=MODEL_SHA256,
                    executable=EMBEDDER,
                    build="b9140-1e4579fbb",
                    flags=[
                        "--embeddings",
                        "--pooling",
                        "last",
                        "--ctx-size",
                        "8192",
                        "--parallel",
                        "1",
                        "--batch-size",
                        "8192",
                        "--ubatch-size",
                        "1024",
                        "--n-gpu-layers",
                        "99",
                    ],
                )
            )
            model = LlamaCppGenerator(
                {"model": "mtp", "port": model_port, "timeout_seconds": 90},
                transport=lambda r, t: _loopback_transport(
                    r, 360 if r.get_method() == "POST" else t
                ),
            )
            print(f"실험 연결: 생성 {model_port}, 임베딩 {embed_port}")
            _talk(resources.enter_context(open_guide(model, embed_port)), args.persona)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
