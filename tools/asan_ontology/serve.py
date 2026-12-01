"""Serve the private Aru/Daon archive chat on IPv4 loopback."""
import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache, partial
from hashlib import file_digest
from html import escape
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
import uvicorn

from .chat import ArchiveChat, MAX_QUESTION, _LABELS, _source_label, guide_name, open_chat, runtime_arguments
from .archive_ui import archive_router
from .archive_path import archive_path


_PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>아산1리 기록 대화</title><style>
:root{color-scheme:light;--ink:#232f2a;--green:#294e40;--line:#c9cfc5;background:#f4f3ec;color:var(--ink)}
*{box-sizing:border-box}body{margin:0;font:16px/1.65 system-ui,sans-serif}main{max-width:800px;margin:auto;padding:36px 22px 24px}
h1{font:700 clamp(32px,6vw,53px)/1.25 Georgia,"AppleMyungjo",serif;letter-spacing:-.065em;margin:0 0 18px}
header{border-bottom:1px solid var(--line);padding-bottom:20px}.controls,form{display:flex;gap:8px;align-items:center}
button,select,textarea{font:inherit;color:inherit}button,select{padding:5px 13px;background:transparent;border:1px solid var(--line);border-radius:7px}
button{cursor:pointer}button:disabled,select:disabled{opacity:.55;cursor:wait}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #729a87}
.lead{margin:10px 0 0;color:#47594c;font-size:.92rem}#thread{min-height:25vh}article{padding:20px 0;border-bottom:1px solid var(--line)}
article p{margin:1px 0 12px;white-space:pre-wrap;overflow-wrap:anywhere}article .who{font-weight:700;font-size:.85rem;color:var(--green);margin:0}
details{margin:.6em 0;color:#364a3c;font-size:.92rem}summary{cursor:pointer}blockquote{margin:8px 0;padding:7px 12px;border-left:3px solid #8ca896;color:var(--ink)}
small{display:block;color:#516354}pre{white-space:pre-wrap;max-height:20rem;overflow:auto;word-break:break-all}
form{align-items:stretch;margin-top:20px}textarea{resize:vertical;min-height:66px;flex:1;min-width:0;padding:10px;border:1px solid var(--line);border-radius:7px;background:#fff}
form button{background:var(--green);color:white;border:none}#status{font-size:.9rem;color:#47594c;min-height:1.5em}
</style><main><header><h1>아산1리 기록 대화</h1>
<div class="controls"><label for="persona">안내자</label><select id="persona"><option>아루</option><option>다온</option></select>
<button type="button" id="reset">새 대화</button><a href="/archive">전체 자료</a></div><p class="lead" id="intro"></p></header>
<section id="thread" aria-label="대화"></section>
<form id="form"><textarea id="q" maxlength="1200" aria-label="질문" placeholder="궁금한 내용을 적어 주세요." required></textarea>
<button id="send">질문 보내기</button></form><p aria-live="polite" id="status"></p></main>
<script>
const el=id=>document.getElementById(id), person=el('persona'), q=el('q'), form=el('form');
const sessions=new Map(), turns=new Map();
function node(tag,txt,cls){const n=document.createElement(tag);if(txt!==undefined)n.textContent=txt;if(cls)n.className=cls;return n}
function paint(){const t=el('thread');t.replaceChildren();
el('intro').textContent=person.value==='아루'?'가상 안내자 아루와 옛 장소와 마을의 변화를 살펴보세요.':'가상 안내자 다온과 이웃들의 구술 기록을 읽어 보세요.';
for(const [prompt,r] of turns.get(person.value)||[]){const a=node('article');
a.append(node('p','나','who'),node('p',prompt),node('p',r.persona,'who'),node('p',r.answer));
for(const item of r.items){const d=node('details');d.append(node('summary','원문 근거 · '+item.evidence_ids.length));
for(const c of item.quotes){const b=node('blockquote',c.quote);b.append(node('small',c.title+' · '+c.label),
node('small',c.id+' · 문자 '+c.offset_in_evidence.join('–')));const link=node('a','출처 열기');link.href=c.source_url;
link.target='_blank';link.rel='noopener';b.append(link);d.append(b)}a.append(d)}
const d=node('details');d.append(node('summary','검색 과정'),node('pre',JSON.stringify(r.retrieval_trace,null,2)));a.append(d);t.append(a)}}
person.onchange=()=>{el('status').textContent='';paint()};el('reset').onclick=()=>{
turns.delete(person.value);sessions.delete(person.value);el('status').textContent='';paint();q.focus()};
q.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();form.requestSubmit()}};
form.onsubmit=async e=>{e.preventDefault();const question=q.value.trim(),persona=person.value;if(!question||el('send').disabled)return;
for(const id of ['send','reset','persona'])el(id).disabled=true;
el('status').textContent='기록을 찾고 인용을 확인하고 있어요…';
try{const resp=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({question,persona,session_id:sessions.get(persona)})});const r=await resp.json();
if(!resp.ok)throw Error(typeof r.detail==='string'?r.detail:'로컬 서버가 응답하지 않았어요.');
sessions.set(persona,r.session_id);const list=turns.get(persona)||[];list.push([question,r]);turns.set(persona,list);
q.value='';paint();el('status').textContent=''}catch(err){el('status').textContent=err.message}
finally{for(const id of ['send','reset','persona'])el(id).disabled=false;q.focus()}};paint();
</script></html>"""


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    persona: str | None = Field(default=None, max_length=30)
    session_id: str | None = Field(default=None, min_length=1, max_length=80)
    graph: StrictBool = True


class Conversations:
    """All accesses run on the single worker that owns the SQLite connections."""
    def __init__(self, chat: ArchiveChat):
        self.chat = chat
        self.sessions = OrderedDict()

    def ask(self, turn):
        key = turn.session_id
        if key and key not in self.sessions:
            raise HTTPException(404, "대화 세션이 만료되었어요. 새 대화로 시작해 주세요.")
        state = self.sessions[key] if key else {}
        try:
            name = guide_name(turn.persona or state.get("persona"))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if key and state.get("persona") != name:
            raise HTTPException(409, "다른 안내자와 대화하려면 새 세션을 사용해 주세요.")
        result = self.chat.ask(turn.question, state, persona=name, graph=turn.graph)
        if result["mode"] == "unavailable":
            raise HTTPException(503, result["answer"])
        key = key or token_urlsafe(20)
        self.sessions[key] = state
        self.sessions.move_to_end(key)
        if len(self.sessions) > 128:
            self.sessions.popitem(last=False)
        return {**result, "session_id": key}

    def source(self, evidence_id, start, end):
        if not evidence_id or len(evidence_id) > 300 or not 0 < end - start <= 280:
            raise HTTPException(404, "인용 구간을 찾을 수 없어요.")
        try:
            row = self.chat.retriever.resolve(evidence_id, start, end)
        except ValueError as exc:
            raise HTTPException(404, "인용 구간을 찾을 수 없어요.") from exc
        if row["citation_status"] not in _LABELS:
            raise HTTPException(404, "인용 가능한 기록이 아니에요.")
        # Only revision-file relations from the audited ontology can name a local file.
        files = self.chat.retriever.db.execute("""
            SELECT f.relation, raw.path, raw.actual_sha256 FROM revision_file f
            JOIN raw_file raw ON f.path=raw.path
            WHERE f.revision_id=? AND raw.availability='verified'
              AND f.relation IN ('original','original_or_identical_copy','original_path','accessioned_file',
                                 'raw_snapshot','text_snapshot','catalog_projection','wav_path')
            ORDER BY CASE f.relation WHEN 'original' THEN 0 WHEN 'accessioned_file' THEN 1
                     WHEN 'text_snapshot' THEN 2 WHEN 'raw_snapshot' THEN 3 ELSE 4 END, raw.path
            """, (row["revision_id"],))
        for relation, name, expected in files:
            path = archive_path(name)
            if _verified_file(path, expected):
                return row, path, relation
        return row, None, ""


@lru_cache(maxsize=256)
def _digest(path, identity):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


_TYPES = {".m4a": "audio/mp4", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".pdf": "application/pdf",
          ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".txt": "text/plain",
          ".md": "text/plain", ".html": "text/plain", ".json": "text/plain"}


def _verified_file(path, expected):
    if path.is_absolute():
        try:
            stat = path.stat()
            return _digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)) == expected
        except OSError:
            pass
    return False


def _download(path):
    media = _TYPES.get(path.suffix.lower())
    return FileResponse(path, media_type=media or "application/octet-stream", filename=path.name,
                        content_disposition_type="inline" if media else "attachment",
                        headers={"X-Content-Type-Options": "nosniff"})


def _source_page(row, path, relation):
    title = escape(row.get("title") or row["source_id"])
    text = escape(row["text"])
    label = escape(_source_label(row))
    start, end = row["start"], row["end"]
    reference = escape(row["evidence_id"])
    revision = escape(row["revision_id"])
    source_id = escape(row["source_id"])
    speaker = f" · 화자 표지 {escape(str(row['speaker']))}" if row.get("speaker") else ""
    role = escape({"resident": "주민", "document": "문서", "media": "사진", "survey_instrument": "조사 양식",
                   "editor": "편집자"}.get(row["role"], row["role"]))
    detail = "현재 인벤토리에서 확인 가능한 로컬 원본 파일이 없어요."
    if path is not None:
        href = "/sources/original?" + urlencode({"evidence_id": row["evidence_id"], "start": start, "end": end})
        media = _TYPES.get(path.suffix.lower(), "")
        loc = row["locator"]
        embedded = ""
        if media.startswith("audio/") and loc.get("sample_rate") and "start_sample" in loc and "end_sample" in loc:
            href += "#t=" + ",".join(f"{loc[k]/loc['sample_rate']:.3f}" for k in ("start_sample", "end_sample"))
            embedded = f'<audio controls preload="metadata" src="{escape(href)}"></audio>'
        if media == "application/pdf" and str(loc.get("page", "")).isdigit():
            href += f"#page={int(loc['page'])}"
        if media.startswith("image/"):
            embedded = f'<img alt="인용 자료의 원본 이미지" src="{escape(href)}">'
        file_label = {"text_snapshot": "수집한 웹 본문", "raw_snapshot": "수집한 웹 원문",
                      "catalog_projection": "보존된 목록 데이터"}.get(relation, "확인된 원본 파일")
        detail = f'{embedded}<p><a href="{escape(href)}">{file_label} 열기</a></p>'
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 인용 출처</title><style>body{{background:#f4f3ec;color:#232f2a;margin:36px auto;padding:0 20px;
max-width:800px;line-height:1.65;font-family:system-ui,sans-serif;overflow-wrap:anywhere}}blockquote{{margin:1em 0;padding:12px 16px;
border-left:3px solid #729a87;white-space:pre-wrap;background:white}}img,audio{{max-width:100%;display:block}}
a{{color:#234d3b}}small{{display:block}}</style><main><h1>{title}</h1><p>{role} · {label}{speaker}</p><blockquote>{text}</blockquote>
<small>근거 {reference} · 문자 {start}–{end} (끝 위치 제외)</small><small>자료 {source_id} · 버전 {revision}</small><div>{detail}</div></main></html>'''


def create_app(factory=open_chat, *, visitor_page=None):
    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="asan-chat") as worker:
            loop = asyncio.get_running_loop()
            resource = factory()
            chat = await loop.run_in_executor(worker, resource.__enter__)
            app.state.worker, app.state.dialogue = worker, Conversations(chat)
            try:
                yield
            finally:
                await loop.run_in_executor(worker, resource.__exit__, None, None, None)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.include_router(archive_router(_verified_file, _download))

    @app.middleware("http")
    async def local_browser(request: Request, call_next):
        host = request.headers.get("host", "")
        if host.split(":")[0] not in {"127.0.0.1", "localhost"} or request.headers.get("origin") not in {None, f"http://{host}"}:
            return JSONResponse({"detail": "로컬 대화 화면에서 접속해 주세요."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", response_class=HTMLResponse)
    async def index():
        if visitor_page is not None:
            return FileResponse(visitor_page, media_type="text/html")
        return _PAGE

    if visitor_page is not None:
        app.add_api_route("/village", index, methods=["GET"], response_class=HTMLResponse)

    @app.get("/health")
    async def health():
        return {"status": "ok", "personas": ["아루", "다온"]}

    async def source_record(evidence_id, start, end):
        return await asyncio.get_running_loop().run_in_executor(app.state.worker, app.state.dialogue.source, evidence_id, start, end)

    @app.get("/sources", response_class=HTMLResponse)
    async def source(evidence_id: str, start: int, end: int):
        return _source_page(*await source_record(evidence_id, start, end))

    @app.get("/sources/original")
    async def original(evidence_id: str, start: int, end: int):
        row, path, relation = await source_record(evidence_id, start, end)
        if path is None:
            raise HTTPException(404, "연결된 원본 파일을 확인할 수 없어요.")
        return _download(path)

    @app.post("/chat")
    async def ask(turn: Turn):
        try:
            return await asyncio.get_running_loop().run_in_executor(app.state.worker, app.state.dialogue.ask, turn)
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, "로컬 검색기나 모델 연결을 확인해 주세요.") from exc

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    factory = partial(open_chat, args.model_port, args.embedding_port, args.graph_path)
    uvicorn.run(create_app(factory), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
