"""Read-only local collection browser. All file handles come from the frozen inventory."""
from contextlib import closing
from html import escape
from pathlib import Path
import unicodedata
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse

from .build import DEFAULT, open_ontology


_TABS = {"revisions": "자료 판본", "files": "등록 파일", "evidence": "본문·구간", "accessions": "입수 목록", "inventory": "수집 대장"}
_LABEL = {
    "audio": "구술 녹음", "audio_asr": "자동 전사 후보", "audio_public_excerpt": "기존 공개 구술 발췌",
    "book_page": "책 지면", "book": "책 OCR 판독", "book_ocr": "OCR 후보", "photo": "사진", "figure": "지면 도판",
    "web": "웹 자료", "web_capture": "수집 웹 본문", "public_catalog": "공개 목록", "external_transcript": "외부 전사",
    "questionnaire": "질문지", "consent_template": "동의서 양식", "video": "영상", "missing": "미소장·위치 미확인",
    "registered": "등록", "captured_event": "수집 이력", "unresolved": "미해결", "verified": "파일 해시 검증됨",
    "local_file_verified": "로컬 파일 확인", "local_original_unconfirmed": "원본 소장 미확인", "unaccessioned": "미입수",
    "http_200_observed_2026-11-29_KST": "당시 웹 주소 응답 확인 · 로컬 파일 없음",
    "attributed_resident": "검수된 주민 구술", "context_only": "탐색·문맥용 (주민 증언으로 인용 보류)",
    "source_only": "원자료만 등록", "provisional_ocr": "잠정 OCR 판독", "caption_only": "캡션으로만 인용",
    "captured_document": "수집 문서 범위", "dated_catalog": "목록 작성 시점 기준", "workflow_only": "양식·절차 범위",
    "resident": "주민", "interviewer": "진행자", "unconfirmed_speaker": "화자 미확인", "document": "문서",
    "editor": "편집자", "media": "매체", "survey_instrument": "조사 도구", "other": "기타 화자",
}
_TEXT_JOINS = """
    FROM evidence e LEFT JOIN ledger.evidence_span s ON s.id=e.id
    LEFT JOIN ledger.context_transcript t ON e.text_origin='context_transcript' AND t.segment_id=e.id
    LEFT JOIN accession_text a ON a.id=e.id
"""
_BODY = """CASE e.text_origin WHEN 'accession_text' THEN a.text
           WHEN 'context_transcript' THEN t.text ELSE s.text END"""
_SOURCES = {
    "revisions": """SELECT r.id,COALESCE(a.title,json_extract(s.metadata_json,'$.title'),
        json_extract(s.metadata_json,'$.book'),r.source_id) label, r.kind kind,
        r.source_id detail,r.uri description,NULL sha FROM revision r
        LEFT JOIN accession a ON a.revision_id=r.id LEFT JOIN ledger.source_revision s ON s.id=r.id""",
    "files": """SELECT rowid id,basename(path) label,availability kind,
        path detail,printf('%d bytes',bytes) description,actual_sha256 sha FROM raw_file""",
    "evidence": f"""SELECT e.id, e.id label,e.kind kind,e.eligibility detail,
        COALESCE({_BODY},'') description,NULL sha {_TEXT_JOINS}""",
    "accessions": """SELECT id,title label,tier kind,availability detail,COALESCE(uri,'') description,
        revision_id sha FROM accession""",
    "inventory": """SELECT id,id label,kind,disposition detail,COALESCE(uri,'')||' '||COALESCE(json_extract(details,'$.note'),'') description,
        revision_id sha FROM inventory""",
}
_STYLE = """body{background:#f4f3ec;color:#232f2a;margin:30px auto;padding:0 20px;max-width:900px;font:16px/1.6 system-ui,sans-serif}
a{color:#214d3d}h1{line-height:1.3}nav,form,.pager{display:flex;gap:.8em;flex-wrap:wrap;margin:1em 0}
nav a[aria-current]{font-weight:bold;text-decoration:underline}input,button{font:inherit;padding:.35em .6em}
input{min-width:0;width:min(26em,65%)}ul{padding-left:1.3em}li{margin:.6em 0}small{display:block;color:#4c5e53}
blockquote{border-left:3px solid #829a89;background:#fff;padding:12px 15px;margin:12px 0;white-space:pre-wrap}
p,small,li,blockquote{overflow-wrap:anywhere}"""
SIZE = 30


def _norm(value):
    return unicodedata.normalize("NFC", str(value or ""))


def _h(value):
    return escape(_norm(value))


def _tag(value):
    return _LABEL.get(value, str(value or ""))


def _link(path, label, **params):
    return f'<a href="{escape(path + "?" + urlencode(params))}">{_h(label)}</a>'


def _page(title, contents):
    return f'''<!doctype html><html lang="ko"><meta charset="utf-8"><link rel="icon" href="data:,">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_h(title)} · 아산1리</title>
<style>{_STYLE}</style><main><a href="/">대화 화면</a> · <a href="/archive">전체 자료</a>
<h1>{_h(title)}</h1>{contents}</main></html>'''


def _pages(path, page, count, **params):
    links = []
    if page > 1:
        links.append(_link(path, "이전", **params, page=page - 1))
    links.append(f"{page} / {max(1, (count+SIZE-1)//SIZE)}쪽")
    if page * SIZE < count:
        links.append(_link(path, "다음", **params, page=page + 1))
    return '<div class="pager">' + " · ".join(links) + "</div>"


def _record_link(tab, row):
    if tab == "files":
        return (_link("/archive/file", row["label"], id=row["id"], sha=row["sha"])
                if row["kind"] == "verified" and row["sha"] else _h(row["label"]))
    if tab == "evidence":
        return _link("/archive/evidence", row["label"], id=row["id"])
    if tab == "revisions" or row["sha"]:
        return _link("/archive/revision", row["label"], id=row["id"] if tab == "revisions" else row["sha"])
    return _h(row["label"])


def _catalog(db, tab, q, page, state):
    nav = " ".join(f'<a href="/archive?tab={k}"' + (' aria-current="page"' if tab == k else '') +
                   f'>{_h(label)}</a>' for k, label in _TABS.items())
    facets = ""
    if tab == "evidence":
        choices = {"all": "모든 구간", "empty": "전사·본문 없음", "held": "문맥용·인용 보류", "ocr": "잠정 OCR"}
        facets = '<label>구간 상태 <select name="state">' + "".join(
            f'<option value="{k}"{" selected" if state == k else ""}>{v}</option>' for k, v in choices.items()) + '</select></label>'
    form = (f'<form method="get" action="/archive"><input type="hidden" name="tab" value="{tab}">'
            f'<input aria-label="자료 검색" name="q" value="{_h(q)}" placeholder="제목·식별자·상태·본문 검색">'
            f'{facets}<button>검색</button></form>')
    sql = f' FROM ({_SOURCES[tab]}) records'
    args = []
    filters = []
    if tab == "evidence" and state != "all":
        filters.append({"empty": "trim(coalesce(description,''))=''", "held": "detail='context_only'",
                        "ocr": "detail='provisional_ocr'"}[state])
    if q:
        filters.append("""instr(lower(nfc(label||' '||id||' '||tag(kind)||' '||kind||' '||
                    tag(detail)||' '||coalesce(detail,'')||' '||coalesce(description,''))),lower(nfc(?)))>0""")
        args.append(q)
    if filters:
        sql += " WHERE " + " AND ".join(filters)
    count = db.execute("SELECT count(*)" + sql, args).fetchone()[0]
    rows = db.execute("SELECT id,label,kind,detail,substr(description,1,180) description,sha" + sql +
                      " ORDER BY id LIMIT ? OFFSET ?", [*args, SIZE, (page-1)*SIZE])
    items = []
    for r in rows:
        title = _record_link(tab, r)
        detail = _tag(r["detail"])
        if tab == "evidence" and not r["description"]:
            detail += " · 전사·본문 없음"
        items.append(f'<li>{title}<small>{_h(_tag(r["kind"]))} · {_h(detail)}</small>'
                     f'<small>{_h(r["description"])}</small></li>')
    return _page("전체 자료", f'<nav>{nav}</nav>{form}<p>{_TABS[tab]} {count:,}건</p><ul>{"".join(items)}</ul>' +
                 _pages("/archive", page, count, tab=tab, q=q, state=state))


def archive_router(verified_file, download, graph_path=DEFAULT):
    router = APIRouter()

    @router.get("/archive", response_class=HTMLResponse)
    def index(tab: str = "revisions", q: str = Query("", max_length=200), page: int = Query(1, ge=1, le=100000),
              state: str = Query("all", pattern="^(all|empty|held|ocr)$")):
        if tab not in _TABS:
            raise HTTPException(404, "자료 목록을 찾을 수 없어요.")
        with closing(open_ontology(graph_path)) as db:
            db.create_function("nfc", 1, _norm)
            db.create_function("tag", 1, _tag)
            db.create_function("basename", 1, lambda s: Path(s).name)
            return _catalog(db, tab, q.strip(), page, state)

    @router.get("/archive/file")
    def physical(id: int = Query(ge=1), sha: str = Query(pattern="^[0-9a-f]{64}$")):
        with closing(open_ontology(graph_path)) as db:
            row = db.execute("SELECT path FROM raw_file WHERE rowid=? AND actual_sha256=? AND availability='verified'",
                             (id, sha)).fetchone()
        if row is None or not verified_file(Path(row[0]), sha):
            raise HTTPException(404, "등록된 버전의 로컬 파일을 열 수 없어요.")
        return download(Path(row[0]))

    @router.get("/archive/revision", response_class=HTMLResponse)
    def revision(id: str = Query(max_length=300), page: int = Query(1, ge=1, le=100000)):
        with closing(open_ontology(graph_path)) as db:
            row = db.execute("SELECT * FROM (" + _SOURCES["revisions"] + ") WHERE id=?", (id,)).fetchone()
            if row is None:
                raise HTTPException(404, "등록된 판본을 찾을 수 없어요.")
            files = db.execute("""SELECT raw.rowid id,raw.path,f.relation,raw.actual_sha256 sha
                FROM revision_file f JOIN raw_file raw ON raw.path=f.path
                WHERE f.revision_id=? AND raw.availability='verified' GROUP BY raw.path ORDER BY raw.path""", (id,))
            file_links = [f'<li>{_link("/archive/file", Path(r["path"]).name, id=r["id"], sha=r["sha"])}</li>' for r in files]
            count = db.execute("SELECT count(*) FROM evidence WHERE revision_id=?", (id,)).fetchone()[0]
            spans = db.execute("SELECT id,eligibility,has_text FROM evidence WHERE revision_id=? ORDER BY id LIMIT ? OFFSET ?",
                               (id, SIZE, (page-1)*SIZE))
            links = [f'<li>{_link("/archive/evidence",r["id"],id=r["id"])}'
                     f'<small>{_h(_tag(r["eligibility"]))}{" · 전사·본문 없음" if not r["has_text"] else ""}</small></li>' for r in spans]
            return _page(row["label"], f'<p>{_h(_tag(row["kind"]))} · {_h(id)}</p><h2>연결된 파일</h2>' +
                         ("<ul>" + "".join(file_links) + "</ul>" if file_links else "<p>확인된 로컬 파일이 없어요.</p>") +
                         f'<h2>본문·구간 {count:,}건</h2><ul>{"".join(links)}</ul>' + _pages("/archive/revision", page, count, id=id))

    @router.get("/archive/evidence", response_class=HTMLResponse)
    def evidence(id: str = Query(max_length=300)):
        with closing(open_ontology(graph_path)) as db:
            row = db.execute(f"SELECT e.*, {_BODY} body {_TEXT_JOINS} WHERE e.id=?", (id,)).fetchone()
            if row is None:
                raise HTTPException(404, "등록된 구간을 찾을 수 없어요.")
            index = _link("/archive/revision", "같은 판본의 원본과 전체 구간", id=row["revision_id"])
            status = _h(_tag(row["eligibility"]))
            meta = [_tag(row["kind"]), _tag(row["role"]), row["status"]]
            if row["speaker_id"]:
                meta.append("화자 표지 " + row["speaker_id"])
            if row["sample_rate"] and row["start_sample"] is not None and row["end_sample"] is not None:
                meta.append(f'{row["start_sample"]/row["sample_rate"]:.2f}–{row["end_sample"]/row["sample_rate"]:.2f}초')
            if row["page"] is not None:
                meta.append(f'{row["page"]}쪽')
            body = f'<blockquote>{_h(row["body"])}</blockquote>' if row["body"] else "<p>이 구간에는 전사·본문이 없어요.</p>"
            return _page(id, f'<p>{index}</p><p>{" · ".join(_h(i) for i in meta)}</p><strong>{status}</strong>{body}')

    return router
