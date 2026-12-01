"""Serve the private visitor candidate on a loopback port."""
import argparse
from functools import partial
from pathlib import Path

from html import escape
from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse
import uvicorn
from tools.asan_ontology.chat import runtime_arguments
from tools.asan_ontology.serve import _download, _verified_file, create_app
from tools.persona_chat.public_media import MAP_ASSET
from .chat import open_visitor
from . import postal
from .visitor_api import install_visitor_chat

HERE=Path(__file__).resolve().parent
MAP=HERE.parent/'persona_chat/public_static/maps'/MAP_ASSET


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    runtime_arguments(parser)
    parser.add_argument('--port',type=int,default=19981)
    args=parser.parse_args()
    app=create_app(partial(open_visitor,args.model_port,args.embedding_port,args.graph_path),
                   visitor_page=HERE/'village.html')
    install_visitor_chat(app)

    facilities=postal.facilities()

    @app.get('/visitor-record/{evidence_id}',response_class=HTMLResponse)
    def record(evidence_id:str,start:int,end:int):
        if evidence_id not in facilities:
            raise HTTPException(404)
        source=facilities[evidence_id]
        try:
            row=postal.resolve(source,start,end)
        except ValueError as exc:
            raise HTTPException(404) from exc
        receipt=source['receipt']
        return (f'<!doctype html><html lang="ko"><meta charset="utf-8"><title>{escape(source["title"])}</title>'
                f'<h1>{escape(source["title"])}</h1><p>{escape(source["text"])}</p><blockquote>{escape(row["text"])}</blockquote>'
                f'<p>{escape(receipt["release"])} · {escape(receipt["member"])}</p>'
                f'<a href="{escape(receipt["listing"])}">우정사업본부 원본 자료</a></html>')

    @app.get('/visitor-photo/{digest}')
    def field_photo(digest: str):
        files = app.state.dialogue.chat.retriever.engine.photo_files
        for path in files.get(digest, ()):
            if _verified_file(path, digest):
                return _download(path)
        raise HTTPException(404, '현장 사진 원본을 확인할 수 없어요.')

    @app.get('/visitor-map')
    def image():
        return FileResponse(MAP,media_type='image/png')

    uvicorn.run(app,host='127.0.0.1',port=args.port,access_log=False)


if __name__=='__main__':
    main()
