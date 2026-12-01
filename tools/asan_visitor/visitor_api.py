"""Send the visitor-facing answer while keeping archive evidence in the conversation."""
import asyncio

from fastapi import HTTPException
from tools.asan_ontology.serve import Turn


def visitor_response(result):
    media = [
        {key: item[key] for key in ('type', 'image_url', 'caption', 'credit') if key in item}
        for item in result.get('media', [])
        if item.get('type') in {'map', 'photo'} and item.get('image_url')
    ]
    return {'session_id': result['session_id'], 'persona': result['persona'],
            'answer': result['answer'], 'media': media}


def install_visitor_chat(app):
    @app.post('/village/chat')
    async def visitor_chat(turn: Turn):
        # Both HTTP views share the worker, turns, and server-side citation anchors.
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                app.state.worker, app.state.dialogue.ask, turn)
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, '로컬 검색기나 모델 연결을 확인해 주세요.') from exc
        return visitor_response(result)
