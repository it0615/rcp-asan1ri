# 아키텍처

[저장소 홈](../README.md) · [실행·운영](runbook.md)

~~~mermaid
flowchart TD
    Request["질문 · 캐릭터 · 대화 토큰"] --> Plan["질문 해석 · 장소와 출력 형태 결정"]
    Context["이전 턴의 장소 · 제시한 자료"] --> Plan
    Plan --> Retrieval["공개 자료 검색"]
    Catalog["공식 기록 카탈로그 · SQLite 출처 그래프"] --> Retrieval
    Archive["주민 구술 · 기억 및 진술 그래프"] --> Retrieval
    Retrieval --> Answer["답변 구성 · 근거 확인"]
    Model["로컬 llama.cpp"] --> Plan
    Model --> Answer
    Answer --> UI["본문 · 출처 · 사진 및 지도 카드"]
~~~

## 코드를 찾는 순서

| 바꾸려는 동작 | 먼저 보는 코드 |
| --- | --- |
| HTTP 요청, 준비 상태, 모델 대기열 | [serve_public_guide.py](../tools/persona_chat/serve_public_guide.py) |
| 장소 전환, 대명사, 복합 질문의 출력 대상 | [public_request_plan.py](../tools/persona_chat/public_request_plan.py), [public_planner_context.py](../tools/persona_chat/public_planner_context.py), [public_question_model.py](../tools/persona_chat/public_question_model.py) |
| 공식 기록 검색 및 SQLite 출처 연결 | [public_retrieval.py](../tools/persona_chat/public_retrieval.py), [public_source_graph.py](../tools/persona_chat/public_source_graph.py) |
| 주민 구술, 기억·진술·장소·사건 연결 | [public_archive.py](../tools/persona_chat/public_archive.py), [public_knowledge_graph.py](../tools/persona_chat/public_knowledge_graph.py) |
| 답변 조합, 주장 근거, 항목별 출처 | [public_guide.py](../tools/persona_chat/public_guide.py), [public_claim_grounding.py](../tools/persona_chat/public_claim_grounding.py), [public_presentation.py](../tools/persona_chat/public_presentation.py) |
| 대화 상태, 사진·지도 카드, 표 같은 응답 형식 | [dialogue.py](../tools/persona_chat/dialogue.py), [public_media.py](../tools/persona_chat/public_media.py), [public_formats.py](../tools/persona_chat/public_formats.py) |
| 챗봇 직접 접속 화면 | [public_static/](../tools/persona_chat/public_static/) |

## 운영 구성

- 기본 질문 해석 모드인 `context`에서는 장소·자료 후보와 대화 상태를 로컬 모델에 넘겨 질문을 해석합니다. 코드가 반환된 후보와 요청 형식을 확인합니다. `hybrid`는 같은 공개 자료의 임베딩 인덱스와 별도 임베딩 서버를 추가로 사용합니다.
- SQLite 출처 그래프는 공식 카탈로그와 함께 사용합니다. 주민 구술 및 지식 그래프는 운영 번들에서 읽으며, 그래프를 읽을 때는 카탈로그·구술의 해시와 검토된 장소 목록을 확인합니다.
- 대화 토큰은 세션과 캐릭터에 연결됩니다. 대화 상태는 프로세스 메모리에 보관되므로 서버를 재시작하면 열어 둔 탭의 이전 문맥을 다시 사용할 수 없습니다.
- 지도 출처는 지도 카드에 표시됩니다. 사진 렌더링은 챗봇 직접 화면과 프로젝트 사이트가 각각 맡습니다. 두 배포 경로는 [운영 가이드](runbook.md#프로젝트-사이트-배포)에 나와 있습니다.
