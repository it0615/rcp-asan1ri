# 실행·운영 가이드

[저장소 홈](../README.md) · [아키텍처](architecture.md)

## 실행 파일 준비

Python 3.11 환경과 배포 번들의 `DEPLOY.md`에 지정된 llama.cpp 빌드가 필요합니다. 배포 담당자에게 **검증한 운영 번들**과 해당 버전의 GGUF 모델 경로를 받습니다. 코드 변경을 시험할 때는 번들을 별도 경로에 풀고 수정한 소스를 그 복사본에 적용합니다. 번들의 카탈로그, 그래프, 미디어는 같은 버전으로 맞춥니다.

| 운영 번들 구성 | 위치 및 확인 사항 |
| --- | --- |
| 공식 기록과 SQLite 출처 그래프 | 번들 루트의 `public-sources.json`, `public-graph.sqlite3` |
| 구술 자료와 인터뷰 사진 | 카탈로그 옆의 `resident-archive.json`, `resident-images/` |
| 기억·진술 지식 그래프 | 카탈로그 옆의 `public-knowledge-graph.json`, `public-knowledge-places.json`. 카탈로그와 구술 자료의 해시가 일치해야 합니다. |
| 캐릭터·지도·장소 사진 | `tools/persona_chat/public_static/`의 캐릭터 이미지, `maps/`, `images/` |
| 모델 | 운영 장비에서 별도 관리하는 Qwen3.5-9B Q4_K_M GGUF |

번들 루트에서 Python 환경을 준비합니다. 아래 예시는 POSIX 셸입니다. Windows에서는 `.venv\Scripts\python.exe`와 번들 내부의 PowerShell 예시를 사용합니다.

~~~sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-public.txt
~~~

터미널 하나에서 모델을 실행합니다. 예시의 파일 경로는 승인된 모델 경로로 바꿉니다.

~~~sh
rcp_model=/path/to/Qwen3.5-9B-Q4_K_M.gguf
llama-server --model "$rcp_model" --alias qwen35-9b-q4-k-m \
  --host 127.0.0.1 --port 8819 --fit off --n-gpu-layers all \
  --ctx-size 16384 --parallel 2 --reasoning off --offline --no-webui --no-slots
~~~

두 번째 터미널에서 같은 번들 루트를 열고 API와 챗봇 화면을 실행합니다.

~~~sh
.venv/bin/python -m tools.persona_chat.serve_public_guide \
  --catalog public-sources.json \
  --graph-db public-graph.sqlite3 \
  --model qwen35-9b-q4-k-m --model-port 8819 --port 8820 \
  --question-planning context
~~~

## 배포 직후 확인

| 확인 경로 | 기대 결과 |
| --- | --- |
| `http://127.0.0.1:8820/asan/health` | HTTP 200, `status: ok` |
| `http://127.0.0.1:8820/asan/api/state` | HTTP 200, `service_ready: true`, 기대한 모델 별칭과 그래프 상태 |
| `http://127.0.0.1:8820/asan/` | 아루·다온이 열리고 실제 질문에 답변, 출처, 요청한 카드를 반환 |

`/asan/health`는 API 프로세스의 생존 여부를 확인합니다. `/asan/api/state`가 503이면 llama.cpp 프로세스와 포트, 두 명령의 모델 별칭이 일치하는지 확인합니다. 사진·인용이 비어 있으면 응답의 출처와 카드, 번들 미디어의 실제 배치, 그래프와 자료의 버전을 확인합니다.

API는 루프백에 바인딩합니다. HTTPS 배포에서는 역방향 프록시가 `/asan/` 경로와 승인 호스트를 전달하도록 구성하고, API의 `--public-host`에는 스킴이나 포트 없이 해당 호스트 이름을 지정합니다. `--public-host`를 사용하면 세션 쿠키에 Secure 속성이 붙습니다. 프로젝트 사이트의 교차 출처 채팅 요청은 `https://paiselab.com`으로 제한되어 있으므로 로컬 검증은 챗봇 직접 화면을 사용합니다.

운영 교체 전에 현재 번들과 실행 설정을 보관합니다. 교체 뒤에는 실제 질문으로 답변을 확인하고, 장소 전환과 사진·지도 동시 요청을 시험합니다. 모델 준비, 출처 정합성, 미디어 검사에 실패하면 함께 보관한 번들과 설정으로 복구한 뒤 같은 경로를 확인합니다.

## 프로젝트 사이트 배포

[프로젝트 사이트](https://paiselab.com/RCP/chat-bot/)는 별도 저장소에서 게시합니다. 이 저장소의 [사진 표시 패치](../patches/project-chat-photo-fit.patch)는 프로젝트 사이트의 `RCP/chat/chat.css`와 `RCP/chat-bot/index.html`에 적용합니다.

~~~sh
rcp_photo_patch=/path/to/rcp-asan1ri-chatbot/patches/project-chat-photo-fit.patch
git apply --check "$rcp_photo_patch"
git apply "$rcp_photo_patch"
git diff --check
~~~

사이트 저장소에서 `RCP/`가 `public/` 아래에 있으면 두 `git apply` 명령에 `--directory=public`을 붙입니다. 패치 검사가 실패하면 현재 CSS 변경과 이미 반영된 항목을 먼저 비교합니다.

기존 사이트 절차로 게시한 뒤 `/RCP/chat-bot/`이 `chat.css?v=11`을 불러오는지 확인합니다. 모바일과 PC에서 “여민루 사진이랑 위치 지도 둘 다 보여 줘”를 입력합니다. 사진과 지도 카드가 함께 표시되며, 기록팀 사진 `1067×1600`이 잘림과 늘어남 없이 원본 비율로 표시되는지 확인합니다.
