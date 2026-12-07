# 아산1리 디지털 아카이브 챗봇

아산1리의 장소와 주민 기억을 찾아 소개하는 **아루·다온** 챗봇입니다. 공개용 공식 기록과 주민 구술에서 답변 근거를 찾고, 질문에 따라 인용 출처와 사진·지도 카드를 함께 제공합니다.

[프로젝트 사이트](https://paiselab.com/RCP/chat-bot/) · [챗봇 직접 접속](https://paiselab-5070ti.tailfa1e69.ts.net:8443/asan/) · [아키텍처](docs/architecture.md) · [실행·운영](docs/runbook.md) · [변경 이력](CHANGELOG.md)

## 질문과 후속 대화

1. “아산향교에서 대성전이랑 명륜당은 각각 어디에 쓰였어요?”
2. “이번엔 여민루 얘기해 줘. 사진이랑 위치 지도도 같이 보여 줘.”
3. “거기 주민들은 또 어떤 일을 기억해?”

첫 답변에서는 같은 장소 안의 건물과 근거가 구분되는지, 두 번째부터는 장소가 여민루로 바뀌는지 확인할 수 있습니다. 사진과 지도 카드는 자료가 연결되어 있을 때 표시됩니다.

## 개발 시작

테스트는 Python 3.11 환경에서 실행할 수 있습니다. 모델이나 운영 자료를 준비하기 전에 질문 분해, 장소 전환, 출력 형식, 출처 연결을 검사할 수 있습니다.

~~~sh
git clone https://github.com/it0615/rcp-asan1ri-chatbot.git
cd rcp-asan1ri-chatbot
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests
~~~

Windows에서는 가상환경 Python 경로로 `.venv\Scripts\python.exe`를 사용합니다. 화면과 모델까지 함께 실행하려면 승인된 운영 번들과 로컬 llama.cpp가 필요합니다. [실행·운영 가이드](docs/runbook.md)

## 저장소 구조

| 경로 | 역할 |
| --- | --- |
| [tools/asan_visitor/](tools/asan_visitor/) | 현재 공개 서비스의 방문객 안내 계층: 인용 범위, 빠른 응대, 이야기 선택, 쉬운 표현, 스위치와 테스트 |
| [tools/asan_ontology/](tools/asan_ontology/), `tools/graphrag_*/` | 근거 그래프 구축, 검색, 답변 초안과 검증 |
| [tools/persona_chat/](tools/persona_chat/) | FastAPI 진입점, 질문 해석, 그래프 검색, 근거 검증, 대화 상태 |
| [tools/persona_chat/public_static/](tools/persona_chat/public_static/) | 챗봇 직접 접속 화면의 HTML·CSS·JavaScript |
| [tests/](tests/) | 합성 자료를 쓰는 질문·근거·형식 검증 |
| [patches/](patches/) | 별도 프로젝트 사이트에 적용할 사진 표시 패치 |
| [docs/](docs/) | 코드 구조, 운영 번들, 배포 검증 |
| [.github/](.github/) | 자동 검사와 이슈·PR 템플릿 |

이 비공개 저장소에는 챗봇 코드와 검증 자료를 둡니다. 원본 인터뷰, 동의서, 모델 가중치, 운영용 아카이브와 미디어는 승인된 별도 경로에서 관리합니다. 변경 제안과 재현 기록은 [개발 가이드](CONTRIBUTING.md)를 따릅니다.
