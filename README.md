# 아산1리 디지털 아카이브 챗봇

5070 Ti에서 검증한 운영판의 챗봇 소스와 프로젝트 사이트에 적용할 사진 표시 패치를 관리합니다. 첫 스냅샷은 사진 표시를 개선한 f0f7da6a 기준입니다. 실행에 필요한 승인 자료와 미디어는 운영 번들에서 공급합니다.

## 프로젝트 사이트 사진 표시 수정

별도로 배포하는 프로젝트 사이트 저장소에서 patches/project-chat-photo-fit.patch를 적용합니다. 패치는 게시 경로의 루트인 RCP/ 기준입니다. 이 경로가 public/ 아래에 있는 저장소라면 아래 명령에 --directory=public을 추가합니다.

    git apply --check /path/to/rcp-asan1ri-chatbot/patches/project-chat-photo-fit.patch
    git apply /path/to/rcp-asan1ri-chatbot/patches/project-chat-photo-fit.patch

게시한 뒤 “여민루 사진이랑 위치 지도 둘 다 보여 주세요”로 모바일·PC에서 확인합니다. 기록팀 사진은 1067×1600의 비율을 유지하며 대화창 높이에 맞춰 줄어듭니다. 지도는 기존 방식으로 표시됩니다.
