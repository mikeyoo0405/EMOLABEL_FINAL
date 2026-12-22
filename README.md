# EmoLabel · 영상 수집 및 발화 클립 추출

## 실행 (Ubuntu 22.04 이상 · WSL2 x86_64)

1. 연구실 원본과 모델 캐시가 없는 경우 팀에서 받은 `EmoLabel-Assets.zip`을 압축 그대로 `install.sh` 옆에 둔다.
2. 이 폴더에서 실행한다.

```bash
bash install.sh
```

최초 설치 시 인터넷 연결이 필요하다. FFmpeg와 uv가 없으면 설치하며 관리자 암호를 요청할 수 있다. 모델 검증과 테스트 후 http://127.0.0.1:8770 에서 실행된다.

다시 실행할 때는 `bash start_integrated.sh`를 사용한다.

## YouTube API 키 등록 (채널 탐색만 필요)

1. [Google Cloud 콘솔](https://console.cloud.google.com/apis/library/youtube.googleapis.com)에서 본인 프로젝트의 YouTube Data API v3를 사용 설정한다.
2. [사용자 인증 정보](https://console.cloud.google.com/apis/credentials)에서 API 키를 만들고 API 제한을 YouTube Data API v3로 지정한다.
3. 설치 후 새 Ubuntu 터미널에서 이 README가 있는 폴더로 이동해 아래 명령을 실행한다. 입력창에 키를 붙여넣고 Enter를 누른다. 입력 내용은 표시되지 않는다.

```bash
PYTHONPATH=src .venv-vad/bin/python -m emolabel2.web.local_settings
```

다음 채널 수집부터 적용된다. 키는 각자 한 번만 등록하며 변경할 때도 같은 명령을 쓴다. 로컬 설정 파일 `data/private/web-settings.json`은 공유하지 않는다. 개별 영상 URL은 키 없이 사용할 수 있다.

## 기존 EmoLabel

- yt-dlp 영상 다운로드, FFmpeg 수동 구간 추출
- faster-whisper 한국어 대사 인식, wav2vec2 성별 추정
- Silero VAD 음성 비율, YuNet 얼굴 수, SpeechBrain 화자 검사
- 파형 편집, 감정 직접 선택, 라벨 및 영상 저장

## 추가한 기능

- YouTube 채널 탐색, 다중 URL 수집, 중복 검사
- Silero VAD와 Turbo 단어 시각으로 3~12초 발화 자동 분할
- PySceneDetect 장면 전환 검사, 겹치는 구간 정리
- 입 움직임과 음성 비교, 화자 변화·홍보 영상 의심 구간 분리
- 원본 라벨링 화면에서 자동 수집 및 후보 선택

## 채널 수집

목표 검수 클립 수에 10을 입력하면 전달용과 검수 필요를 합쳐 새 클립 10개가 준비될 때까지 원본을 한 편씩 분석한다. 마지막 원본에서 더 나온 클립은 ‘추가 클립’으로 볼 수 있다. 최대 500개 탐색, 신규 다운로드는 목표의 10배(최대 500개)까지다. 개별 URL은 입력한 영상만 처리한다.

## 결과

- `data/team_mp4/` — 팀원 분석용 MP4
- `data/review_mp4/` — 추가 검수 후보
- `integrated/data/output/` — 원본 라벨링 결과

감정 자동 분류는 팀원 프로그램에서 처리한다. 모델 ZIP, API 키, 영상과 라벨은 저장소에 올리지 않는다.
