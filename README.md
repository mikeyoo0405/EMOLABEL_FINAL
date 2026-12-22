# EmoLabel · 영상 수집부터 감정 검수까지

YouTube에서 발화 클립을 추출하고 팀원 분류기로 성별과 감정을 분석한다. 웹에서 사람이 확인하고 저장한 값이 최종 라벨이다.

## 실행 (Ubuntu 22.04 이상 · WSL2 x86_64)

1. 연구실 원본과 모델 캐시가 없는 경우 팀에서 받은 `EmoLabel-Assets.zip`을 압축 그대로 `install.sh` 옆에 둔다.
2. 이 폴더에서 실행한다.

```bash
bash install.sh --with-emotion
```

첫 설치에는 인터넷과 연구실 자산이 필요하다. FFmpeg와 uv가 없으면 설치하며 관리자 암호를 요청할 수 있다. 모델 검증과 테스트 후 [검수 화면](http://127.0.0.1:8770)을 연다.

다음 실행은 `bash start_integrated.sh`만 사용한다. 감정 모델 설치를 생략하려면 기존 `bash install.sh`로 실행한다. 모델이 없어도 수동 검수할 수 있다.

### 이미 설치한 경우

저장소 루트에서 실행한다. 설치된 uv가 PATH에 있어야 한다.

```bash
export PATH="$PWD/.bootstrap/bin:$HOME/.local/bin:$PATH"
python3 scripts/setup_emotion.py
python3 scripts/setup_emotion.py --verify-only
bash start_integrated.sh
```

설치기는 Python 3.12 CPU 환경 `.venv-emotion`에만 감정 의존성을 설치한다. 공개 모델 두 개의 가중치는 합계 약 1.57GB다. [HowRU](https://huggingface.co/LimYeri/HowRU-KoELECTRA-Emotion-Classifier)는 MIT, [emotion2vec+ Base](https://huggingface.co/emotion2vec/emotion2vec_plus_base)는 별도 모델 라이선스를 따른다. 가중치는 재배포하지 않는다.

파일 해시와 실제 추론 검사가 통과해야 `classifier/data/local-emotion.env`가 생성된다. 기존 외부 설정은 보존하며 자동으로 교체하지 않는다. [오프라인 파일 재사용 및 검증 방법](docs/TEAM_LINK.md)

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

## 수집·추출 모듈

- YouTube 채널 탐색, 다중 URL 수집, 중복 검사
- Silero VAD와 Turbo 단어 시각으로 3~12초 발화 자동 분할
- PySceneDetect 장면 전환 검사, 겹치는 구간 정리
- 입 움직임과 음성 비교, 화자 변화·홍보 영상 의심 구간 분리
- 원본 라벨링 화면에서 자동 수집 및 후보 선택

## 팀원 분류기와 연결한 부분

- **자동 수집**에서 URL이나 채널을 입력하면 이번 작업의 후보만 분석한다. 추출 단계의 대사를 재사용하고 누락된 클립만 다시 전사한다.
- [팀원 분류기](classifier/README.md)의 audEERING 성별 추정, HowRU 텍스트 감정, emotion2vec+ 음성 감정을 구분해 보여준다. 수동 구간은 원본 대사·성별 처리 후 감정 분석을 연결한다.
- 음성과 텍스트 점수를 50%씩 반영한다. 네 감정 외 합산 점수가 가장 높거나 동점이면 추천을 보류한다. 불일치·추론 실패도 구분한다.
- 후보를 선택하고 대사와 라디오 입력을 검토한 뒤 작성자 ID를 입력해 저장한다. 저장된 후보는 AI 결과와 사람의 선택을 함께 표시한다.

## 채널 수집

목표 검수 클립 수에 10을 입력하면 전달용과 검수 필요를 합쳐 새 클립 10개가 준비될 때까지 원본을 한 편씩 분석한다. 마지막 원본에서 더 나온 클립은 ‘추가 클립’으로 볼 수 있다. 최대 500개 탐색, 신규 다운로드는 목표의 10배(최대 500개)까지다. 개별 URL은 입력한 영상만 처리한다.

## 결과

- `data/team_mp4/` — 팀원 분석용 MP4
- `data/review_mp4/` — 추가 검수 후보
- `integrated/data/output/` — 원본 라벨링 결과

- `integrated/data/automation/` — 수집 작업별 모델 판단과 검수 사유

모델, 비밀키, 영상, 작업 기록, 전사문, 라벨은 로컬에만 보관한다.
