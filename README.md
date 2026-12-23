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

- **자동 수집**에서 URL이나 채널을 입력하면 이번 작업의 후보만 분석한다. 추출 단계의 대사를 재사용하고 누락된 클립만 단일 16kHz WAV에서 다시 전사한다.
- [팀원 분류기](classifier/README.md)의 audEERING 성별 추정, HowRU 텍스트 감정, emotion2vec+ 음성 감정을 구분해 보여준다. 전사문이 없는 클립도 오디오 기반 성별 추정 결과를 그대로 유지하며, ASR 실패(`asr_failed`)와 빈 전사(`asr_empty`) 등 검수 사유를 한국어로 안내한다. 수동 구간은 원본 대사·성별 처리 후 감정 분석을 연결하며, 자동 배치와 동시에 실행될 때는 자원 충돌을 막기 위해 즉시 상태를 안내한다.
- 음성과 텍스트 점수를 50%씩 반영한다(`mean-v1`). 네 감정 외 합산 점수가 가장 높거나 동점이면 추천을 보류한다. 한쪽 감정 모델만 성공한 경우 통합 감정은 보류 상태로 유지하되 정상 모델 결과를 `참고(단독)`으로 구분해 보여준다.
- 동일 클립을 재분석해 다시 열어도 이미 사람이 저장한 `annotation.json`과 수동 `prelabels.json`은 보호하며, 미저장 자동 후보의 전사문·성별·감정이 서로 다른 실행 결과와 섞이지 않도록 일관되게 동기화한다.
- 후보를 선택하고 대사와 라디오 입력을 검토한 뒤 작성자 ID를 입력해 저장한다. 저장된 후보는 AI 결과와 사람의 선택을 함께 표시한다.

## 검수 화면 고도화 및 배치 통계

- **모델별 감정 확률 시각화 (`모델 상세 확률 보기`)**: 음성(`emotion2vec+ Base`), 텍스트(`HowRU-KoELECTRA`), 통합(`mean-v1 50:50`)의 5범주(`기쁨`, `분노`, `슬픔`, `중립`, `기타(Other)`) 확률을 가로 막대그래프와 퍼센트로 표시하고 1위 감정과 1·2위 점수 차(`%p`), 성별 예측 점수를 함께 보여준다. 실패·미설정 모델은 `0%`로 왜곡하지 않고 점수 없음으로 구분하며, 표시 점수는 softmax 확률 분포이지 실제 정답률(Accuracy)이 아님을 명시한다.
- **검수 후보 필터링 및 이동**: `전체 / 미검수 / AI 확인 필요 / 감정 불일치 / 분석 실패 / 저장 완료` 필터와 `이전 / 다음 / 다음 미검수` 이동, 사용자 선택형 `저장 후 자동 이동`, 실시간 검수 진행률을 제공한다. 필터링 상태에서도 원본 후보 인덱스와 `clip_id`를 그대로 유지한다.
- **배치 통계 대시보드 (`배치 통계 보기`)**: 현재 배치의 기본 진행 통계, 감정·성별 분포, 음성·텍스트 모델 간 일치율(양측 유효 기준), 검수 사유 빈도(중복 사유 다중 집계), 전사문 재사용률 및 Whisper 실행 건수, 단계별 평균 시간과 클립 누적/실측 전체 경과 시간을 구분해 보여준다(분모가 0인 항목은 `측정 불가`로 표시).
- **AI 추천과 검수자 확정 결과 비교**: 검수 화면을 열 때 실제로 표시된 AI 추천 스냅샷을 추적하여, 저장이 완료된 현재 배치 클립에 대해 음성·텍스트·통합 모델별 **검수자 확정 결과와의 일치율**(독립 정답 기반 Accuracy 아님), 추천 커버리지, 통합 추천 수정률을 계산한다. 추천 확인 이력이 없거나 수동 분석 후 저장된 클립은 임의로 연결하지 않고 집계에서 제외한다.

## 채널 수집

목표 검수 클립 수에 10을 입력하면 전달용과 검수 필요를 합쳐 새 클립 10개가 준비될 때까지 원본을 한 편씩 분석한다. 마지막 원본에서 더 나온 클립은 ‘추가 클립’으로 볼 수 있다. 최대 500개 탐색, 신규 다운로드는 목표의 10배(최대 500개)까지다. 개별 URL은 입력한 영상만 처리한다.

## 결과

- `data/team_mp4/` — 팀원 분석용 MP4
- `data/review_mp4/` — 추가 검수 후보
- `integrated/data/output/` — 원본 라벨링 결과

- `integrated/data/automation/` — 수집 작업별 모델 판단, 검수 사유 및 검수 시점 추천 추적 이력(`review_events/`)

모델, 비밀키, 영상, 작업 기록, 전사문, 라벨은 로컬에만 보관한다.

## 검증 현황 (현재 브랜치 기준)

- **자동화 테스트 검증 완료**: 단위·회귀·샌드박스 FastAPI 라우트·UI 상태 전이 테스트 총 260건 통과 (`integrated` 28건, `classifier` 63건, `tests` 168건 [FFmpeg 의존 8건 스킵], Node UI·클릭 경로 회귀 테스트 통과).
- **실환경 추가 검증 필요 (미검증)**: WSL2 Ubuntu 환경에서의 `EmoLabel-Assets.zip` 결합 설치(`install.sh --with-emotion`), 실제 모델 가중치 로드 및 실추론 End-to-End 동작, 실제 브라우저 화면 검수는 각 팀원의 WSL2 환경에서 추가 검증한다. 상세 절차는 [docs/TEAM_LINK.md](docs/TEAM_LINK.md)를 참고한다.
