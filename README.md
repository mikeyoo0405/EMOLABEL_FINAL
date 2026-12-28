# EmoLabel · YouTube 발화 수집부터 멀티모달 감정 검수까지

YouTube 채널·URL에서 3~12초 한국어 발화 클립을 자동 수집·분할·검증하고, 음성·텍스트 멀티모달 AI로 성별과 감정을 사전 분석한 뒤 **웹 검수 화면에서 사람이 최종 라벨을 확정·저장**하는 **Human-in-the-Loop 감정 데이터셋 구축 파이프라인**입니다.

---

## 1. 전체 워크플로우 (End-to-End Pipeline)

다운로드(선행 프리페치) · 발화 추출 · AI 성별/감정 분류가 **스트리밍 파이프라인**으로 연결되어, 수집이 끝나기 전에도 준비된 클립부터 순차적으로 분석·표시됩니다.

```mermaid
flowchart TD
    A["1. 소스 탐색 및 다운로드 — YouTube Data API v3 · yt-dlp · 선행 프리페치"] --> B["2. 발화·장면 분할 및 전사 — Silero VAD · faster-whisper Turbo · PySceneDetect · FFmpeg"]
    B --> C["3. 시청각 품질 스크리닝 & 겹침 제거 — OpenCV YuNet · SpeechBrain ECAPA-TDNN"]
    C -->|"clip_ready 실시간 전달"| D["4. 멀티모달 AI 분류 — audEERING wav2vec2 · HowRU-KoELECTRA · emotion2vec+ (mean-v1)"]
    D --> E["5. 웹 검수 화면 및 배치 통계 — FastAPI · WaveSurfer.js · 모델 확률 시각화"]
    E --> F["최종 데이터셋 확정 — annotation.json · clip.mp4 · audio_16k.wav"]
```

---

## 2. 단계별 처리 과정 및 사용 기술

| 단계 | 역할 및 처리 내용 | 핵심 기술 / 모델 / 라이브러리 | 주요 모듈 |
| :--- | :--- | :--- | :--- |
| **1. 소스 수집** | 채널 영상 탐색(최대 500개) 및 다중 URL 등록, 홍보·예고편 제목 필터링, SHA-256 중복 제거, 제한된 동시 선행 다운로드(Prefetch), 선택형 720p H.264 고속 모드(세로 쇼츠 종횡비 보존) | `YouTube Data API v3`, `yt-dlp`, `SQLite` (단일 Writer) | `src/emolabel2/youtube/` |
| **2. 발화·장면 분할** | 16kHz 음성 구간 검출(VAD), 한국어 단어 단위 타임스탬프 전사, 카메라 움직임을 구분하는 장면 전환(하드컷·페이드) 탐지, 단어 경계 보존 3~12초 클립 추출 | `Silero VAD 6.2.3`, `faster-whisper 1.2.1` (`turbo` CT2 INT8), `PySceneDetect 0.7.3`, `FFmpeg / FFprobe` | `src/emolabel2/vad/`, `stt/`, `scene/`, `selector/` |
| **3. 품질 스크리닝 & 겹침 제거** | 얼굴 존재 여부 상주 검사, 입 움직임-음성 에너지 동기화 분석, 다중 화자 감지 시 무음 경계 기준 자동 분할, 분할된 부모 구간·겹침 구간 자동 제외(`deferred`), 클립 무결성 검증 | `OpenCV YuNet (ONNX)`, `SpeechBrain ECAPA-TDNN`, `FFprobe/FFmpeg` 검증 | `src/emolabel2/quality.py`, `screening.py`, `av_worker.py`, `pipeline.py`, `handoff.py` |
| **4. 멀티모달 AI 분류** | 추출 단계 전사문 재사용(누락 시 16kHz WAV에서 재전사), 오디오 기반 성별 추정, 텍스트·음성 감정 5범주 확률 추론 및 50:50 결합(`mean-v1`), 불확실/동점/4종 외 감정 자동 보류 및 단독 모델 참고 표시 | `audEERING wav2vec2-large-robust` (성별), `HowRU-KoELECTRA` (텍스트 감정), `emotion2vec+ Base` / `FunASR` (음성 감정), `StreamingClassifier` (파일 IPC 상주 워커) | `classifier/app/`, `classifier/tools/`, `integrated/team_link.py` |
| **5. 웹 검수 & 통계** | 원본 영상 파형 편집 및 구간 재생, 5범주 감정 확률 막대그래프 시각화, 상태별 필터링·저장 후 자동 이동·검수 폐기 안전 보관, 배치 통계 및 AI 추천 vs 검수자 확정 일치율 추적 | `FastAPI`, `Uvicorn`, `WaveSurfer.js`, Vanilla JS/CSS | `integrated/bridge.py`, `automation.py`, `analytics.py`, `automation.js` |

---

## 3. 주요 시스템 특징

### 스트리밍 파이프라인 및 CPU 오프라인 최적화
- **3단계 오버랩 처리**: 다음 영상 다운로드(Prefetch) · 현재 영상 발화 추출 · 추출 완료 클립의 성별/감정 분류(`StreamingClassifier`)가 순차 대기 없이 이어져 동작하며, 웹 화면에도 준비된 클립이 점진적으로 표시됩니다.
- **CPU 자원 최적화**: 코어 수에 맞춘 동적 스레드 할당(`EMOLABEL_STT_THREADS`, `EMOLABEL_CLASSIFY_THREADS`, `EMOLABEL_AV_THREADS`), `YuNet` 상주 워커(`--face-serve`), `handoff` 단일 풀디코딩 검증, 단계별 소요 시간 계측(`stage_timings_s`) 및 중단 시 완료 결과 보호(Checkpoint)를 지원합니다.
- **고속 수집 프로파일**: `EMOLABEL_PERF_PROFILE=fast` 실행 시 가로/세로(9:16 쇼츠) 종횡비를 유지한 채 짧은 변 720p H.264 우선 다운로드로 네트워크 및 영상 디코딩 비용을 절감합니다.

### 데이터 무결성 및 구간 중복 방지
- **구간 겹침 차단**: 화자 전환으로 분할된 자식 구간이 채택되면 기존 부모 구간을 `deferred (replaced_by_speaker_split)` 처리하고, 최종 전달 전 `_resolve_overlapping_selected()`로 중복 포함 구간을 제거합니다. 이미 사람이 확정(`accepted`)하거나 대사를 수정한 클립은 최우선으로 보호합니다.
- **오프라인·원본 보호**: 연구실 원본 21개 파일의 SHA-256 무결성 검증(`integrated/original_sha256.json`)을 유지하며, 재분석 시에도 이미 저장된 `annotation.json`과 수동 `prelabels.json`을 덮어쓰지 않습니다.

### 검수 화면 고도화 및 배치 통계
- **모델별 감정 확률 시각화 (`모델 상세 확률 보기`)**: 음성(`emotion2vec+ Base`), 텍스트(`HowRU-KoELECTRA`), 통합(`mean-v1 50:50`)의 5범주(`기쁨`, `분노`, `슬픔`, `중립`, `기타(Other)`) softmax 확률 분포와 1·2위 점수 차(`%p`), 성별 확률을 표시합니다.
- **검수 생산성 기능**: `전체 / 미검수 / AI 확인 필요 / 감정 불일치 / 분석 실패 / 저장 완료` 필터, `이전 / 다음 / 다음 미검수` 이동, `저장 후 자동 이동`, 불필요한 클립 안전 폐기 보관(Archive)을 제공합니다.
- **배치 통계 대시보드 (`배치 통계 보기`)**: 감정·성별 분포, 음성·텍스트 일치율, 검수 사유 빈도, 전사문 재사용률, 단계별 소요 시간과 함께 **검수 시점 AI 추천 스냅샷 vs 검수자 최종 확정 결과 일치율**을 집계합니다.

---

## 4. 설치 및 실행 (Ubuntu 22.04+ · WSL2 x86_64)

### 최초 설치
1. 연구실 원본과 모델 캐시가 포함된 `EmoLabel-Assets.zip`을 압축 그대로 저장소 루트(`install.sh` 옆)에 둡니다.
2. 아래 명령으로 설치 및 검증을 실행합니다.

```bash
bash install.sh --with-emotion
```

- 첫 설치 시 FFmpeg·`uv` 설치 및 오프라인 모델 검증 후 [검수 화면](http://127.0.0.1:8770)이 열립니다.
- 감정 모델 설치를 생략하고 수동 검수 환경만 구성하려면 `bash install.sh`를 사용합니다.
- 이미 설치한 환경에 감정 분류기만 추가하려면 아래 명령을 실행합니다.

```bash
export PATH="$PWD/.bootstrap/bin:$HOME/.local/bin:$PATH"
python3 scripts/setup_emotion.py
python3 scripts/setup_emotion.py --verify-only
```

### 일반 실행 / 고속 모드 실행
```bash
# 기본 모드 (원본 화질 유지)
bash start_integrated.sh

# 고속 수집 모드 (720p H.264 우선 다운로드 + 스트리밍 파이프라인)
EMOLABEL_PERF_PROFILE=fast bash start_integrated.sh
```

### YouTube Data API 키 등록 (채널 자동 탐색 시 필요)
1. [Google Cloud 콘솔](https://console.cloud.google.com/apis/library/youtube.googleapis.com)에서 **YouTube Data API v3**를 사용 설정하고 API 키를 발급합니다.
2. 아래 명령을 실행해 키를 입력합니다(입력 내용은 화면에 표시되지 않으며 `data/private/web-settings.json`에 로컬 전용으로 저장됩니다).

```bash
PYTHONPATH=src .venv-vad/bin/python -m emolabel2.web.local_settings
```
*(개별 영상 URL 입력 모드는 API 키 없이 사용할 수 있습니다.)*

---

## 5. 채널 수집 동작 기준

- 목표 검수 클립 수(예: `25`, `100`)를 입력하면 **전달용(`team_mp4`)과 추가 검수 필요(`review_mp4`)를 합쳐 목표 개수에 도달할 때까지** 채널 영상을 순차 분석합니다.
- 이미 다운로드된 영상은 SHA-256 검증을 거쳐 자동으로 건너뛰고 새 영상부터 이어서 수집합니다.
- 최대 탐색 500개, 신규 다운로드 상한은 목표의 10배(최대 500개)이며 마지막 원본에서 초과 생성된 클립은 ‘추가 클립’으로 보존됩니다.

---

## 6. 프로젝트 구조 및 산출물

```text
EMOLABEL_FINAL/
├── src/emolabel2/          # YouTube 수집, Silero VAD, Whisper Turbo STT, PySceneDetect, 품질·화자 스크리닝
├── classifier/             # audEERING 성별, HowRU 텍스트 감정, emotion2vec+ 음성 감정 분류기 (상세: classifier/README.md)
├── integrated/             # FastAPI 통합 서버(bridge.py), 스트리밍 자동화(automation.py, collect.py, team_link.py), 통계(analytics.py), UI
├── scripts/                # 모델 설치·해시 검증·환경 진단 스크립트
├── tests/                  # 추출·스크리닝·스트리밍·UI 회귀 테스트
├── docs/TEAM_LINK.md       # 오프라인 자산 재사용 및 검증 안내
└── data/                   # (로컬 전용, Git 미포함)
    ├── team_mp4/           # 정상 통과 MP4 클립
    ├── review_mp4/         # 추가 검수 필요 MP4 클립
    └── emolabel2.sqlite3   # 수집·분할·검증 메타데이터 DB
```

- **최종 검수 결과**: `integrated/data/output/<clip_id>/` (`annotation.json`, `prelabels.json`, `clip.mp4`, `audio_16k.wav`)
- **배치 작업 및 추적 로그**: `integrated/data/automation/` (`integrated-*.json`, `review_events/`)
- **보안 원칙**: 모델 가중치, API 키, 원본 영상, 전사문, 최종 라벨은 모두 로컬에만 보관하며 저장소에 포함하지 않습니다.

---

## 7. 모델 라이선스 및 검증 현황

- **사용 모델**: [HowRU-KoELECTRA](https://huggingface.co/LimYeri/HowRU-KoELECTRA-Emotion-Classifier) (MIT), [emotion2vec+ Base](https://huggingface.co/emotion2vec/emotion2vec_plus_base) (별도 모델 라이선스), `Silero VAD` ([라이선스](docs/licenses/SILERO_VAD.md)), `PySceneDetect` ([라이선스](docs/licenses/PYSCENEDETECT.md)). 가중치는 재배포하지 않으며 SHA-256 해시 및 실추론 검증 통과 시에만 로컬 환경(`classifier/data/local-emotion.env`)이 활성화됩니다.
- **자동화 테스트**: 추출·스크리닝·구간 겹침 방지·스트리밍 파이프라인·FastAPI 라우트·분류기·UI 상태 전이 단위/회귀 테스트 일체를 유지합니다. 실행 방법:

```bash
bash start_integrated.sh --test
```

상세한 오프라인 자산 구성 및 검증 절차는 [docs/TEAM_LINK.md](docs/TEAM_LINK.md)와 [classifier/README.md](classifier/README.md)를 참고하세요.
