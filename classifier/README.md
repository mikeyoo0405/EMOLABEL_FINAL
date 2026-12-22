# 분리 클립 성별·감정 분류기

팀원이 선별한 영상 클립 폴더를 받아 **웹 서버 없이 독립 CLI**로 실행한다. 기존 SKKU_Project의 모델과 설치 환경을 재사용한다. 영상 수집/선별, 입술·화자·얼굴·BGM 검사는 담당하지 않으며 원본 영상과 사람의 `annotation.json`을 수정하지 않는다.

## 1. 환경 준비 (WSL2 Ubuntu, Python 3.12, CPU)

- **권장 사양**: WSL2 Ubuntu, Python 3.12, FFmpeg, CPU 환경. 20건 실클립 일괄 처리 기준(Whisper + audEERING + HowRU + emotion2vec+ 동시 사용) 최대 메모리는 약 **6.3 GB RSS**이므로 **16 GB RAM 이상** 환경을 권장한다. 8 GB RAM 이하 장비에서는 `--no-asr` 또는 기본 단건 실행 모드를 권장한다.

공유 승인 및 브랜치 푸시 이후 저장소 접근 권한이 있는 팀원이 다음을 실행한다. 기존 설치 사용자는 모델 재다운로드 없이 최신 코드만 동기화하면 된다. 작업 중인 다른 체크아웃을 덮어쓰지 않는다.

```bash
git clone -b feat/clip-classifier https://github.com/mikeyoo0405/EMOLABEL_FINAL.git
cd EMOLABEL_FINAL/classifier
sudo apt update
sudo apt install ffmpeg git
# uv 설치: https://docs.astral.sh/uv/getting-started/installation/
uv sync --locked --python 3.12
uv run python -m app.gender
uv run python -m app.asr
```

기존 프로젝트의 [설치 및 최종 감정 모델 준비 절차](emolabel-youtube/README.md#최종-두-모델-howru--emotion2vec-base)를 따른다. 최초 모델 준비에는 인터넷과 충분한 디스크가 필요하다. 성별은 audEERING wav2vec2, 자동 전사는 faster-whisper의 기본 turbo 모델(CPU int8)이다.

HowRU-KoELECTRA와 emotion2vec+ Base는 기존 별도 Python 3.12 모델 환경(torch/torchaudio 호환 버전, transformers, safetensors, soundfile, funasr, setuptools, huggingface_hub)에서 실행한다. 모델 전체 스냅샷과 40자리 revision SHA를 준비한다. 모델 파일·환경 설정을 Git으로 옮기지 않는다. 아래 자리표시자를 실제 경로와 커밋 SHA로 바꿔 설정 파일을 생성한다.

```bash
uv run python -m tools.configure_emotion \
  --python /absolute/model-env/bin/python \
  --text-model /absolute/models/howru --text-revision '<TEXT_COMMIT_SHA>' \
  --audio-model /absolute/models/emotion2vec-plus-base --audio-revision '<AUDIO_COMMIT_SHA>' \
  --output data/local-emotion.env

# 이미 해당 장비에 생성했다면 재생성하지 않는다.
set -a
source data/local-emotion.env
set +a
```

기존 환경에만 있는 로컬 모델 절대 경로 및 Python 환경을 다른 장비에 그대로 적용하지 않는다.

## 2. 실행

영상과 전사문은 Git에서 제외되는 `data/` 또는 저장소 바깥에 둔다. 입력 폴더에는 확정·선별된 영상만 넣는다. 지원 확장자는 MP4, MOV, WEBM, MKV, M4V이며 하위 폴더도 순회한다. 다른 위치의 동명 파일을 서로 합치지 않는다.

```bash
# 모의 테스트 (모델이나 네트워크 없이 코드 계약 검증)
uv run python -m unittest -v test_portability test_emotion test_local_emotion test_scored_emotion test_classify_clips test_emotion_worker

# 디코딩 검사: 실제 모델 추론은 하지 않음
uv run python -m tools.classify_clips --input data/clips --output data/check-01 --check-only

# 누락된 전사문은 Whisper로 자동 생성한 뒤 음성·텍스트 감정 평균
uv run python -m tools.classify_clips --input data/clips --output data/run-01
```

팀원이 전사문을 제공하면 UTF-8 JSON 객체로 저장한다. 키는 **입력 디렉터리 기준의 상대 경로**이고, 구분자는 `/`이다. 다음과 같은 형식이며, 경로에 해당하는 전사문이 없거나 공백이면 Whisper를 사용한다. 중복 키 또는 입력에 존재하지 않는 키는 잘못 연결된 파일로 간주해 거부한다.

```json
{"video_001/clip_003.mp4":"오늘 정말 행복해."}
```

```bash
uv run python -m tools.classify_clips \
  --input data/clips --output data/run-02 --transcripts data/transcripts.json
```

Whisper를 사용하지 않으려면 `--no-asr`를 추가한다. 전사가 실패하거나 없는 경우 유효한 음성 감정 후보만 제시하고 수동 검수 대상으로 남긴다. 출력은 입력 폴더 밖의 **매번 새로운 경로**를 지정해야 한다. 기존 출력은 덮어쓰지 않는다.

## 3. 결과 계약

- `prelabels.json`: 입력 클립별 1건. `clip_path`, `gender`(음성 기반 추정), `audio`, `text`, `combined` 점수, `emotion`, `source`, `transcript_source`, `review_reasons`, 단계별 `timings_s`, `auto_accept: false`.
- `summary.csv`: 동일한 상대 경로 순서, 상태와 최종 제안, 검수 사유 및 총 처리 시간. 엑셀 호환 UTF-8 BOM. 수식으로 해석될 수 있는 파일명에는 작은따옴표를 붙인다.
- 성별 모델의 child 최고·저신뢰·F0 대체 결과는 `unknown`이다. 나이, 실제 대사, 절대 실행 경로, 예외 원문은 공유용 결과에 넣지 않는다. 음성 추정은 사람의 성별 정체성을 확정하지 않는다.
- 결합은 CLI에서 `mean-v1`로 고정된다. 유효한 HowRU의 텍스트 분포와 emotion2vec+ Base의 음성 분포에 각각 0.5를 곱한다. neutral / angry / sad / happy 외 점수는 other로 보존하며, other 최고·동점·모델 실패·점수 누락이면 결합 라벨은 비운다. 서로 다른 개별 라벨은 평균 제안을 제공하더라도 검수 사유로 남긴다.
- 음성 트랙 없음, 디지털 무음 등은 검수 후보이다. 이 검사는 실제 발화 존재나 영상 선정 품질을 보장하지 않는다.

| 상태 | 의미 |
|---|---|
| checked | 검사 모드에서 오디오 디코딩 성공 (AI 모델 미실행) |
| ok | 유효한 사전 제안, 추가 검수 플래그 없음 (사람 승인 아님) |
| review | 전사 누락/불확실성/모델 불일치/부분 실패/기타 검수 필요 |
| error | 디코딩 실패 또는 유효한 모델 결과 없음 |

한 건이라도 error이면 결과를 저장하고 종료 코드 1을 반환한다. 모델 실패 및 보류 사유는 JSON의 `reason` / `diagnostic`과 CSV의 `review_reasons`를 확인한다. 두 출력이 모두 생성되었는지 확인하고 사람이 검수한 결과만 최종 정답으로 사용한다.

## 4. 실제 모델 연결과 성능 확인

모델 체크포인트가 준비된 Ubuntu에서 실제 발화 영상 2개 이상을 사용한다. 전사문이 제공된 경우와 누락된 경우를 각각 포함한다.

```bash
# 실제 입력 영상 경로로 변경하고, 기존 WAV를 덮어쓰지 않는다.
ffmpeg -n -i data/clips/video_001/clip_003.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le data/sample.wav
uv run python -m tools.check_emotion_connection \
  --wav data/sample.wav --transcript '실제 발화 내용' --output data/connection-01.json

uv run python -m tools.classify_clips \
  --input data/clips --output data/actual-01 --transcripts data/transcripts.json
```

연결 확인기의 VERIFIED는 두 감정 모델의 실제 분포와 평균 결합의 계약이 유효하다는 뜻이지 사람 기준 정확도 검증이 아니다. 실제 클립 결과에서 다음을 추가 확인한다.

1. `gender.engine`이 `audeering/wav2vec2-large-robust-24-ft-age-gender`이고 유효한 3클래스 점수가 있다. F0·unknown만 보고 모델 성공으로 판단하지 않는다(정상 모델의 child/저신뢰 unknown은 성공일 수 있음).
2. `audio`, `text`의 model_id, revision, 5개 정규화 점수 및 상태를 확인한다. 두 분포를 확보했다면 `combined.weights`는 각각 0.5이며, other 최고나 동점 보류도 유효한 추론 결과일 수 있다.
3. 자동 전사가 필요한 행의 `transcript_source`가 whisper인지 확인하고 실제 대사와 비교한다.
4. 입력 파일 개수, JSON 행 수와 CSV 행 수가 같으며 원본·기존 검수 결과가 바뀌지 않았는지 확인한다.

### 선택형 감정 모델 재사용

기존 gender 및 Whisper는 같은 실행 프로세스에서 모델을 재사용한다. 기존 감정 실행기는 하위 프로세스마다 모델을 로딩하므로 여러 클립에서는 반복 비용이 발생한다. `--reuse-emotion-models`는 기존 `tools.scored_emotion` 로컬 어댑터만 모델별 상주 프로세스로 실행하여 성공한 모델을 재사용한다. 타임아웃·실패 시 해당 프로세스를 종료하고 이후 클립에서 다시 시작한다. 다른 사용자 지정 실행기는 기존 단건 모드로 실행한다.

```bash
# 동일한 입력/전사/환경으로 비교 (매번 다른 출력)
time uv run python -m tools.classify_clips --input data/clips \
  --output data/bench-cold --transcripts data/transcripts.json
time uv run python -m tools.classify_clips --input data/clips \
  --output data/bench-reuse --transcripts data/transcripts.json --reuse-emotion-models
```

모델별 `elapsed_s`는 전체 호출 시간(프로세스 시작 포함), `timings_s.model_load`는 어댑터 내 로딩 시간, `timings_s.inference`는 추론 함수 수행 시간이다. 캐시 적중은 model_load=0으로 기록한다. 로딩/추론 외 시간에는 런타임 import, 전처리, 프로세스·통신 등이 포함된다. 두 실행에서 유효 결과 수·라벨·분포(부동소수점 허용 오차)를 확인한 다음 시간과 메모리 사용량을 비교한다. WSL2 20건 실클립 비교에서는 단건 `244.17s`(최대 RSS `6.33 GB`) → 상주 `91.17s`(최대 RSS `6.30 GB`, 확률 최대 오차 `0.0`)를 확인했으며, 16 GB+ 환경에서 여러 클립을 처리할 때 `--reuse-emotion-models` 사용을 권장한다.

### 팀원 프로그램과의 연동 방법

1. 팀원의 수집·구간 분리·품질 선별(입술·화자·얼굴·BGM) 단계를 통과한 최종 클립 폴더(예: 저장소 루트의 `../data/team_mp4`)를 그대로 입력으로 지정한다.
2. 선별 단계에서 확보한 전사문이 있으면 입력 폴더 기준 상대 경로(`/` 구분)를 키로 하는 UTF-8 JSON 파일을 선택적으로 전달한다(`--transcripts`). 누락된 클립은 자동으로 Whisper 전사를 수행한다.
3. 분류기 실행 후 생성된 `prelabels.json`(상세 확률·보류 사유·단계별 시간)과 `summary.csv`(요약·검수 우선 필터링)를 팀원 후처리·검수 단계로 넘긴다. 원본 클립과 기존 `annotation.json`은 수정하지 않는다.

```bash
# EMOLABEL_FINAL 루트의 data/team_mp4/ 연동 예시 (classifier/ 기준)
uv run python -m tools.classify_clips \
  --input ../data/team_mp4 \
  --output ../data/classifier_out \
  --reuse-emotion-models
```

## 5. 검증과 공유

```bash
uv run python -m unittest -v test_portability
uv run python -m unittest discover -v
node --test test_review_ui.mjs test_boundary_playback.mjs
```

현재 검증 및 제한 사항은 [분류기 계획](docs/PLAN.md)을 확인한다. 팀원이 받는 것은 코드와 실행문서뿐이며 모델 가중치, 로컬 환경 설정, 연구 영상·전사·실행 결과는 별도 승인된 공유 경로로 전달한다.
