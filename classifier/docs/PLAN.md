# 12월 22일 EmoLabel 분류 모듈 인계 계획

## 1. 구현 판단

기존 저장소의 emolabel-youtube/를 실행 기준으로 유지한다. 오늘은 새 저장소로 모든 코드를 옮기지 않고 분류 진입점을 별도로 추가해 공유한다. 팀 통합 때는 먼저 CLI로 연결한다.

| 기존 파일 | 확인한 기능 | 적용 방법 |
| --- | --- | --- |
| app/media.py | probe와 extract_wav16k | 클립 전체의 모노 16 kHz PCM 추출 |
| app/gender.py | audEERING wav2vec2와 실패 시 F0 대체 | 추정 연령 제외, F0 대체 시 보류 |
| app/emotion.py | 독립 실행기 호출과 agreement-v1 기본값 | mean-v1 환경 설정 확인 |
| tools/scored_emotion.py | HowRU KoELECTRA 및 emotion2vec+ Base | 기존 로컬 모델 환경 재사용 |
| app/emotion_scores.py | neutral, angry, sad, happy, other 매핑 및 평균 | other 질량 유지, 동점·other 최고 보류 |
| tools/check_emotion_connection.py | 실제 WAV와 전사문으로 연결 확인 | VERIFIED 여부와 정확도를 구분 |

## 2. 초기 추가본 인계 기록 (아래 4절이 최신 상태)

- [x] tools/classify_clips.py 추가. 폴더 재귀 처리, 전사문 선택 입력, JSON과 CSV 출력, 보류 및 오류 구분.
- [x] test_classify_clips.py에 전사 누락, 모델 불일치, 부분 실패, 성별 F0 대체 테스트 추가.
- [x] Python 3.12에서 GitHub로 읽은 관련 파일을 임시 환경에 구성하여 기존 32개와 신규 4개 테스트 통과. 전체 저장소 회귀 검사는 미실행.
- [x] 합성 음원을 포함한 영상, 동명 무음 트랙 미포함 영상, 손상 파일로 검사 모드 확인. checked 1, review 1, error 1.
- [ ] 기존 WSL 환경에서 실제 WAV와 전사문을 넣어 감정 연결 확인. 성별 결과의 engine이 f0-heuristic이 아닌지 별도 확인.
- [ ] 민영 님의 실제 클립으로 실행. 상대 경로와 결과 수 대조, JSON과 CSV 일치 확인. 전사문이 없으면 음성 후보만 제공한다.
- [ ] 검증한 변경 파일만 Git에 추가하고 팀원과 실행 명령 및 알려진 제약 공유.

## 3. 초기 성능 계획 및 통합 이후 평가

현재 감정 실행기는 요청마다 하위 프로세스를 실행하므로 모델 로딩과 순수 추론 시간을 분리 측정한다. 필요하면 상주 프로세스로 변경하고 같은 입력에서 분포가 유지되는지 비교한다. 이후 원본별로 평가 집합을 분리해 기존 50:50 평균과 품질 가중치 방식의 Macro F1, 추천 비율, 검수 시간을 비교한다. 대사 완결성 점수를 감정 신뢰도로 그대로 쓰지 않는다.

## 4. 2026-12-22 · 독립 분류기 완성 (사용자 작업 지시 범위)

- Git 확인: `feat/clip-classifier` 이미 활성, HEAD `95fc6db`; 추적 파일 diff 없음. 기존 추가 분류기 파일 및 다른 미추적 작업은 보존한다. 커밋·푸시 금지.
- 목표: 선정된 영상 폴더의 성별/감정 사전 분류. 수집, 선별, 웹 검수, 사람 확정 저장은 수정하지 않는다.
- `tools/classify_clips.py`: 입력 상대 경로 기반 전사 재사용, 누락 시 기존 Whisper 호출(실패 시 음성 후보·검수), CLI에서 mean-v1 고정, 유효 분포/성별 추정 계약 검사, 구체적 보류 사유와 단계별 시간, JSON/CSV 일관성 및 기존 출력 보호.
- `app/emotion.py`, `tools/scored_emotion.py`, 신규 `tools/emotion_worker.py`: 기존 기본 호출·점수 매핑 유지. 분류 CLI 전용 선택형 상주 실행기(`--reuse-emotion-models`), 기존 로컬 어댑터의 모델 재사용, 요청별 타임아웃 및 실패 격리. 새 런타임 의존성 없음. 실모델 메모리/속도 검증 전까지 기본은 기존 단건 실행기로 유지한다.
- `test_classify_clips.py`, `test_scored_emotion.py`, 신규 worker 테스트: 전사 경로, 평균 고정, 부분 실패/보류, 출력 보호/경로, 모델 캐시 및 프로토콜 검증. 기존 Python/Node 회귀 검사 실행.
- `CLASSIFIER_README.md`: 기존 WSL/Python 환경의 설치·실행, 환경 설정, 결과 설명, 모의와 실추론 검증 구분, 최적화 비교법.
- 완료 기준: 기존 코드 재사용 및 입력당 결과 1건, 유효한 두 모델 분포로만 50:50 평균, 누락·오류 보존, 사람 라벨 미변경, 자동 회귀 통과. 실제 세 모델 및 Whisper 연결은 실제 WSL 모델·클립에서 별도 확인한다.
- [x] 요구 파일 검토, 현재 브랜치 및 작업 보존 확인.
- [x] 자동 전사·평균 결합·입출력 보강.
- [x] 선택형 모델 재사용 및 단계별 소요 시간 기록. 실제 모델의 성능 이득은 미측정.
- [x] 신규 및 기존 자동 테스트. Windows Python 3.14.3 전체 186개(HTTP 7개, portability 7개, 리뷰 회귀 7개 포함), Node 15개 통과.
- [x] 실환경/실영상 분류 확인 (WSL2 Ubuntu Python 3.12.15, `check_emotion_connection` VERIFIED, 실제 클립 3건 제공 전사+Whisper 자동 전사 및 단건 vs `--reuse-emotion-models` `max_prob_diff=0.0` 완전 일치 확인).
- [x] [팀원 실행 안내](../../CLASSIFIER_README.md) 및 인계. Git 공유는 사용자 최종 승인 후 진행.

### 2026-12-22 (KST) · Antigravity · ECC 점검 결함 수정·문서 정비 및 WSL2 실환경 검증

- 단계·상태 — `verification-loop`·`ai-regression-testing`·`living-docs-governance`·`python-reviewer` 점검에서 발견된 상주 워커·어댑터·CLI 결함(HIGH 6건, 주요 MEDIUM)을 수정하고 회귀 테스트 7건 및 루트 [README.md](../../README.md) 모듈·문서 맵 등록, WSL2 Ubuntu 실환경·실클립 3건 단건/상주 비교 검증까지 완료했다.
- 변경 — `tools/emotion_worker.py`(`_discard`/`close` 파이프 종료 보호·스레드 join 순서·`nonzero_exit` 정합성·`invalidate()`), `app/emotion.py`(`_stop_tree` wait 타임아웃·`allow_nan=False`·UTF-8 surrogate 검증·워커 무효화 연동), `tools/scored_emotion.py`(`--serve` OS fd 1 격리·중복 키 거부·직렬화 안전 폴백·캐시 히트 `eval()`/RNG 초기화), `tools/classify_clips.py`(실패 상태 화이트리스트·`combined.elapsed_s` 보존·`audio_too_short` 구분·CSV `\t`/`\r`/`\n` 중화·symlink/surrogate 방어), `test_emotion_worker.py`·`test_classify_clips.py`·`test_scored_emotion.py` 회귀 테스트 7건, `README.md`·`PLAN.md`·`docs/HANDOFF_LOG.md`·본 문서 갱신.
- 검증 — Windows Python 3.14 186/186 PASS, Node 15/15 PASS. WSL2 Ubuntu(Python 3.12.15) `test_portability` 7/7 PASS, `unittest discover` **186/186 PASS(1.232s)** (`test_run_summary.py` 동일 17B 덮어쓰기 기존 플레이키 수정 및 `emolabel-youtube/.gitignore` `*.m4v` 추가 반영). 실제 클립 **20건**(제공 전사 10건+Whisper 10건): `check_emotion_connection` VERIFIED, `error: 0/20`, `review: 16/20 (80%)`, `ok: 4/20`, `gender.engine=audeering/wav2vec2-large-robust-24-ft-age-gender` 20/20 확인, 단건(`244.17s`, 최대 RSS `6,329.1 MB`) vs `--reuse-emotion-models`(`91.17s`, 최대 RSS `6,302.2 MB`) **2.68배 단축** 및 확률 분포 **완전 일치(`mismatches=0, max_prob_diff=0.0`)** 확인. 사람 정답 기준 정확도 평가는 별도 단계다.

### 2026-12-22 (KST) · Codex

- 단계·상태 — 독립 CLI 구현 및 전체 Windows 자동 회귀 완료. 실제 모델/영상 및 WSL 환경 확인은 대기.
- 변경 — `feat/clip-classifier` (`95fc6db`) 미커밋. 분류 CLI/테스트와 기존 감정 어댑터 선택형 상주 실행 지원 및 테스트, 분류 안내·지침·계획 갱신. 기존 수집·선별·웹 검수/저장 코드는 수정하지 않았다. 다른 미추적 작업을 보존했으며 커밋/푸시하지 않았다.
- 검증 — `python -m unittest discover` 179/179 PASS, `node --test test_review_ui.mjs test_boundary_playback.mjs` 15/15 PASS, CLI 도움말 확인. 모델 로딩 횟수·상주 프로토콜·타임아웃은 모의 런타임 및 테스트용 하위 프로세스로 검증했고 실제 추론/정확도/성능 수치는 확인하지 않았다. WSL 실행 시 `Wsl/E_ACCESSDENIED`, Windows `uv`, FFmpeg/ffprobe, torch/transformers/funasr 및 프로젝트 모델 디렉터리와 `data/local-emotion.env` 부재로 실제 영상 디코딩·모델 가중치/추론 검증 미실행. 기존 초기 추가본의 합성 영상 검사 기록과 이번 모의 결과는 별개이다.
- 다음 작업 — Windows 변경분을 기존 WSL Ubuntu 체크아웃의 다른 작업과 충돌하지 않도록 최신 코드로 동기화한 후, `cd emolabel-youtube && uv run python -m unittest -v test_portability && uv run python -m unittest discover -v` 실행. 실제 클립을 `data/clips`에 두고 `source data/local-emotion.env`(export 활성화) 후 `uv run python -m tools.classify_clips --input data/clips --output data/actual-01` 실행. 제공 전사와 자동 전사 모두 검증하고, 단건/상주 두 방식의 결과·시간·메모리를 대조한다. 확인 후 사용자에게 커밋 및 푸시 승인 요청.
