# 수집 → 분류 → 검수 연결안

기준 커밋 8850503. 분류기와 연구실 원본은 수정하지 않는다. 비교할 때는 동일한 MP4와 전사문을 사용한다.

## 실행

- 새 설치는 README대로 자산 ZIP을 준비한 뒤 `bash install.sh --with-emotion`을 실행한다. 기존 팀 설치에서는 `python3 scripts/setup_emotion.py` 실행 후 `bash start_integrated.sh`로 시작한다.
- Ubuntu 기본 주소는 http://127.0.0.1:8770 이다. 필요하면 `EMOLABEL_TEAM_PORT=8771 bash start_integrated.sh`로 변경한다. '설정됨'은 설정과 파일 존재 여부를 뜻한다.
- 자동 수집 → 영상 URL 또는 채널 → 영상 가져오기. 분석 후 후보를 누르고 대사·성별·감정을 직접 확인한다. 직접 구간을 추출하면 기존 ASR과 성별 결과에 팀 감정 분류만 연결한다. 수동 구간의 감정 제안은 화면에서만 표시한다. 사람이 작성자 ID를 입력하고 직접 저장한다.
- 분류기 설정이 없으면 감정은 미확정으로 남는다. 실제 모델 연결은 분류기 README의 check_emotion_connection으로 확인한다. 설정 전에 완료한 작업은 자동 재분석하지 않는다.

## 모델 설치와 재검증

- 설치기는 [HowRU 0725960](https://huggingface.co/LimYeri/HowRU-KoELECTRA-Emotion-Classifier/tree/072596063415c754b5661ab2bdda7afa10eca726)와 [emotion2vec+ Base b318240](https://huggingface.co/emotion2vec/emotion2vec_plus_base/tree/b318240bfe67db81a8c572ecb37ce9c3759b81c9)에서 지정된 파일만 받아 SHA-256을 검증한다. CPU PyTorch는 공식 CPU 인덱스, 나머지 의존성은 PyPI에서 설치한다.
- 모델이 이미 있으면 `python3 scripts/setup_emotion.py --bundle /path/to/TeamModels`를 사용한다. 해당 폴더의 `text/`와 `audio/`에 고정 버전 파일이 있어야 하며 `audio/example/test.wav`도 필요하다. 모델 파일만 로컬에서 가져오며 Python 패키지 최초 설치에는 인터넷이 필요할 수 있다.
- 설치 후 `python3 scripts/setup_emotion.py --verify-only`는 다운로드 없이 파일 해시와 추론을 재검사한다. VERIFIED는 별개의 한국어 예문과 공식 예제 음성을 이용한 실행 및 점수 형식 검사다. 동일 발화에 대한 분류 정확도 평가는 별도다.
- 설정은 `classifier/data/local-emotion.env`에 보관한다. 자동 설치기는 다른 환경의 설정을 덮어쓰지 않는다. 기존 [수동 설정](../classifier/README.md)은 그대로 사용할 수 있다. 외부 환경에서 설정한 EMOLABEL_EMOTION_TEXT, EMOLABEL_EMOTION_AUDIO가 파일보다 우선한다.
- 해시가 다르면 설치가 중단된다. 원본 파일을 보존하고 체크포인트 버전과 파일 구성을 확인한다. 감정 모델 없이 검수하려면 `bash install.sh` 또는 이미 설치된 환경의 `bash start_integrated.sh`를 실행한다.

## 비교 항목

- 이번 작업의 전달용·검수용 후보만 대상으로 한다. 추출 프로세스 종료 후 웹 환경의 Python으로 별도 CPU 프로세스를 한 번 실행한다. 두 app 패키지를 분리하고 팀원의 predict 및 EmotionWorkers를 사용한다.
- 같은 실행의 자동 전사문만 전달한다. 비어 있으면 해당 클립에만 ASR을 시도한다. 모델별 결과와 오류는 integrated/data/automation 아래 작업 JSON에 보관한다. 원본 prelabels.json에는 기존 ASR·성별·QC 구조를 유지한다. 추출 전사문에는 클립 기준 단어 시각이 없어 segments를 비운다.
- SHA-256이 같은 MP4만 검수 폴더로 복사하고 16kHz WAV를 생성한다. 분류 실패 시 수동 입력이 가능하다. 승인된 구간, 다른 MP4, 불완전한 기존 폴더는 덮어쓰지 않는다. 자동 후보 목록에서 다시 열어도 확정 전까지 annotation.json을 만들지 않는다.
- 불일치 시 두 모델의 평균 제안과 불일치 표시를 함께 확인한다. 사람이 선택한 값은 원본 저장 API로만 확정한다.
- 검수 비교 시 후보 수, 전사 재실행 건수, 성별·감정 미확정 수, 오분류, 후보별 timings_s, 사람이 수정한 값과 저장된 네 파일을 확인한다.

## 테스트 (설치 후 저장소 루트)

```bash
PYTHONPATH=src .venv-vad/bin/python -B -m unittest discover -s tests
bash start_integrated.sh --test
(cd integrated && .venv/bin/python -B -m unittest test_team_link)
(cd classifier && ../integrated/.venv/bin/python -B -m unittest discover)
node tests/test_integrated_ui.cjs
```
