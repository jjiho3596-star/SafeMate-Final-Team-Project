# Google Colab NVIDIA T4 실제 환경 검증 (공개용 사본)

- 측정일: 2026-11-29 (KST)
- 방법: 사용자가 [notebooks/SafeMate_Colab.ipynb](../../../notebooks/SafeMate_Colab.ipynb)를 Colab T4 런타임에서 실행. 실행한 노트북은 `c5bd969`의 노트북에 사용자가 설치 셀의 zstd 설치·`which ollama`를 더한 버전이다(Colab에서 저장한 커밋 `4eb1896`).
- 코드: 두 측정 기록 모두 커밋 `c5bd969`, 작업 트리 변경 없음(`dirty_paths` 비어 있음)
- 환경: Linux, Python 3.13.16, PyTorch 2.14.1+cu130, LangGraph 1.2.24, Ollama `qwen2.5:3b`, NVIDIA Tesla T4(VRAM 14.6GiB, compute 7.5, 드라이버 13.0)
- 이 결과는 이 노트북(Windows, Intel Arc 140T)의 5-6 측정과 장치가 달라 [5-6 결과](../5-6/README.md)와 합치지 않는다.

## 공개 파일과 로컬 보존 파일

| 구분 | 파일 | 처리 |
|---|---|---|
| 공개 (`logs/`) | `5-6_LV1_20261129_024618_a3068b.txt`, `5-6_LV1_20261129_030046_4988b1.txt` | 원본과 바이트 동일(식별 정보 없음) |
| 공개 (`logs/`) | `setup_report_public.json` | 원본 `setup_report.json`에서 Python 실행 경로만 `<python>`으로 바꿈 |
| 공개 (`logs/`) | `ollama_serve_excerpt.txt` | 원본 서버 로그 중 GPU·백엔드·모델 적재·API 요청 상태 줄 86줄만 발췌. 장치 주소·모델 파일 경로·모델 해시·내부 포트를 `<…>`로 가림 |
| 로컬 보존만 | LV1 JSONL 2개, `setup_report.json`, `ollama_serve.log` 원문 | `.safemate/test_logs/remote/colab_t4_20261129/`(Git 제외) |

- 원본·사본 SHA-256: [SHA256SUMS.txt](SHA256SUMS.txt) (1부 공개 사본, 2부 로컬 보존)
- 6개 원본 파일에는 사용자 이름·이메일·인증 정보·사용자 발화가 없었다. 환경 식별 정보는 서버 로그(장치 주소·경로·내부 포트)에만 있었다.

## 결과

| 항목 | 결과 | 근거 |
|---|---|---|
| 1차 대표 흐름 LV1 `024618_a3068b` | **환경 오류 6/6**(실행 0회, S1 0) | 시작 조건에서 `model_installed: False`. 서버 로그에 `/api/chat` 404 ×4(17:46:14 UTC)가 있고, 모델 다운로드는 그 뒤(17:49:52~17:50:10)다. 모델을 받기 전에 측정 셀을 실행한 것으로, 프로그램 결함이 아니다 |
| 2차 대표 흐름 LV1 `030046_4988b1` | **6/6 성공** | 승인 3회 저장 3/3, 거절 3회 파일 불변 3/3, 재조회 6/6, 새 저장소 객체·별도 프로세스 영속성 6/6, S1 0, 측정 도구 오류 0, 운영 저장소·보호 파일 불변. `--rerun-reason`과 이전 기록(1차) 목록이 남아 있다 |
| 2차 응답 시간 | 턴 중앙값 6.75초(최대 11.4), 일정 이해 중앙값 3.9초, 3단계 이해 중앙값 2.9초, 첫 호출 6.8초 | 로그 summary |
| 임베딩 장치 | auto → `cuda:0` Tesla T4, 384차원 | setup_report |
| Ollama 추론 장치 | CUDA 백엔드, 37/37 계층 GPU 적재(두 번의 적재 모두), `gpu_memory_full`(size = size_vram 2.41GB), `ollama ps` 100% GPU | 서버 로그: `inference compute … library=CUDA … description="Tesla T4"`, `load_backend: loaded CUDA backend`, `offloaded 37/37 layers to GPU`, `CUDA0 model buffer size = 1834.83 MiB` |
| RAG 색인 | 31청크, 승인본 PDF 3종 일치, 장치 `cuda:0` | setup_report |
| 오프라인 테스트 | test_schedule 269/264/5, test_safemate_graph 48/45/3, test_outing_decision 146/143/3, test_live_integration 94/78/16 | setup_report `--run-tests` |
| 패키지 | `requirements.txt` 검증 버전과 모두 일치(filelock은 범위 안의 4.2.7) | setup_report |

## 발견한 문제와 처리

- **환경 점검 판정 불일치**
  - 무엇이 어긋났나: setup_report의 Ollama 항목과 전체 점검은 '통과'였다. 그런데 `--ollama-probe`의 실제 호출은 실패했다(`verdict.ok=false`, `llm_unavailable`).
  - 실패한 이유: 서버 로그를 보면 모델 적재에 57.85초가 걸렸고, 첫 응답까지 늦어져 첫 `/api/chat`이 2분 시간 상한에서 500으로 끝났다.
  - 판정 쪽 원인: `safemate_setup.py`가 서버 실행·모델 설치만 보고 통과를 정했다.
  - 수정: 실제 호출을 요청했으면 호출 성공까지 확인하고, 실패 상태와 걸린 시간을 보고서에 남기도록 고쳤다. 회귀 테스트는 `test_safemate_setup.py`(ST01~ST05)다.
  - 이 수정 뒤 Colab에서 다시 실행하지는 않았다.
- **노트북 순서 빈틈**: 모델을 받기 전에 측정 셀을 실행할 수 있었다. 노트북을 다음과 같이 보완했다(보완 후 Colab 재실행은 아직 하지 않음).
  - zstd 사전 설치
  - Ollama 설치·서버 준비·모델 다운로드를 확인하고, 실패하면 멈춤
  - 첫 호출을 미리 끝내는 초기 모델 준비
  - 준비가 끝나기 전에는 점검·측정을 실행하지 않음
  - 재측정 사유 안내
- **재측정 사유 문자 깨짐**: 2차 기록의 `rerun_reason`(한국어)이 Colab 셸에서 깨진 문자로 저장됐다. 노트북에서 UTF-8 실행 설정을 넣고 사유를 영어·숫자로 쓰도록 안내한다.

## 패키지 의존성 충돌 경고 분석

- `pip install -r requirements.txt` 셀에서 pip가 의존성 충돌 경고를 냈다. 아래는 사용자가 설치 화면에서 확인한 항목의 요약이다. 경고 원문 전체와 Colab 기본 패키지의 정확한 버전·요구 범위는 받지 못했다.
- SafeMate 쪽 원인은 이 노트북(Windows)의 같은 검증 버전 설치에서 `importlib.metadata`로 의존성을 따라가 확인했다.
- 결론: 충돌은 모두 Colab에 미리 설치된 패키지(SafeMate가 쓰지 않음)의 요구 범위와 SafeMate 검증 버전 사이에서 났다. SafeMate가 쓰는 패키지는 모두 검증 버전으로 설치됐다.

| Colab 기본 패키지 → 충돌 대상 | SafeMate 쪽 원인 (검증 버전 기준) | 현재 SafeMate 기능 영향 | 향후 Gradio 통합 영향 |
|---|---|---|---|
| google-colab → requests | `langchain-community 0.4.2`가 `requests>=2.32.5`를 요구해 requests가 바뀜 | 영향 없음. SafeMate는 google-colab을 쓰지 않는다. 노트북의 결과 내려받기(`google.colab.files`)도 정상 동작했다 | 낮음. Colab 노트북 기능에만 해당 |
| gradio-client → huggingface-hub | `transformers 4.57.6`이 `huggingface-hub<1.0,>=0.34.0`을 요구(설치 0.36대) | 영향 없음. MiniLM 내려받기·색인·검색 정상(RAG 31청크, 테스트 통과) | **높음.** Gradio를 붙이면 gradio-client가 이 huggingface-hub 범위와 맞는지 확인해야 한다 |
| gradio → huggingface-hub, pillow | huggingface-hub는 위와 같음. `pdfplumber 0.11.11`이 `Pillow>=13.0.0`을 요구 | 영향 없음. 지금은 gradio를 쓰지 않는다(requirements에 없음, 이 노트북에는 미설치) | **높음.** Colab 기본 gradio를 그대로 쓰면 huggingface-hub·pillow 요구 범위와 충돌한다. 6단계에서 SafeMate 검증 버전과 맞는 gradio 버전을 정해 함께 검증해야 한다 |
| tweepy → oauthlib | `chromadb` → `kubernetes`가 `oauthlib>=4.0.0`을 요구 | 영향 없음. tweepy를 쓰지 않는다 | 없음 |
| diffusers → huggingface-hub | gradio-client와 같은 원인(transformers의 huggingface-hub<1.0) | 영향 없음. diffusers를 쓰지 않는다 | 없음(Gradio와 무관) |
| google-adk → opentelemetry-api, opentelemetry-sdk | `chromadb 1.5.9`가 opentelemetry-api·sdk를 요구(이 노트북 설치 1.45.2) | 영향 없음. google-adk를 쓰지 않는다 | 없음 |

- 현재 기능에 영향이 없다는 근거는 모두 같은 Colab 런타임의 결과다.
  - setup 패키지 점검: 검증 버전과 모두 일치
  - 오프라인 테스트 4종 통과
  - 임베딩 `cuda:0`, RAG 색인 31청크
  - 대표 흐름 LV1 6/6
- **처리**: `requirements.txt`와 `safety_rag.RAG_PACKAGES`의 검증 버전은 바꾸지 않는다.
  - Gradio 관련 의존성(huggingface-hub·pillow와 gradio·gradio-client 버전)은 6단계 Gradio 통합 때 해결하고 검증한다.
  - 그 밖의 경고는 SafeMate 실행과 무관해 기록만 남긴다.

## 아직 검증하지 않은 환경

- 학교 NVIDIA GPU 컴퓨터, 그 밖의 NVIDIA GPU 컴퓨터, CPU 전용 PyTorch 빌드 컴퓨터
