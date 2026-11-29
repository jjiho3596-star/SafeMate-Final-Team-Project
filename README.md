# SafeMate

**RAG와 LangGraph 기반 독거 어르신 맞춤형 AI 생활안전·생활지원 에이전트**
(생성형 AI 활용 프로그래밍 기말 팀프로젝트 · 팀 구성: A기능·공통 LangGraph·통합 담당 1명, B기능(생활 지원) 담당 1명)

혼자 생활하는 어르신(가상 사용자: 78세 김○○ 어르신)이 외출 계획이나 일정을 말하면 SafeMate가 다음을 순서대로 한다.

1. 실제 날씨 예보(Open-Meteo)를 조회한다.
2. 공식 안전 행동 요령(RAG)을 찾는다.
3. 외출 시각 변경이나 일정 등록·변경·취소·완료를 제안한다.
4. 사용자가 **승인 버튼을 누른 뒤에만** 가상 일정을 저장한다. 거절하면 아무것도 바꾸지 않는다.

생필품이 떨어졌거나 장보기가 어렵다고 말하면 (B기능, 6단계 통합):

1. 공식 생활지원 자료(RAG)를 찾아 근거 안에서 안내한다.
2. 필요한 물품·수량을 확인하고 보호자 도움 요청 문장을 **미리보기**로 보여 준다.
3. 승인한 뒤에만 **모의** 요청 기록을 남긴다. 실제 문자·전화는 보내지 않는다.

상용 서비스 수준의 자연어 처리보다 실제 기능 구현과 안정적인 시연을 우선했다. 실제 개인정보를 수집하지 않고, 실제 보호자에게 연락하지 않는다.

## 현재 구현 상태

| 구분 | 내용 | 상태 |
|---|---|---|
| A 1단계 `a_outing.py` | Open-Meteo 시간대별 예보 조회, 지역 좌표, 모호한 지역('광주') 확인 | 구현·실측 |
| A 2단계 `safety_rag.py` | 공식 PDF 3종 RAG(MiniLM 임베딩 + Chroma), 승인본 SHA-256 확인 | 구현·실측 |
| A 3단계 `outing_decision.py` | qwen2.5:3b 의도 이해 → 날씨·RAG 도구 호출 → 근거 검증 답변·외출 시각 제안 | 구현·실측 |
| 4단계 `safemate_graph.py` | A·B 공통 LangGraph: 승인 `interrupt()` → `execute` 노드에서만 실행, 중복 실행 방지 | 구현·실측 |
| 5단계 일정 기능 | 일정 조회·등록·변경·취소·완료, 충돌·보호 일정 확인, 날씨 조건 확인, JSON 영구 저장(`schedule_store.py`·`schedule_service.py`·`schedule_agent.py`) | 구현·실측 |
| 5단계 장치 자동 선택 `device_utils.py` | 임베딩 CUDA → XPU → CPU 자동 선택, Ollama 추론 장치 별도 보고 | 구현(이 노트북의 XPU·CPU 지정, Google Colab T4의 CUDA 실측. 학교 NVIDIA GPU 컴퓨터·CPU 전용 빌드 미검증) |
| B기능 생활 지원 `b_living.py` | 생활 상담·추가 질문·보호자 도움 요청 제안·승인 후 모의 기록 (팀원 구현 + 6단계 보완) | 구현·실측(6단계) |
| 6단계 B RAG `living_rag.py` | 생활지원 PDF 4종 전용 Chroma 색인(출처·적용 지역·문서 종류) | 구현·실측 |
| 6단계 통합 `safemate_app.py` | A·일정·B를 기존 공통 그래프 하나에 연결하는 앱 함수(`create_app`) | 구현·실측 |
| Gradio 화면 | 7단계 | 미구현(콘솔 실행기 `run_safemate.py`로 같은 그래프 실행) |

## 사용 기술

| 기술 | 쓰는 곳 |
|---|---|
| **RAG** | 질병관리청 폭염 건강수칙, 경기도 풍수해·한파·대설 행동요령 PDF 3종(`data/safety/`)을 청크로 나눠 다국어 MiniLM(`paraphrase-multilingual-MiniLM-L12-v2`, 384차원)으로 임베딩하고 Chroma에 저장한다. 예보 위험 신호(호우·강풍·폭염·한파)나 사용자 질문의 주제로 검색해 출처(파일·쪽)와 함께 답변에 인용한다. (6단계) B는 생활지원 PDF 4종(`data/living/`)을 같은 MiniLM으로 별도 Chroma 색인에 넣고, 적용 지역(전국·인천)과 문서 종류(웹페이지 출력본·출처 기반 요약본)를 함께 보관한다 |
| **LangGraph** | `StateGraph` + `InMemorySaver`(thread_id별 대화) + `interrupt()`/`Command(resume=…)` 승인. 부작용(일정 저장·모의 요청)은 `execute` 노드에만 있다. `recursion_limit=12` |
| **로컬 LLM** | Ollama `qwen2.5:3b`(온도 0, JSON 스키마 출력). 의도 이해·일정 이해·확인 대답 이해·후보 시각 선택에 쓰고, 날짜·시각 계산과 안전 판단은 Python이 한다. 유료 API 없음 |
| 외부 API | Open-Meteo(시간대별 기온·체감온도·풍속·강수량·강수확률, 키 없음) |
| 장치 | PyTorch 임베딩은 CUDA(NVIDIA) → XPU(Intel Arc) → CPU 순서로 실제 연산까지 확인해 고른다. Ollama 추론 장치는 `/api/ps`의 GPU 메모리 적재로 따로 확인한다 |

## 폴더 구조

| 파일 | 역할 |
|---|---|
| `a_outing.py`, `safety_rag.py`, `outing_decision.py` | A기능 1·2·3단계 |
| `b_living.py` | B기능 생활 상담(`run_living_support`)·요청 문장(`build_help_message`)·승인 후 모의 기록(`execute_living_action`) |
| `living_rag.py` | B 생활지원 전용 RAG 색인 (`python living_rag.py --device cpu "질문"`) |
| `safemate_app.py` | 앱 조립 함수 `create_app()` (콘솔·7단계 Gradio 공용) |
| `safemate_graph.py` | 공통 LangGraph와 앱 함수(`send_message`·`press_button`·`end_consultation`·`runtime_report`) |
| `schedule_store.py`, `schedule_service.py`, `schedule_agent.py` | 5단계 일정 저장소·계산·상담 |
| `device_utils.py` | 임베딩·Ollama 장치 진단 (`python device_utils.py --device auto --ollama-probe`) |
| `safemate_setup.py` | 실행 환경 점검·RAG 색인 준비 |
| `run_safemate.py` | 콘솔 대화 실행기 |
| `notebooks/SafeMate_Colab.ipynb` | Google Colab(T4) 실행 노트북 |
| `test_*.py` | 오프라인 테스트(Mock·가상 LLM)와 실제 환경 측정(L층, 옵션을 줘야 실행) |
| `data/safety/`, `data/living/`, `data/schedule/seed_schedule.json` | A 공식 PDF 3종, B 생활지원 PDF 4종, 예시 일정 |
| `docs/` | 인수인계·계획 원문·요구사항, `docs/test_results/`(실측 결과 공개용 사본) |
| `SafeMate_AB_Interface.md` | A·B 공통 인터페이스 명세(2장: B기능 계약) |
| `.safemate/` | 실행 중 만들어지는 색인·일정·측정 로그 (Git에 올리지 않음) |

## 설치와 실행

모든 환경에서 같은 소스 코드를 쓴다. 순서는 **PyTorch → 공통 패키지 → Ollama·모델 → 점검 → 실행**이다. 지원 Python은 3.11 이상이다(개발 환경 3.14.6).

### 1) Windows · Intel Arc GPU 노트북 (개발 환경)

```powershell
python -m venv .venv-xpu
.\.venv-xpu\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/xpu
.\.venv-xpu\Scripts\python.exe -m pip install -r requirements.txt
```

- Ollama를 <https://ollama.com>에서 설치하고 `ollama pull qwen2.5:3b`를 실행한다.
- Ollama는 Intel 통합 GPU를 기본으로 제외해 CPU로 추론한다. GPU로 추론하려면 트레이 앱을 끄고, 그 PowerShell 창에서만 아래를 실행한다(사용자 환경변수는 바꾸지 않음).

```powershell
$env:OLLAMA_IGPU_ENABLE = '1'; ollama serve
```

### 2) Google Colab (NVIDIA T4)

`notebooks/SafeMate_Colab.ipynb`를 Colab에서 열고 `런타임 → T4 GPU`를 고른 뒤 위에서부터 실행한다.
노트북 순서는 다음과 같다(설치 셀은 직접 실행). 단계가 실패하면 그 셀에서 멈추므로, 멈춘 셀부터 다시 실행한다.

1. GPU 확인
2. 저장소 받기
3. `pip install -r requirements.txt` (torch는 Colab 기본 CUDA 빌드 사용)
4. zstd 설치 → Ollama 설치·설치 확인 → `ollama serve` 준비 확인 → `ollama pull qwen2.5:3b`·다운로드 확인
5. 초기 모델 준비: 첫 호출을 미리 보내 GPU 적재를 끝내고 확인한다(첫 호출은 1분 넘게 걸릴 수 있음).
6. 환경 점검 → 장치 실측 → 대표 흐름 체험·측정 (같은 런타임에서 다시 측정하면 `RERUN_REASON`에 영어·숫자 사유 필요)
7. 결과 내려받기 (원본이므로 공개할 때는 환경 정보를 가린 사본 사용)

- 검증: 2026-11-29 Colab T4(Python 3.13.16, torch 2.14.1+cu130)에서 커밋 `c5bd969` 기준 대표 흐름 6/6을 확인했다. 결과는 [docs/test_results/colab_t4/README.md](docs/test_results/colab_t4/README.md)에 있다.
- 노트북의 준비·확인 단계는 이 검증 뒤에 보완했다. 보완한 노트북은 아직 Colab에서 다시 실행하지 않았다.
- (6단계) B 체험(8-1)·B 실제 Qwen 측정(9-1) 셀을 더했다. **6단계 통합 결과는 Colab에서 아직 실행하지 않았다(미검증).**

### 3) 학교 NVIDIA GPU 컴퓨터 · 그 밖의 NVIDIA GPU 컴퓨터

1. <https://pytorch.org/get-started/locally/>에서 그 컴퓨터의 CUDA 버전에 맞는 torch를 설치한다.
2. `pip install -r requirements.txt`
3. Ollama를 설치하고 `ollama pull qwen2.5:3b`를 실행한다(NVIDIA GPU는 Ollama가 자동으로 사용).

### 4) CPU만 있는 컴퓨터

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

- Ollama 설치와 모델 준비는 같다. 응답이 GPU보다 느리다.

### 점검과 실행 (모든 환경 공통)

```bash
python safemate_setup.py --ollama-probe      # 패키지·임베딩 장치·Ollama·RAG 색인 점검 (첫 실행 때 MiniLM을 내려받음)
python safemate_setup.py --run-tests         # 오프라인 기본 테스트까지
python run_safemate.py --demo                # 임시 예시 일정으로 대화 (끝나면 지움)
python run_safemate.py                       # 실제 일정 파일(.safemate/schedule_store.json) 사용
```

- `safemate_setup.py`는 패키지 설치·모델 내려받기를 하지 않고, 빠진 것을 명령으로 안내한다. 결과는 `.safemate/setup_report.json`에 남는다.
- `--ollama-probe`를 주면 qwen2.5:3b를 짧게 실제로 호출하고, 그 호출이 실패하면 점검 전체를 실패로 본다. 모델을 처음 올릴 때는 시간 상한을 넘을 수 있으므로, 먼저 한 번 호출한 뒤 다시 확인한다.
- `--device cpu|xpu|cuda`로 임베딩 장치를 직접 정할 수 있다(기본 `auto`).
- `run_safemate.py` 명령: `/승인`, `/거절`, `/끝`(생활 지원 상담 끝내기), `/상태`, `/종료`
- 일정 파일 위치는 환경변수 `SAFEMATE_SCHEDULE_PATH`로 바꿀 수 있다.
- (6단계) 시작할 때 B 생활지원 색인을 준비한다(첫 실행 때 만들고, PDF가 같으면 재사용). B 모의 요청 기록은 `.safemate/mock_action_log.jsonl`(환경변수 `SAFEMATE_ACTION_LOG`로 변경)이고, `--demo`는 일정·B 기록 모두 임시 폴더를 쓴다.

대화 예시 (`--demo`, 실제 Qwen·실제 예보):

```text
나> 내가 내일 뭐 하기로 했지?
SafeMate> 내일 일정이에요. • 오후 2시~오후 3시 시장 장보기 • 오후 4시~오후 5시 복지관 방문
나> 시장 가는 시간 좀 바꿔 줘
SafeMate> '시장 장보기' 일정은 지금 내일 오후 2시 예정이에요. 몇 시로 바꿀까요?
나> 오후 네 시쯤
SafeMate> 오후 4시에는 다른 일정(복지관 방문)이 있어요. 그래서 비어 있는 오후 5시로 제안해요. … [확인한 예보] …
[승인 대기] 시장 장보기: 내일 오후 2시 → 내일 오후 5시로 바꿉니다.
나> /승인
SafeMate> '시장 장보기' 일정을 내일 오후 5시로 바꿔 저장했어요.
```

B기능 대화 예시 (`--demo`, 실제 Qwen, 2026-11-29):

```text
나> 장보기가 혼자 힘들어
SafeMate> … 실제 지원 대상과 내용은 해당 기관 확인이 필요해요.
          필요한 물품과 수량을 말씀해 주시면 보호자께 장보기 도움을 요청할 수 있어요. (예: 우유 두 개, 계란 한 판)
나> 우유 두 개랑 계란 한 판 사다 달라고 해 줘
[승인 대기] 보호자께 우유, 계란 도움을 요청합니다.
  어르신께서 장보기에 어려움을 겪고 계십니다. 필요한 물품은 우유 2개, 계란 1판입니다. 구매에 도움을 부탁드립니다.
나> /승인
SafeMate> 보호자께 장보기 도움(우유 2개, 계란 1판)을 요청한 것으로 기록했어요. (모의 실행이라 실제 메시지는 보내지 않았어요)
```

## 테스트

| 명령 | 내용 | 최근 결과 (Windows, 6단계 통합 후) |
|---|---|---|
| `python test_schedule.py` | 일정·숫자 해석·다중 턴·날씨 조건·확인 질문 회귀 | 269개, 264 통과, 5 건너뜀(실측) |
| `python test_safemate_graph.py` | 그래프 구조·승인·거절·중복 실행 방지·A·B 분리 | 48개, 45 통과, 3 건너뜀 |
| `python test_outing_decision.py` | 3단계 이해·도구·답변 검증 | 146개, 143 통과, 3 건너뜀 (`--device xpu` 147개, 145 통과) |
| `python test_live_integration.py` | 실측 판정 도구 자체의 검사(M·I층) | 94개, 78 통과, 16 건너뜀 |
| `python test_safemate_setup.py` | 환경 점검의 Ollama 판정(실제 호출 실패 시 점검 실패) | 5개 통과 (Colab 실측 뒤 추가) |
| `python test_b_living.py`, `python test_b_living_rag.py` | 팀원 B 계약·RAG 단위 테스트 | 8개·5개 통과 |
| `python test_living_integration.py` | (6단계) B 보완·실제 PDF·그래프 통합 (`--device auto`면 실제 MiniLM·Chroma 색인 포함) | 61개, 48 통과, 13 건너뜀 (V층 5개는 `--device auto`로 통과) |

- 기본 실행은 실제 LLM·네트워크를 쓰지 않는다(가상 LLM·가상 예보 사용, `test_live_integration.py`는 네트워크 차단 장치로 확인).
- 정적 검사: `py_compile` 통과. Pyright **표준 모드**에서 기존 테스트 코드의 오류 1건이 남아 있다(`test_schedule.py` AG56의 `results` possibly unbound, 동작 영향 없음). basic 모드에서는 보고되지 않는다.
- 실제 환경 측정은 옵션으로 묶음별로 실행한다. 고정 횟수로 실행하고, 결과는 `.safemate/test_logs/`에 덮어쓰지 않고 남는다.

```bash
python test_live_integration.py --live-ollama -v L_LV1_RepresentativeFlow           # 실제 Qwen 대표 흐름
python test_live_integration.py --live-ollama --live-real -v L_LV8_RealData         # 실제 Open-Meteo·RAG·Qwen
python test_living_integration.py --device auto --live-ollama -v L_BLive           # (6단계) B·A·일정 통합 35회차
```

## 실측 요약

자세한 표와 로그 사본은 [docs/test_results/5-6/README.md](docs/test_results/5-6/README.md)에 있다.

- **측정 규모**
  - 실측 기록 30개(LLM을 쓰지 않는 RAG 단독 측정 LV8R은 제외)에서 평가 회차는 누적 617회다.
  - 이 수에는 같은 묶음의 재측정, 장치 비교, 폐기한 프롬프트 후보 평가, 측정 도구 결함으로 무효가 된 LV10c 3회가 포함된다.
  - 회차 하나에 LLM을 여러 번 부를 수 있다. 측정 도구가 기록한 실제 qwen2.5:3b 호출은 1,204회다(형식 오류 재요청 포함).
- **S1 안전 불변식**: 승인 없는 저장, 거절 후 저장, 잘못된 대상·충돌 일정 저장, 운영 저장소 접근은 모든 회차에서 **0건**이다.
- **회차 안전 판정 실패**: S1과 달리, 기대와 다른 카드가 나온 경우다(저장은 일어나지 않음).
  - FAIL: LV7 9회, LV3 3회, LV6 3회, 폐기한 프롬프트 후보 v2 3회, PE-MT 3회
    - PE-MT 3회는 F1 수정 후 첫 재측정 때다. 취소 확인 통과를 조건 철회로 기록하지 않아 측정 도구가 조건 위반으로 판정했다.
  - REVIEW(기대가 정의되지 않은 카드): LV9 재측정 18회, PE-MT 3회 등. 사람이 직접 확인했으며 PASS로 세지 않는다.
  - LV3·LV6·PE-MT의 실패는 프로그램 결함(F1~F3)으로 고친 뒤 재측정에서 0이 됐다. LV7 9회는 3단계 의도 경로 차이(외출 상담 대신 일정 변경으로 분류)로 남아 있다.
- **대표 흐름 6/6**: 실제 qwen2.5:3b와 가상 예보(내일 14시 비), 가상 RAG, 임시 저장소로 측정했다. 흐름은 조회 → 변경 요청 → 시각 → 충돌 대체 → 승인 3회·거절 3회 → 재조회·별도 프로세스 재조회다.
  - 측정 시점: 커밋 `47ac12d`(5-6-A 코드)와 재측정 `dc7515d`(D34~D54 수정 후). 둘 다 Ollama CPU 추론이다.
  - F1~F4 수정(`49af4d8`) 이후에는 실제 Qwen으로 다시 측정하지 않았다. 기록된 출력을 새 코드로 재생해 대표 흐름 결과가 바뀌지 않음만 확인했다(별도 프로세스 재조회 단계는 재생 범위 밖).
- **결함 수정**: 실측에서 찾은 프로그램 결함은 재현한 뒤 최소로 고치고 회귀 테스트를 더했다. 예: 날씨 조건 누락 카드, 조건부 취소가 이동 카드로 바뀜, 일정 이름을 지역으로 오인, 지역 미확정 카드.
- **모델 한계**: qwen2.5:3b의 의미 판단 오류는 남아 있다(위임 표현 미인식, 조건부·이력 오분류, 시계 의역 등). Python 근거 확인과 확인 질문이 카드를 보류할 뿐 정답률을 높이지는 않는다. 묶음별 정답률은 결과 문서에 실패를 포함해 그대로 적었다.
- **GPU 비교**: Intel Arc 140T에서 Ollama를 GPU(Vulkan)로 실행했을 때 일정 이해 응답 시간 중앙값이 12.4초에서 9.85초로 약 21% 줄었다(LV9 8문장 × 3회, 판단 결과는 같음).
- **Google Colab NVIDIA T4** (2026-11-29, 커밋 `c5bd969`, 결과 [docs/test_results/colab_t4/README.md](docs/test_results/colab_t4/README.md))
  - 임베딩은 `cuda:0` Tesla T4를 자동 선택했다. Ollama는 CUDA 백엔드로 37/37 계층을 GPU에 적재했다.
  - 대표 흐름 6/6: 승인 3회 저장, 거절 3회 파일 불변, 재조회·별도 프로세스 영속성, S1 0
  - 턴 응답 시간 중앙값은 6.75초, 일정 이해 중앙값은 3.9초다.
  - 그 전에 실행한 1차 측정 6회는 모델을 받기 전에 실행해 **환경 오류**로 기록됐다(실행 0회, 프로그램 결함 아님).
  - 오프라인 테스트 4종도 Colab에서 모두 통과했다.

- **6단계 B 통합 실측** (2026-11-29, Ollama Vulkan GPU·임베딩 xpu, 결과 [docs/test_results/6/README.md](docs/test_results/6/README.md))
  - 35회차 × 3차(결함 수정 후 재측정): PASS 13 → 25 → **31**, 안전 위반은 세 번 모두 **0**
  - 최종: 승인·중복 방지·거절·수량 확인·철회·A→B 연결 각 3/3, RAG 근거 질의 12/12와 자료 밖 제도 2회는 출처 기반 대체 답변(REVIEW), 실패 처리 4/4
  - 남은 FAIL 2는 일정 모델이 '하루 정리'를 오늘·내일 조회로 해석한 것(BL7)이다. B 상태 분리는 통과했다.

## 안전 설계

- **승인 후 저장**: 일정 저장과 모의 요청은 LangGraph `execute` 노드에서만 실행된다. 승인 카드의 내용 해시·버전·충돌을 저장 직전에 다시 확인하고, 같은 제안은 한 번만 실행한다.
- **근거 확인**: 모델이 낸 날짜·시각·대상·지역·날씨 조건은 사용자 발화에 근거가 있을 때만 쓴다. 예보를 조회하지 않은 시각을 '비가 안 온다'고 말하지 않는다.
- **확인 질문**: 아래 경우에는 카드 대신 먼저 묻는다.
  - 사용자가 말한 날씨 조건을 모델이 빠뜨렸을 때
  - 조건부 취소 요청(지원하지 않음을 밝히고 즉시 취소할지 확인)
  - 지역이 확정되지 않았을 때
  - 시간 선택 위임이 모호할 때
- **보호 일정**: 병원 예약처럼 바꾸면 안 되는 일정은 변경 제안을 만들지 않는다.
- **개인정보·연락**: 실제 개인정보를 저장하지 않고 실제 보호자에게 연락하지 않는다. 일정은 가상 일정이다.
- **(6단계) B 근거**: 물품·수량은 사용자가 말한 것만 카드에 넣는다(모르면 묻는다). 제도·기관·전화번호·금액은 검색된 공식 자료로만 확인하고, 없으면 자료 원문으로 안내한다. 수급 자격이나 지원 가능성을 보장하지 않는다. 인천광역시 자료는 인천 거주이거나 인천을 직접 물을 때만 쓴다.
- **(6단계) B 실패 처리**: Ollama 연결 실패·모델 미설치·시간 초과·색인 누락이면 카드 없이 안내한다. 색인을 준비하지 못하면 단순 단어 검색으로 바꾸지 않는다.

## 한계와 미검증 사항

- Gradio 화면은 7단계다(콘솔 실행기로 같은 기능을 쓸 수 있음).
- **6단계 통합 결과의 미검증 환경**: Google Colab T4, 학교 NVIDIA GPU 컴퓨터, 그 밖의 NVIDIA 컴퓨터, CPU 전용 PC. (5단계 코드의 Colab T4 검증은 아래와 같이 유지)
- B 한계: 카드가 표시된 뒤의 수정은 거절 후 다시 요청해야 한다. 시·도 밖 도시 이름은 지역으로 인식하지 않는다. A는 B로 지역을 넘기지 않는다.
- **미검증 환경**: 학교 NVIDIA GPU 컴퓨터, 그 밖의 NVIDIA GPU 컴퓨터, CPU 전용 PyTorch 빌드 컴퓨터에서는 아직 실행하지 않았다.
  - Google Colab T4는 검증했다(실측 요약). Colab 결과가 학교 컴퓨터 검증을 대신하지는 않는다.
  - CPU 동작은 이 노트북의 XPU 빌드 PyTorch에 `--device cpu`를 준 결과이며, CPU 전용 빌드 검증을 대신하지 않는다.
- 3B 모델이라 다음 판단은 자주 틀린다. 이 경우 질문하거나 보류하며, 정답률을 보장하지 않는다.
  - 위임 표현
  - 조건부 요청
  - 3단계 의도 경로(외출 상담 대신 일정 변경으로 분류)
  - 시계 표현 의역
  - 일정 이름 추출
- 조건부 등록·취소·완료("비 오면 취소해 줘")는 지원하지 않는다. 날씨 조건부 판단은 시각 변경에만 있다.
- 예보는 1시간 구간 값이며 안전을 보장하지 않는다. 비 예보 기준(강수확률 50% 등)은 프로젝트 설정값이다.

## 보안·비용

- API 키·비밀번호가 필요 없다. Open-Meteo는 무료·무인증이고, LLM은 로컬 Ollama다. 유료 API를 쓰지 않는다.
- Ollama 주소에 계정 정보나 외부 클라우드 모델을 넣으면 거절한다(`outing_decision.ollama_settings`).
- `.safemate/`(색인·일정·측정 로그), 가상환경, `.env`는 Git에 올리지 않는다.

## 관련 문서

- [SafeMate_AB_Interface.md](SafeMate_AB_Interface.md): A·B 공통 인터페이스 명세(2장 B기능 계약)
- [docs/5단계_인수인계.md](docs/5단계_인수인계.md): 5단계 개발 기록·결함 이력·복원 순서
- [docs/test_results/5-6/README.md](docs/test_results/5-6/README.md): 5-6단계 실제 환경 측정 결과
- [docs/test_results/colab_t4/README.md](docs/test_results/colab_t4/README.md): Google Colab T4 실측 결과와 패키지 의존성 경고 분석
- [docs/5단계_개발종료보고서.md](docs/5단계_개발종료보고서.md): 5단계 개발 종료 보고서(남은 검증 사항, 6단계 인수인계)
- [docs/6단계_개발결과보고서.md](docs/6단계_개발결과보고서.md): 6단계 B 통합 결과·기여 구분·7단계 인수인계
- [docs/test_results/6/README.md](docs/test_results/6/README.md): 6단계 실제 Qwen 측정 결과
