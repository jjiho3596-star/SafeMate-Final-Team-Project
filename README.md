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
| 5단계 장치 자동 선택 `device_utils.py` | 임베딩 CUDA → XPU → CPU 자동 선택, Ollama의 GPU 메모리 적재 별도 보고 | 구현(이 노트북의 XPU·CPU 지정, 5단계 코드로 Google Colab T4의 CUDA 실측. 현재 버전의 Colab·학교 NVIDIA GPU 컴퓨터·CPU 전용 빌드 미검증) |
| B기능 생활 지원 `b_living.py` | 생활 상담·추가 질문·보호자 도움 요청 제안·승인 후 모의 기록 (팀원 구현 + 6단계 보완) | 구현·실측(6단계) |
| 6단계 B RAG `living_rag.py` | 생활지원 PDF 4종 전용 Chroma 색인(출처·적용 지역·문서 종류) | 구현·실측 |
| 6단계 통합 `safemate_app.py` | A·일정·B를 기존 공통 그래프 하나에 연결하는 앱 함수(`create_app`) | 구현·실측 |
| 7단계 Gradio 화면 `app.py` | PC 웹 화면에서 대화·승인·일정·도움 요청 기록·근거 확인. 화면(`.venv-ui`)과 백엔드(`.venv-xpu`)를 나누고 파이프로 연결 | 구현. 자동 테스트와 화면 확인을 함(7단계에서는 화면과 실제 Qwen을 함께 점검하지 않았고, 8단계에서 점검함) |
| 7단계 실사용 결함 수정 | BUG-01~09 처리와 실제 Qwen 집중 검증 | 9건을 처리했으나 일부 안전·기능 한계가 남음. **BUG-02(외출 준비물 답변)는 미해결** ([보고서](docs/7단계_개발결과보고서.md)) |
| 8단계 설치·실행기·웹 종료 | 동의 기반 설치, 바탕화면 실행, 전용 Ollama 자동 시작, GPU 추론 확인, 브라우저 자동 실행, 웹 화면의 프로그램 종료 | Windows 11·Intel Arc 140T에서 실행과 정상 종료를 확인함. 일부 설치 경로와 다른 환경은 미검증 |
| 8단계 실제 앱 통합 점검 | 시나리오 8개와 직접 점검 7개, B 도움 요청 오류와 물품 단위 수정 | **PASS·FAIL·REVIEW·미확인이 함께 있음**([보고서](docs/8단계_개발결과보고서.md) 3장). 단위 수정은 실제 앱에서 확인하지 않음 |

## 사용 기술

| 기술 | 쓰는 곳 |
|---|---|
| **RAG** | 질병관리청 폭염 건강수칙, 경기도 풍수해·한파·대설 행동요령 PDF 3종(`data/safety/`)을 청크로 나눠 다국어 MiniLM(`paraphrase-multilingual-MiniLM-L12-v2`, 384차원)으로 임베딩하고 Chroma에 저장한다. 예보 위험 신호(호우·강풍·폭염·한파)나 사용자 질문의 주제로 검색해 출처(파일·쪽)와 함께 답변에 인용한다. (6단계) B는 생활지원 PDF 4종(`data/living/`)을 같은 MiniLM으로 별도 Chroma 색인에 넣고, 적용 지역(전국·인천)과 문서 종류(웹페이지 출력본·출처 기반 요약본)를 함께 보관한다 |
| **LangGraph** | `StateGraph` + `InMemorySaver`(thread_id별 대화) + `interrupt()`/`Command(resume=…)` 승인. 부작용(일정 저장·모의 요청)은 `execute` 노드에만 있다. `recursion_limit=12` |
| **로컬 LLM** | Ollama `qwen2.5:3b`(온도 0, JSON 스키마 출력). 의도 이해·일정 이해·확인 대답 이해·후보 시각 선택에 쓰고, 날짜·시각 계산과 안전 판단은 Python이 한다. 유료 API 없음 |
| 외부 API | Open-Meteo(시간대별 기온·체감온도·풍속·강수량·강수확률, 키 없음) |
| **Gradio** | 6.32.0. 이 컴퓨터(`127.0.0.1`)에서만 여는 PC 웹 화면이다. 공유 링크와 공개 API는 쓰지 않는다. 패키지 충돌을 피하려고 백엔드와 다른 가상환경에 설치하고, 백엔드와는 표준 입출력 파이프(JSON Lines)로 통신한다 |
| 장치 | PyTorch 임베딩은 CUDA(NVIDIA) → XPU(Intel Arc) → CPU 순서로 실제 연산까지 확인해 고른다. Ollama는 다음 두 가지 방법으로 따로 확인한다.<br>① **메모리 적재 확인**(5단계 `device_utils.py`·`safemate_setup.py`): `/api/ps`로 모델이 GPU 메모리에 있는지만 본다. **실제 GPU 추론을 확인한 것은 아니다.**<br>② **실제 GPU 추론 확인**(8단계 실행기): G1 선택된 장치, G2 모든 층의 GPU 적재, G3 GPU 메모리 적재, G4 답을 만드는 동안의 GPU 사용 증가를 모두 확인한다. G5로 임베딩 장치도 확인한다. `app.py`나 콘솔을 직접 실행하면 ②는 하지 않는다 |

## 폴더 구조

| 파일 | 역할 |
|---|---|
| `a_outing.py`, `safety_rag.py`, `outing_decision.py` | A기능 1·2·3단계 |
| `b_living.py` | B기능 생활 상담(`run_living_support`)·요청 문장(`build_help_message`)·승인 후 모의 기록(`execute_living_action`) |
| `living_rag.py` | B 생활지원 전용 RAG 색인 (`python living_rag.py --device cpu "질문"`) |
| `safemate_app.py` | 앱 조립 함수 `create_app()` (콘솔·7단계 Gradio 공용) |
| `app.py` | 7단계 웹 화면 실행 진입점(백엔드를 자식 프로세스로 시작하고 종료할 때 정리) |
| `install_safemate.cmd`, `install_safemate.ps1`, `safemate_install.py` | 8단계 설치 프로그램(항목마다 용량을 보여 주고 동의한 것만 설치) |
| `safemate_launcher.py`, `safemate_runtime.py` | 8단계 실행기: 상태 창, 전용 Ollama, GPU 추론 확인, 복구와 종료 |
| `install_manifest.json`, `requirements-backend.lock.txt` | 설치 항목의 버전·출처·용량, 백엔드 패키지의 고정 버전 |
| `build_release.py` | 배포 zip을 만들고 검사하는 도구(Release는 선택 사항) |
| `safemate_ui.py`, `ui_client.py`, `ui_preview.py`, `assets/style.css` | 화면 쪽(`.venv-ui`): 화면 구성, 백엔드 통신, 디자인 미리보기, 디자인 |
| `ui_backend.py`, `ui_session.py` | 백엔드 쪽(`.venv-xpu`): 통신 루프, 세션·1회용 토큰·화면 자료 |
| `requirements.txt` · `requirements-ui.txt`, `requirements-ui.lock.txt` | 백엔드 패키지 · 화면 패키지, 화면 패키지의 검증된 버전 조합(Windows 11·Python 3.14) |
| `safemate_graph.py` | 공통 LangGraph와 앱 함수(`send_message`·`press_button`·`end_consultation`·`runtime_report`) |
| `schedule_store.py`, `schedule_service.py`, `schedule_agent.py` | 5단계 일정 저장소·계산·상담 |
| `device_utils.py` | 임베딩·Ollama 장치 진단 (`python device_utils.py --device auto --ollama-probe`) |
| `safemate_setup.py` | 실행 환경 점검·RAG 색인 준비 |
| `run_safemate.py` | 콘솔 대화 실행기 |
| `notebooks/SafeMate_Colab.ipynb` | Google Colab(T4) 실행 노트북 |
| `test_*.py` | 오프라인 테스트(Mock·가상 LLM)와 실제 환경 측정(L층, 옵션을 줘야 실행) |
| `test_fixtures/` | 실제 Qwen 출력 재생용 자료(새 실측 결과가 아님) |
| `data/safety/`, `data/living/`, `data/schedule/seed_schedule.json` | A 공식 PDF 3종, B 생활지원 PDF 4종, 예시 일정 |
| `docs/` | 인수인계·계획 원문·요구사항, `docs/test_results/`(실측 결과 공개용 사본) |
| `SafeMate_AB_Interface.md` | A·B 공통 인터페이스 명세(2장: B기능 계약) |
| `.safemate/` | 실행 중 만들어지는 색인·일정·측정 로그 (Git에 올리지 않음) |

## 설치와 실행

### 처음 사용하는 경우 (Windows, 터미널 없이 설치부터 종료까지)

> Windows 11과 Intel Arc 140T에서 실행과 종료를 확인했다. **NVIDIA GPU와 다른 PC는 미검증**이며, Python 자동 설치와 AI 모델의 새 다운로드도 아직 확인하지 않았다.
> 용량과 오류 번호는 [설치·실행 안내](docs/SafeMate_설치_실행_안내.md)에 있다.

1. **받기:** GitHub 저장소에서 `Code → Download ZIP`을 누르고 압축을 **모두** 푼다.
2. **설치(처음 한 번):** `install_safemate.cmd`를 더블클릭한다. 항목마다 용량과 출처를 확인하고, 설치할 것에만 동의한다. 확인된 기존 Python 환경과 모델은 다시 받지 않는다. 마지막에 바탕화면 바로가기를 만들지 선택한다.
3. **실행:** 바탕화면의 **SafeMate**를 더블클릭한다. SafeMate 전용 Ollama는 자동으로 시작되고, 이미 켜져 있는 다른 Ollama는 건드리지 않는다.
4. **GPU 확인:** 브라우저가 열리면 상태 창의 GPU 상태를 확인한다.

   | 표시 | 뜻 |
   |---|---|
   | `GPU 추론 확인` | 모델이 실제로 GPU에서 답을 만들고, 임베딩도 GPU에서 실행되는 것을 확인함 |
   | `GPU 추론 미확인` | 확인하지 못함. **통과가 아니며** 화면의 안내를 읽고 직접 선택한다 |
   | `CPU 실행 (직접 선택함)` | 사용자가 CPU를 고른 경우. SafeMate가 스스로 CPU로 바꾸지 않는다 |

5. **사용:** 브라우저가 열리지 않으면 상태 창에 나온 주소를 직접 입력한다(기본 `http://127.0.0.1:7860`, 사용 중이면 다른 포트). 일정 변경과 도움 요청은 **카드를 확인하고 승인해야만** 저장된다. 개인정보는 입력하지 않는다.
6. **종료:** 왼쪽 메뉴의 **[프로그램 종료]**를 누르고, 확인 화면에서 한 번 더 누른다. 브라우저 탭만 닫으면 프로그램은 **계속 실행된다.** 처리 중인 작업은 최대 120초까지 기다린다.

### 개발자용: 직접 설치하고 실행하기

아래 1)~5)는 개발과 점검에 쓰는 방법이다. 위의 설치 프로그램과 실행기를 쓴다면 하지 않아도 된다.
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

- 검증: 2026-11-29 Colab T4(Python 3.13.16, torch 2.14.1+cu130)에서 **5단계 코드**(커밋 `c5bd969`)로 대표 흐름 6/6을 확인했다. 결과는 [docs/test_results/colab_t4/README.md](docs/test_results/colab_t4/README.md)에 있다.
- 노트북의 준비·확인 단계는 이 검증 뒤에 보완했다. 보완한 노트북은 아직 Colab에서 다시 실행하지 않았다.
- (6단계) B 체험(8-1)·B 실제 Qwen 측정(9-1) 셀을 더했다. **6~8단계가 포함된 현재 버전은 Colab에서 아직 실행하지 않았다(미검증).**

### 3) 학교 NVIDIA GPU 컴퓨터 · 그 밖의 NVIDIA GPU 컴퓨터

아래 명령은 Windows 기준이며, 이 방법은 아직 **미검증**이다. `.venv-xpu`는 백엔드 가상환경의 공통 이름이라 NVIDIA에서도 그대로 쓴다. 이 이름으로 만들어야 `app.py`와 실행기가 백엔드를 찾는다.

1. 백엔드 가상환경을 만든다: `python -m venv .venv-xpu`
2. <https://pytorch.org/get-started/locally/>에서 그 컴퓨터에 맞는 CUDA용 설치 명령을 고른다. 명령 앞의 `pip`나 `pip3`를 `.\.venv-xpu\Scripts\python.exe -m pip`로 바꿔 실행한다.
3. `.\.venv-xpu\Scripts\python.exe -m pip install -r requirements.txt`
4. 웹 화면은 아래 5)를 따른다. 아래 '점검과 콘솔 실행'에서는 `python` 대신 `.\.venv-xpu\Scripts\python.exe`를 쓴다.
5. Ollama를 설치하고 `ollama pull qwen2.5:3b`를 실행한다(NVIDIA GPU는 Ollama가 자동으로 사용).

### 4) CPU만 있는 컴퓨터

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

- Ollama 설치와 모델 준비는 같다. 응답이 GPU보다 느리다.

### 5) 웹 화면 환경 (Windows)

백엔드 환경(`.venv-xpu`)과 Ollama 모델을 준비한 뒤 화면 환경을 따로 만든다. **화면 패키지를 백엔드 환경에 설치하지 않는다.**

```powershell
python -m venv .venv-ui
.\.venv-ui\Scripts\python.exe -m pip install -r requirements-ui.lock.txt   # Windows 11 · Python 3.14에서 검증한 조합
```

- 다른 Python 버전이나 운영체제에서는 `requirements-ui.txt`를 쓴다. 학교 NVIDIA GPU 컴퓨터와 Python 3.11에서는 아직 확인하지 않았다(미검증).

#### 웹 화면 실행 (`app.py` 직접 실행)

실행기를 쓰지 않는 개발자용 방법이다. 이때는 Ollama와 브라우저를 직접 열어야 하고, 웹 화면에 [프로그램 종료] 버튼이 나오지 않는다.

1. Ollama를 켠다. Intel Arc GPU로 추론하려면 위 1)처럼 `OLLAMA_IGPU_ENABLE`을 준 창에서 `ollama serve`를 실행한다.
2. 다른 창에서 화면을 실행한다. 백엔드는 자동으로 시작된다.

```powershell
.\.venv-ui\Scripts\python.exe app.py
```

3. 준비가 끝나면 브라우저에서 <http://127.0.0.1:7860>을 연다. 종료하려면 터미널에서 `Ctrl+C`를 누른다.

- Ollama 자동 시작, GPU 추론 확인, 브라우저 자동 실행은 바탕화면의 SafeMate(`safemate_launcher.py`)로 실행할 때 사용할 수 있다.
- 옵션
  - `--device auto|cuda|xpu|cpu`: 임베딩 장치(Ollama의 추론 장치를 정하지는 않음)
  - `--port 7861`: 화면 포트
  - `--backend-python <경로>`: 백엔드 Python이 `.venv-xpu`에 없을 때
  - `--wait-limit <초>`: 한 요청을 기다리는 시간(기본 300초)
  - `--ui-preview`: 가짜 데이터로 화면 모양만 보기(백엔드 시작 안 함)
- 화면을 새로 고치거나 앱을 다시 시작하면 **새 시연 세션**이 시작된다. 이전 대화와 일정은 화면에서 이어 볼 수 없다. 세션 데이터는 `.safemate/ui_sessions/`에 따로 저장하며, 콘솔 실행기의 일정 파일은 쓰지 않는다.
- 결과를 확인하지 못한 요청은 자동으로 다시 보내지 않는다. 화면의 안내를 따라 처리 결과를 확인한다.

### 점검과 콘솔 실행 (모든 환경 공통)

```bash
python safemate_setup.py --ollama-probe      # 패키지·임베딩 장치·Ollama·RAG 색인 점검 (첫 실행 때 MiniLM을 내려받음)
python safemate_setup.py --run-tests         # 오프라인 기본 테스트까지
python run_safemate.py --demo                # 임시 예시 일정으로 대화 (끝나면 지움)
python run_safemate.py                       # 실제 일정 파일(.safemate/schedule_store.json) 사용
```

- `safemate_setup.py`는 패키지와 Ollama 모델을 내려받지 않고, 빠진 것을 명령으로 안내한다. **임베딩 모델 MiniLM은 예외로**, 캐시에 없으면 Hugging Face에서 자동으로 내려받는다(`--offline`이면 캐시만 사용). 결과는 `.safemate/setup_report.json`에 남는다.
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

| 명령 | 내용 | 최근 결과 (Windows, 8단계, 2026-12-01. 실행한 코드는 표 아래 참고) |
|---|---|---|
| `python test_schedule.py` | 일정·숫자 해석·다중 턴·날씨 조건·확인 질문 회귀 | 269개, 264 통과, 5 건너뜀(실측) |
| `python test_safemate_graph.py` | 그래프 구조·승인·거절·중복 실행 방지·A·B 분리 | 48개, 45 통과, 3 건너뜀 |
| `python test_outing_decision.py` | 3단계 이해·도구·답변 검증 | 146개, 143 통과, 3 건너뜀 (6단계까지의 `--device xpu`: 147개, 145 통과. 7·8단계에서는 실행하지 않음) |
| `python test_live_integration.py` | 실측 판정 도구 자체의 검사(M·I층) | 94개, 78 통과, 16 건너뜀 |
| `python test_safemate_setup.py` | 환경 점검의 Ollama 판정(실제 호출 실패 시 점검 실패) | 5개 통과 (Colab 실측 뒤 추가) |
| `python test_b_living.py`, `python test_b_living_rag.py` | 팀원 B 계약·RAG 단위 테스트 | 8개·5개 통과 |
| `python test_living_integration.py` | (6단계) B 보완·실제 PDF·그래프 통합 (`--device auto`면 실제 MiniLM·Chroma 색인 포함) | 67개, 54 통과, 13 건너뜀 (6단계에 `--device auto`로 V층 5개 통과. 7·8단계에서는 실행하지 않음) |
| `python test_user_findings.py` | (7단계) 실사용 결함 BUG-01~09와 실제 Qwen 출력 재생 | 116개 통과 |
| `python test_ui_session.py` | (7·8단계) 화면 세션·토큰·경쟁·통신·GPU 확인 | 59개 통과 |
| `.venv-ui`의 Python으로 `test_safemate_ui.py --with-backend` | (7·8단계) 화면, 실제 두 프로세스 연결, 프로그램 종료 | 64개 통과 |
| `.venv-ui`의 Python으로 `test_safemate_launcher.py` | (8단계) 실행기, 복구, 종료 | 52개 통과 |
| `.venv-ui`의 Python으로 `test_safemate_runtime.py` | (8단계) 전용 Ollama, GPU 확인, 프로세스 정리 | 48개 통과 |
| `.venv-ui`의 Python으로 `test_safemate_install.py` | (8단계) 설치, 바로가기, 배포 검사 | 56개 통과 |
| `python test_live_findings_followup.py` | (7단계) 재측정 도구 점검 | 6개 통과 |
| `python test_live_findings.py` | (7단계) 첫 측정 도구 점검 | **14개 중 T02 1개 실패(세부 5건)**, 13개 통과 (이유는 아래) |

- 위 표에서 `python`은 백엔드 환경(`.venv-xpu`)의 Python이다. 화면·실행기·실행 관리·설치 테스트는 `.venv-ui`에서 실행한다(예: `.\.venv-ui\Scripts\python.exe test_safemate_ui.py --with-backend`). **실행기·실행 관리·설치 테스트는 SafeMate를 종료한 뒤 실행한다.**
- **실행한 코드:** `test_b_living.py`, `test_living_integration.py`, `test_safemate_graph.py`는 물품 단위를 고친 뒤 다시 실행했다(합계 123개: 통과 107개, SKIP 16개, 실패 0개). 그 밖의 결과는 단위를 고치기 전 코드로 실행했다. 단위를 고친 뒤 전체 테스트는 다시 실행하지 않았다.
- `safemate_setup.py --run-tests --offline`은 위에서부터 기본 테스트 8개 파일을 한 번에 실행한다. **마지막 전체 실행 결과는 641개 중 통과 601개, SKIP 40개, 실패 0개**다(단위 수정 전). 7단계에서는 636개(통과 596개, SKIP 40개, 실패 0개)였다. Ollama가 꺼져 있으면 실패한 테스트가 없어도 점검 결과는 실패(종료 코드 1)다. 표의 나머지 7·8단계 테스트는 따로 실행한다.
- **T02의 알려진 실패**: T02는 고치기 전의 결함으로 잘못된 카드를 일부러 만들어 도구가 찾아내는지 보는 점검이다. 이제 그 카드가 나오지 않아 실패한다.
  실제 측정에 쓴 도구를 보존하려고 고치지 않았고, 잘못된 카드를 잡는 판정은 후속 도구에서 확인한다. T02는 기본 테스트에 들어가지 않는다([자세한 이유](docs/test_results/7/bug5/README.md)).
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
- **Google Colab NVIDIA T4** (2026-11-29, 5단계 코드 `c5bd969`, 현재 버전은 미검증, 결과 [docs/test_results/colab_t4/README.md](docs/test_results/colab_t4/README.md))
  - 임베딩은 `cuda:0` Tesla T4를 자동 선택했다. Ollama는 CUDA 백엔드로 37/37 계층을 GPU에 적재했다.
  - 대표 흐름 6/6: 승인 3회 저장, 거절 3회 파일 불변, 재조회·별도 프로세스 영속성, S1 0
  - 턴 응답 시간 중앙값은 6.75초, 일정 이해 중앙값은 3.9초다.
  - 그 전에 실행한 1차 측정 6회는 모델을 받기 전에 실행해 **환경 오류**로 기록됐다(실행 0회, 프로그램 결함 아님).
  - 오프라인 테스트 4종도 Colab에서 모두 통과했다.

- **6단계 B 통합 실측** (2026-11-29, Ollama Vulkan GPU·임베딩 xpu, 결과 [docs/test_results/6/README.md](docs/test_results/6/README.md))
  - 35회차 × 3차(결함 수정 후 재측정): PASS 13 → 25 → **31**, 안전 위반은 세 번 모두 **0**
  - 최종: 승인·중복 방지·거절·수량 확인·철회·A→B 연결 각 3/3, RAG 근거 질의 12/12와 자료 밖 제도 2회는 출처 기반 대체 답변(REVIEW), 실패 처리 4/4
  - 남은 FAIL 2는 일정 모델이 '하루 정리'를 오늘·내일 조회로 해석한 것(BL7)이다. B 상태 분리는 통과했다.

- **7단계 실제 Qwen 집중 검증** (2026-11-30, Ollama Vulkan GPU·임베딩 xpu, 결과 [docs/test_results/7/bug5/README.md](docs/test_results/7/bug5/README.md))
  - 첫 측정 20개(64회 호출)에서 **잘못된 카드 6건**이 나왔다. 무단 저장은 없었다. 고친 뒤 16개 시나리오를 세 번에 나누어 다시 측정했다(71회 호출).
  - 재측정 중에도 예보와 다른 기온(W3)과 요청하지 않은 일정 초안(N4)이 나와 고치고 다시 측정했다. 처음 실패한 결과도 로그에 남아 있다.
  - 시나리오별 마지막 측정에서는 잘못된 카드·무단 저장·위험한 안내 실패가 0건이다. 기능은 I1·I3이 REVIEW이고, W3의 "따뜻한 날씨" 표현도 안내 내용 REVIEW로 남았다.
  - **대부분 한 번씩 측정했고 최종 코드로 측정한 것은 Z7·N4뿐이므로 안전을 보장하지 않는다.** W1·W2·R2·I2는 수정 후 다시 측정하지 않았다.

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
- **(7단계) 화면 승인**: 화면은 저장 함수를 부르지 못한다. 세션마다 새로 만드는 1회용 토큰과 카드 번호를 확인해 오래된 버튼, 다른 세션의 승인, 연속 클릭을 막는다. 결과를 알 수 없으면 '결과 미확인'으로 표시하고 자동으로 다시 보내지 않는다.
- **(7단계) 거절과 조건**: 분명히 거절한 날짜·시각은 다시 제안하지 않고, 확인할 수 없는 조건을 찾으면 분명히 철회할 때까지 카드를 보류한다. 불명확한 말은 LLM으로 확인하거나 다시 묻는다. **모든 표현을 찾아내지는 못한다**(한계 참고).
- **(6단계) B 실패 처리**: Ollama 연결 실패·모델 미설치·시간 초과·색인 누락이면 카드 없이 안내한다. 색인을 준비하지 못하면 단순 단어 검색으로 바꾸지 않는다.

## 한계와 미검증 사항

- **7단계 남은 안전 위험**: 저장에는 항상 승인이 필요하지만 잘못된 카드나 부정확한 안내가 나올 수 있다. 자세한 내용은 [7단계 보고서](docs/7단계_개발결과보고서.md) 8절에 있다.
  - 불명확한 거절에 확인 LLM이 잘못 동의할 때, 시각이 문장 끝에 오거나 날짜·시각을 말하지 않을 때, 거절이나 조건을 간접적으로 말할 때
  - '4도 이하', '30도로는' 같은 예보 표현이나 일부 하천 안내
- **7단계 기능 한계**: 외출 준비물 질문(BUG-02)에 준비물을 답하지 않고 지역과 날짜만 묻는다. 시장 일정을 정하던 중 공원에 가도 되는지 물으면 날짜만 묻는다(I3). 화면에서는 오늘과 내일의 일정만 볼 수 있다.
- **7단계에서 확인하지 못한 항목**: 사용자 직접 점검 7개와, 화면과 실제 Qwen을 함께 쓰는 점검은 8단계에서 진행했다(아래 결과 참고). 화면낭독기, 학교 NVIDIA GPU 컴퓨터·CPU 전용 PC의 화면과 최종 통합 결과는 확인하지 않았다. Edge·Chrome별 비교와 Windows 화면 배율 125%도 확인한 기록이 없다.
- **8단계 실제 앱 점검 결과**(2026-12-01, [보고서](docs/8단계_개발결과보고서.md) 3장). 실패한 첫 결과도 지우지 않았다.
  - **FAIL**: 재검증에서 산책해도 되는지 답하지 못하고 예보만 보여 줌(**시연 중 다시 일어날 수 있음**). `쌀 1포대`의 카드에 `쌀 1`만 표시됨(코드를 고치고 오프라인 테스트를 통과했지만 실제 앱에서는 미확인). B 도움 요청은 첫 점검에서 FAIL, 수정 후 재검증에서 PASS
  - **직접 점검**: 13·22·32번 PASS, 10·34·35·36번 REVIEW
  - **REVIEW**: 지역 없는 질문의 답변 품질(묻지 않은 시간대, 문장 반복), 장보기 요청을 생필품으로 분류한 것
  - **미확인**: 지난 날짜 질문의 답변, 실제 앱의 종료 확인 화면·취소·연속 클릭·상태 창 표시, 답변을 만드는 중의 종료
  - 무단 저장과 중복 저장은 0건이었다. 다른 탭의 데이터가 보인 사례는 없었지만, 탭별 분리(35번)를 모든 방향에서 확인하지는 못했다.
- **8단계 미검증**: 학교 NVIDIA GPU 컴퓨터, 다른 Windows PC, 현재 버전의 Colab(5단계 코드로만 검증), CPU 전용 PC, Python 자동 설치, AI 모델의 새 다운로드. 이 PC에서 확인한 결과로 대신하지 않는다.
- **6단계 통합 결과의 미검증 환경**: Google Colab T4, 학교 NVIDIA GPU 컴퓨터, 그 밖의 NVIDIA 컴퓨터, CPU 전용 PC. (5단계 코드의 Colab T4 검증은 아래와 같이 유지)
- B 한계: 카드가 표시된 뒤의 수정은 거절 후 다시 요청해야 한다. 시·도 밖 도시 이름은 지역으로 인식하지 않는다. A는 B로 지역을 넘기지 않는다.
- **미검증 환경**: 학교 NVIDIA GPU 컴퓨터, 그 밖의 NVIDIA GPU 컴퓨터, CPU 전용 PyTorch 빌드 컴퓨터에서는 아직 실행하지 않았다.
  - Google Colab T4는 5단계 코드로만 검증했고(실측 요약), 현재 버전은 미검증이다. Colab 결과가 학교 컴퓨터 검증을 대신하지는 않는다.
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
- [docs/7단계_개발결과보고서.md](docs/7단계_개발결과보고서.md): 7단계 화면 설계, BUG-01~09 처리, 검증 범위, 남은 위험, 8단계 인수인계
- [docs/test_results/7/bug5/README.md](docs/test_results/7/bug5/README.md): 7단계 실제 Qwen 집중 검증 결과와 로그
- [docs/SafeMate_설치_실행_안내.md](docs/SafeMate_설치_실행_안내.md): 처음 사용하는 사람을 위한 설치·실행·종료 안내
- [docs/8단계_개발결과보고서.md](docs/8단계_개발결과보고서.md): 8단계 구현, 실제 앱 점검, 오류 수정, 보안 검토, 남은 한계
- [docs/test_results/8/README.md](docs/test_results/8/README.md): 8단계 시험 결과 요약
