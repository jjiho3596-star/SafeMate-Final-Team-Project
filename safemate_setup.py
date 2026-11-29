"""SafeMate 실행 환경 점검·준비 (5단계 마무리: 최종 지원 환경 준비)

핵심 요약
- 새 환경(이 노트북, Google Colab T4, 학교 NVIDIA GPU 컴퓨터, 다른 NVIDIA PC, CPU 컴퓨터)에서 SafeMate를 실행하기 전에
  필요한 것을 한 번에 확인한다: Python·패키지 버전, 임베딩 장치(CUDA → XPU → CPU 자동 선택), Ollama 서버·qwen2.5:3b·추론 장치,
  공식 PDF RAG 색인 준비, (선택) 오프라인 기본 테스트.
- 이미 검증된 기존 함수(device_utils, outing_decision, safety_rag)를 차례로 부르는 얇은 실행기다. 운영 코드를 바꾸지 않는다.
- 패키지 설치와 Ollama 모델 내려받기는 하지 않는다. 빠진 것은 직접 실행할 명령으로 안내한다.
  (임베딩 모델은 safety_rag의 기존 동작대로 캐시가 없으면 Hugging Face에서 받는다. --offline이면 캐시만 쓴다)
- 결과는 화면과 .safemate/setup_report.json(Git 제외 폴더)에 남긴다.

사용 예
  python safemate_setup.py                  # 장치 자동 선택, Ollama 확인, RAG 색인 준비
  python safemate_setup.py --device cpu     # CPU로 강제 (CPU 컴퓨터와 같은 조건 확인)
  python safemate_setup.py --ollama-probe   # qwen2.5:3b 짧은 실제 호출 뒤 GPU 메모리 적재 확인
  python safemate_setup.py --run-tests      # 오프라인 기본 테스트까지 실행
종료 코드: 0 모든 필수 항목 통과, 1 필수 항목 실패
"""

# %% 공통 라이브러리와 설정값
# 핵심 요약: 무거운 모듈(torch·RAG)은 옵션을 읽은 뒤에 불러온다. --offline 환경변수를 먼저 정해야 하기 때문이다.
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"
REPORT_PATH = ROOT / ".safemate" / "setup_report.json"
MIN_PYTHON = (3, 11)            # 학교 GPU 컴퓨터 강의 커널(3.11)까지 지원 (프로젝트 설정)
OFFLINE_TESTS = ("test_schedule.py", "test_safemate_graph.py", "test_outing_decision.py", "test_live_integration.py",
                 "test_safemate_setup.py", "test_b_living.py", "test_b_living_rag.py", "test_living_integration.py")  # (6단계) B 3종 추가
TEST_TIMEOUT = 1200             # 테스트 파일 하나의 시간 상한(초, 프로젝트 설정)
OK, WARN, FAIL, SKIP = "통과", "주의", "실패", "건너뜀"


def item(name: str, status: str, message: str, **detail: Any) -> dict[str, Any]:
    """점검 결과 한 줄"""
    return {"name": name, "status": status, "message": message, "detail": detail}


# %% 1. Python과 패키지 버전 확인
# 핵심 요약: requirements.txt의 고정 버전과 설치된 버전을 비교한다. 없으면 실패, 버전만 다르면 주의(실행은 될 수 있음)로 나눈다.
def check_python() -> dict[str, Any]:
    """Python 버전이 지원 범위인지"""
    version = sys.version_info[:3]
    status = OK if version[:2] >= MIN_PYTHON else FAIL
    return item("Python", status, f"Python {'.'.join(map(str, version))} ({platform.system()} {platform.machine()})",
                executable=sys.executable, minimum=".".join(map(str, MIN_PYTHON)))


def read_requirements(path: Path = REQUIREMENTS) -> list[tuple[str, str]]:
    """[(패키지 이름, 버전 조건)] 주석과 빈 줄은 건너뛴다."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            match = re.match(r"([A-Za-z0-9_.\-]+)\s*(.*)", line)
            if match:
                rows.append((match.group(1), match.group(2).strip()))
    return rows


def check_packages() -> list[dict[str, Any]]:
    """패키지별 설치 버전 비교 + safety_rag.RAG_PACKAGES와 requirements.txt가 같은 버전인지"""
    results = []
    # 1. 설치 여부와 고정 버전(==)이 같은지 본다. 범위 조건(>=, <)은 설치 여부만 본다.
    for name, spec in read_requirements():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            results.append(item(f"패키지 {name}", FAIL, f"설치되지 않음 → pip install -r requirements.txt", required=spec))
            continue
        pinned = spec[2:] if spec.startswith("==") else None
        status = OK if pinned is None or installed == pinned else WARN
        message = f"{installed}" + ("" if status == OK else f" (검증 버전 {pinned}과 다름, 실행은 될 수 있음)")
        results.append(item(f"패키지 {name}", status, message, installed=installed, required=spec))
    # 2. torch는 환경마다 빌드가 달라 버전을 고정하지 않는다. 설치 여부와 빌드 종류만 기록한다.
    try:
        results.append(item("패키지 torch", OK, metadata.version("torch"), note="환경별 빌드(CUDA·XPU·CPU)는 장치 확인에서 실제로 검사"))
    except metadata.PackageNotFoundError:
        results.append(item("패키지 torch", FAIL, "설치되지 않음 → requirements.txt 머리말의 환경별 torch 설치 명령을 먼저 실행"))
    # 3. 두 목록이 어긋나면 한쪽만 고친 것이므로 주의로 알린다.
    try:
        import safety_rag
        listed = {re.split(r"[=<>]", p, maxsplit=1)[0]: p for p in safety_rag.RAG_PACKAGES}
        required = {name: name + spec for name, spec in read_requirements()}
        diff = sorted(name for name, pin in listed.items() if required.get(name) != pin)
        results.append(item("requirements.txt ↔ safety_rag.RAG_PACKAGES", OK if not diff else WARN,
                            "같은 버전" if not diff else f"다른 항목 {diff}"))
    except ImportError as error:
        results.append(item("requirements.txt ↔ safety_rag.RAG_PACKAGES", FAIL, f"safety_rag를 불러오지 못함: {error}"))
    return results


# %% 2. 임베딩 장치 확인 (PyTorch)
# 핵심 요약: device_utils.select_embedding_device()가 MiniLM을 실제로 올려 384차원 출력까지 확인한다. 자동이면 CUDA → XPU → CPU.
def check_embedding(requested: str) -> tuple[dict[str, Any], str | None]:
    """(점검 결과, 선택된 장치 이름 또는 None)"""
    import device_utils as du
    selection = du.select_embedding_device(requested)
    attempts = [f"{a['device']}:{'O' if a['ok'] else 'X'}" + (f"({a['reason']})" if a["reason"] else "") for a in selection["attempts"]]
    if not selection["ok"]:
        return item("임베딩 장치", FAIL, f"쓸 수 있는 장치를 찾지 못함: {selection['error']}", attempts=attempts), None
    details = selection.get("details") or {}
    message = f"요청 {requested} → 선택 {selection['selected']} ({selection['device']}), 출력 {details.get('dimensions')}차원"
    if details.get("gpu_name"):
        message += f", GPU {details['gpu_name']}"
    return item("임베딩 장치", OK, message, attempts=attempts, torch=details.get("torch"),
                switch_reasons=selection.get("switch_reasons")), selection["selected"]


# %% 3. Ollama 서버·모델·추론 장치 확인
# 핵심 요약: PyTorch 장치와 따로 확인한다(임베딩이 GPU라고 LLM도 GPU라고 보고하지 않음). 모델은 자동으로 받지 않는다.
def ollama_hints(report: dict[str, Any], embedding_device: str | None) -> list[str]:
    """상태에 맞는 다음 행동 안내"""
    hints = []
    model = report.get("model") or "qwen2.5:3b"
    if not report.get("server_running"):
        hints.append("Ollama 서버가 꺼져 있습니다. Windows는 Ollama 앱을 실행하고, Linux·Colab은 'ollama serve'를 백그라운드로 실행하세요.")
    elif not report.get("model_installed"):
        hints.append(f"모델이 없습니다. 직접 'ollama pull {model}'을 실행하세요. (이 점검은 자동으로 내려받지 않습니다)")
    state = ((report.get("after") or report.get("before")) or {}).get("state")
    if report.get("server_running") and state in ("no_gpu_memory", "gpu_memory_partial"):
        if embedding_device == "xpu" and platform.system() == "Windows":
            hints.append("Intel 통합 GPU(Arc)는 Ollama가 기본으로 제외해 CPU로 추론합니다. GPU로 실행하려면 트레이 앱을 끄고, "
                         "그 PowerShell 창에서만 $env:OLLAMA_IGPU_ENABLE='1'; ollama serve 를 실행하세요. (사용자 환경변수는 바꾸지 않음)")
        elif embedding_device == "cuda":
            hints.append("NVIDIA GPU가 있는데 모델이 GPU 메모리에 없습니다. nvidia-smi와 'ollama ps'의 PROCESSOR 칸을 확인하세요.")
        else:
            hints.append("Ollama가 CPU로 추론합니다. GPU가 없는 컴퓨터라면 정상이며 응답이 느릴 수 있습니다.")
    if state == "not_loaded":
        hints.append("모델이 아직 메모리에 없어 추론 장치를 모릅니다. --ollama-probe로 짧은 실제 호출 뒤 다시 확인하세요.")
    probe = report.get("probe") or {}
    if probe and probe.get("status") != "ok":
        # (Colab T4 실측) 첫 호출은 모델을 GPU에 올리고 준비하느라 오래 걸린다(적재 58초 + 첫 응답 지연으로 120초 상한 초과).
        hints.append(f"처음 호출은 모델을 메모리에 올리느라 시간 상한을 넘을 수 있습니다. 'ollama run {model} \"안녕\"'으로 모델을 먼저 "
                     "한 번 호출한 뒤 --ollama-probe로 다시 확인하세요.")
    return hints


def check_ollama(probe: bool, embedding_device: str | None) -> dict[str, Any]:
    """서버 실행·모델 설치는 필수다. (Colab T4 실측 보완) --ollama-probe로 실제 호출을 요청했으면 그 호출의 성공(verdict.ok)까지
    필수로 본다. 요청하지 않았으면 기존처럼 서버·모델만 본다. 추론 장치(GPU 적재 여부)는 기록과 안내만 한다."""
    import device_utils as du
    report = du.ollama_report(probe=probe)
    before, after = report.get("before") or {}, report.get("after") or {}
    verdict = report.get("verdict") or {}
    called = report.get("probe") or {}
    ready = bool(report.get("server_running") and report.get("model_installed"))
    if probe:
        ready = ready and verdict.get("ok") is True
    message = (f"{report.get('server')} {report.get('model')} | 서버 {report.get('server_running')} | 모델 {report.get('model_installed')}"
               f" | 호출 전 {before.get('state')}" + (f" | 호출 후 {after.get('state')}" if after else ""))
    if called and called.get("status") != "ok":
        message += f" | 실제 호출 실패: {called.get('status')} ({called.get('seconds')}초)"
    return item("Ollama", OK if ready else FAIL, message, hints=ollama_hints(report, embedding_device),
                verdict=verdict or None, probe=called or None, cli=report.get("cli"))


# %% 4. 공식 PDF RAG 색인 준비
# 핵심 요약: safety_rag.prepare_safety_index()로 선택 장치에서 색인을 만들거나 재사용하고, 공식 PDF가 승인본과 같은지 확인한다.
def check_rag(device: str | None) -> dict[str, Any]:
    """색인 준비 결과 (장치를 고르지 못했으면 건너뜀). (6단계) A 안전수칙 색인과 B 생활지원 색인을 함께 점검한다."""
    if device is None:
        return item("RAG 색인", SKIP, "임베딩 장치가 없어 색인을 준비하지 않음")
    import safety_rag
    try:
        index = safety_rag.prepare_safety_index(device)
    except safety_rag.SafetyError as error:
        return item("RAG 색인", FAIL, f"{error.status}: {error}")
    except ImportError as error:
        return item("RAG 색인", FAIL, f"패키지를 확인해 주세요: {error}")
    matches = {name: safety_rag.matches_approved_pdf(safety_rag.DATA_DIR / name) for name in safety_rag.SOURCES}
    status = OK if all(matches.values()) and index.chunks > 0 else FAIL
    message = (f"청크 {index.chunks}개, {'재사용' if index.reused else '새로 만듦'}, 장치 {index.device.get('embedding')}"
               + ("" if all(matches.values()) else f", 승인본과 다른 PDF {[n for n, ok in matches.items() if not ok]}"))
    # (6단계) B 생활지원 색인: PDF가 바뀌었으면 새로 만들고(경고), 없거나 실패하면 필수 항목 실패로 본다.
    living = check_living_rag(device)
    if living["status"] != OK:
        status = FAIL
    return item("RAG 색인", status, f"A {message} / B {living['message']}", approved_pdf_matches=matches,
                living=living)


def check_living_rag(device: str) -> dict[str, Any]:
    """B 생활지원 색인 준비 결과와 PDF 판본 확인 (기록한 판본과 다르면 경고만, 색인은 새 지문으로 다시 만듦)"""
    import living_rag
    try:
        index = living_rag.prepare_living_index(device)
    except living_rag.LivingRagError as error:
        return {"status": FAIL, "message": f"{error.status}: {error}"}
    pdfs = living_rag.pdf_status()
    changed = [name for name, info in pdfs.items() if not info["matches_recorded"]]
    return {"status": OK if index.chunks > 0 else FAIL,
            "message": f"청크 {index.chunks}개, {'재사용' if index.reused else '새로 만듦'}, 장치 {index.device.get('embedding')}"
                       + (f", 기록과 다른 PDF {changed}(새로 색인함)" if changed else ""),
            "pdfs": pdfs}

# %% 5. 오프라인 기본 테스트 (선택)
# 핵심 요약: 실제 LLM·네트워크를 쓰지 않는 기본 테스트 4종을 같은 Python으로 실행하고 요약 줄만 모은다.
def run_tests() -> list[dict[str, Any]]:
    """테스트 파일별 결과"""
    results = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for name in OFFLINE_TESTS:
        try:
            done = subprocess.run([sys.executable, name], cwd=ROOT, env=env, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=TEST_TIMEOUT)
        except subprocess.TimeoutExpired:
            results.append(item(f"테스트 {name}", FAIL, f"{TEST_TIMEOUT}초 안에 끝나지 않음"))
            continue
        tail = [line for line in done.stderr.splitlines() if re.match(r"^(Ran |OK|FAILED)", line)]
        results.append(item(f"테스트 {name}", OK if done.returncode == 0 else FAIL, " / ".join(tail) or f"종료 코드 {done.returncode}"))
    return results


# %% 6. 실행과 보고
# 핵심 요약: 필수 항목(Python·패키지 설치·임베딩 장치·Ollama·RAG·요청한 테스트) 중 하나라도 실패하면 종료 코드 1이다.
def print_report(items: list[dict[str, Any]]) -> None:
    """사람이 읽는 결과"""
    for row in items:
        print(f"[{row['status']}] {row['name']}: {row['message']}")
        for hint in row["detail"].get("hints") or []:
            print(f"    → {hint}")


def main(argv: list[str] | None = None) -> int:
    """점검 순서대로 실행하고 결과를 저장한다."""
    parser = argparse.ArgumentParser(description="SafeMate 실행 환경 점검·준비")
    parser.add_argument("--device", default="auto", help="임베딩 장치: auto(기본, CUDA → XPU → CPU), cuda, xpu, cpu")
    parser.add_argument("--ollama-probe", action="store_true", help="qwen2.5:3b 짧은 실제 호출 뒤 GPU 메모리 적재를 확인")
    parser.add_argument("--no-ollama", action="store_true", help="Ollama 확인을 건너뜀 (임베딩·RAG만 점검)")
    parser.add_argument("--run-tests", action="store_true", help="오프라인 기본 테스트 실행 (A·일정·그래프·환경 점검·B)")
    parser.add_argument("--offline", action="store_true", help="Hugging Face 내려받기 금지 (캐시된 임베딩 모델만 사용)")
    parser.add_argument("--json", action="store_true", help="전체 결과를 JSON으로 출력")
    args = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(errors="replace")
    # 1. 내려받기 금지는 모델을 불러오기 전에 정한다. (이 프로세스에만 적용)
    if args.offline:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)

    # 2. 점검 순서: Python → 패키지 → 임베딩 장치 → Ollama → RAG → (테스트)
    items = [check_python(), *check_packages()]
    embedding, device = check_embedding(args.device)
    items.append(embedding)
    items.append(item("Ollama", SKIP, "--no-ollama") if args.no_ollama else check_ollama(args.ollama_probe, device))
    items.append(check_rag(device))
    if args.run_tests:
        items.extend(run_tests())

    # 3. 결과 저장 (Git 제외 폴더 .safemate). 실패 여부로 종료 코드를 정한다.
    failed = [row["name"] for row in items if row["status"] == FAIL]
    report = {"ok": not failed, "failed": failed, "requested_device": args.device, "selected_device": device,
              "offline": args.offline, "items": items}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print_report(items)
        print(f"\n결과: {'모든 필수 항목 통과' if not failed else '실패 ' + ', '.join(failed)} (기록: {REPORT_PATH.relative_to(ROOT)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
