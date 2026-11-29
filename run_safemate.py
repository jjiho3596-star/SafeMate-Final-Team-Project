"""SafeMate 콘솔 실행기 (5단계 마무리: 실행 자동화, 6단계: B 생활지원 연결)

핵심 요약
- 공통 LangGraph(safemate_graph.build_graph)에 일정 저장소를 연결하고, 터미널에서 한 줄씩 대화한다.
- 제안 카드가 나오면 /승인 또는 /거절로 답한다. 저장은 승인한 뒤 그래프의 execute 노드에서만 일어난다(기존 승인 구조 그대로).
- --demo는 임시 폴더에 예시 일정과 B 모의 요청 기록을 만들어 쓰고 끝나면 지운다.
  운영 일정 파일(.safemate/schedule_store.json)과 운영 모의 기록(.safemate/mock_action_log.jsonl)을 건드리지 않는다.
- (6단계) 앱 준비는 safemate_app.create_app()이 맡는다: A·일정·B(생활지원 실제 벡터 색인)를 한 그래프에 연결한다.
- 시작할 때 임베딩 장치(CUDA → XPU → CPU 자동 선택)와 Ollama 추론 상태를 따로 보여 준다.
- 이후 Gradio 화면도 같은 그래프 함수(send_message·press_button·end_consultation)를 쓴다.

사용 예
  python run_safemate.py --demo             # 예시 일정으로 체험
  python run_safemate.py                    # 운영 일정 파일 사용 (SAFEMATE_SCHEDULE_PATH로 위치 변경 가능)
  python run_safemate.py --demo --device cpu
명령: /승인  /거절  /끝(생활 지원 상담 끝내기)  /상태  /종료
"""

# %% 공통 라이브러리와 설정값
# 핵심 요약: 그래프·저장소는 기존 공개 함수만 쓴다. 명령어 표와 화면 문장을 한곳에 모은다.
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
COMMANDS = {"/승인": "approve", "/거절": "reject"}
HELP = "명령: /승인  /거절  /끝(상담 끝내기)  /상태  /종료"


# %% 1. 시작 정보 출력
# 핵심 요약: 임베딩 장치와 Ollama 추론 상태를 나눠 보여 준다. (한쪽이 GPU라고 다른 쪽도 GPU라고 말하지 않음)
def startup_lines(report: dict[str, Any], store_path: Path, demo: bool, extra: list[str] | None = None) -> list[str]:
    """그래프 실행 정보 요약"""
    a = report.get("a") or {}
    selection = a.get("selection") or {}
    device = selection.get("device") or a.get("requested")
    ollama = report.get("ollama") or {}
    state = (ollama.get("before") or {}).get("state")
    return [f"[임베딩] 요청 {a.get('requested')} → {device}",
            f"[Ollama] {ollama.get('server')} {ollama.get('model')} | 서버 {ollama.get('server_running')} | 모델 {ollama.get('model_installed')} | 상태 {state}",
            f"[일정] {'예시 일정(임시 폴더, 끝나면 삭제)' if demo else '운영 일정 파일'}: {store_path.name}",
            *(extra or []), HELP]


# %% 2. 한 턴의 화면 출력
# 핵심 요약: 답변·안내·승인 카드를 그대로 보여 준다. 카드가 있으면 승인 방법을 함께 알린다.
def show(view: dict[str, Any]) -> dict[str, Any] | None:
    """화면 출력 후 대기 중인 승인 카드(없으면 None)를 돌려준다."""
    if view.get("notice") and view["notice"] != view.get("answer"):
        print(f"(안내) {view['notice']}")
    print(f"SafeMate> {view.get('answer') or ''}")
    card = view.get("pending")
    if card:
        print(f"[승인 대기] {card.get('summary')}\n  {card.get('preview')}\n  → 저장하려면 /승인, 그대로 두려면 /거절")
    return card


# %% 3. 대화 실행
# 핵심 요약: 입력 줄마다 명령인지 발화인지 나눠 그래프 함수에 넘긴다. 입력이 끝나면(EOF) 정상 종료한다.
def chat(graph: Any, sg: Any, report_fn: Any) -> None:
    """콘솔 대화 반복"""
    thread_id = sg.new_thread_id()
    card: dict[str, Any] | None = None
    while True:
        try:
            text = input("나> ").strip()
        except EOFError:
            print()
            return
        if not text:
            continue
        if text == "/종료":
            return
        if text == "/상태":
            print(report_fn())
            continue
        if text in COMMANDS:
            if not card:
                print(f"SafeMate> {sg.NO_PENDING}")
                continue
            card = show(sg.press_button(graph, thread_id, COMMANDS[text], card["action_id"]))
            continue
        if text == "/끝":
            card = show(sg.end_consultation(graph, thread_id))
            continue
        card = show(sg.send_message(graph, thread_id, text))


def main(argv: list[str] | None = None) -> int:
    """저장소 준비 → 그래프 생성 → 대화. 데모 저장소는 끝나면 지운다."""
    parser = argparse.ArgumentParser(description="SafeMate 콘솔 실행기")
    parser.add_argument("--demo", action="store_true", help="임시 폴더의 예시 일정으로 실행 (운영 일정 파일을 쓰지 않음)")
    parser.add_argument("--device", default="auto", help="임베딩 장치: auto(기본), cuda, xpu, cpu")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")
    sys.path.insert(0, str(ROOT))
    import safemate_app as app_module
    import safemate_graph as sg

    # 1. 데모는 임시 폴더(예시 일정·B 모의 기록), 아니면 기존 기본 경로(환경변수 SAFEMATE_SCHEDULE_PATH·SAFEMATE_ACTION_LOG 우선)
    temp_dir = Path(tempfile.mkdtemp(prefix="safemate_demo_")) if args.demo else None
    try:
        # 2. 앱 준비: 장치 자동 선택 → B 색인 → 그래프. 환경변수는 바꾸지 않는다.
        try:
            app = app_module.create_app(args.device,
                                        schedule_path=temp_dir / "schedule_store.json" if temp_dir else None,
                                        action_log_path=temp_dir / "mock_action_log.jsonl" if temp_dir else None)
        except (app_module.AppStartError, sg.DeviceSelectionError, sg.IndexDeviceError) as error:
            print(f"[실행 불가] {error}. 'python safemate_setup.py'로 환경을 먼저 점검해 주세요.")
            return 1
        extra = app_module.startup_summary(app) + [f"[B 모의 기록] {'임시 폴더(끝나면 삭제)' if temp_dir else '운영 기록 파일'}: {app.action_log_path.name}"]
        print("\n".join(startup_lines(app.report, app.store.path, args.demo, extra)))
        ollama = app.report.get("ollama") or {}
        if not (ollama.get("server_running") and ollama.get("model_installed")):
            print("[주의] Ollama 서버나 qwen2.5:3b 모델이 준비되지 않아 답변을 만들 수 없을 수 있어요. 'python safemate_setup.py'로 확인하세요.")

        def status() -> str:
            report = sg.runtime_report(app.graph, include_ollama=True)
            report["a"] = app.report["a"]
            return "\n".join(startup_lines(report, app.store.path, args.demo, extra))

        chat(app.graph, sg, status)
        return 0
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    raise SystemExit(main())
