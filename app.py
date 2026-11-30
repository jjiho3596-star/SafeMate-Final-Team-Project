"""SafeMate 7단계 웹 화면 실행 진입점 (.venv-ui에서 실행)

핵심 요약
- 화면 프로세스(.venv-ui, Gradio)를 시작한다. 백엔드(.venv-xpu)는 이 프로그램이 자식 프로세스로 실행하고 파이프로 통신한다.
- import만 해서는 서버 실행·환경변수 변경·모델 다운로드·파일 생성이 일어나지 않는다. 모든 동작은 main()에서만 한다.
- 기본 주소는 http://127.0.0.1:7860 (이 컴퓨터에서만 접속, 공유 링크 없음).

사용 예
  .venv-ui\\Scripts\\python.exe app.py                    # 실제 시연 (백엔드 연결은 7-5에서 완성)
  .venv-ui\\Scripts\\python.exe app.py --ui-preview       # 디자인 미리보기 (가짜 데이터, 백엔드 시작 안 함)
  .venv-ui\\Scripts\\python.exe app.py --port 7861 --device cpu --backend-python .venv\\Scripts\\python.exe
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BACKEND_PYTHON = ROOT / ".venv-xpu" / "Scripts" / "python.exe"
BLOCKED_PATHS = (ROOT / ".safemate", ROOT / ".venv-xpu", ROOT / ".venv-ui", ROOT / ".git", ROOT / ".env")


# %% 1. 실행 인자
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeMate 웹 화면")
    parser.add_argument("--port", type=int, default=7860, help="화면 주소의 포트 (기본 7860)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "xpu", "cpu"), help="임베딩 장치")
    parser.add_argument("--backend-python", default=str(DEFAULT_BACKEND_PYTHON),
                        help="백엔드(requirements.txt를 설치한 가상환경)의 python 경로")
    parser.add_argument("--wait-limit", type=int, default=300, help="화면이 한 요청을 기다리는 최대 초 (기본 300)")
    parser.add_argument("--ui-preview", action="store_true", help="디자인 미리보기 (가짜 데이터, 백엔드 시작 안 함)")
    return parser.parse_args(argv)


# %% 2. 시작
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")
    import safemate_ui as ui

    # 1. 디자인 미리보기: 백엔드 없이 가짜 화면 모델만 그린다.
    if args.ui_preview:
        import ui_preview
        print(f"[미리보기] 가짜 데이터 화면입니다. 브라우저에서 http://127.0.0.1:{args.port} 을 여세요. (종료: Ctrl+C)")
        demo = ui.build_ui(ui_preview.PreviewController(), preview=True, preview_states=ui_preview.PREVIEW_STATES)
        return _launch(ui, demo, args.port)

    # 2. 실제 시연: 백엔드(.venv-xpu)를 자식 프로세스로 시작하고, 준비가 끝나면 화면을 연다.
    import ui_client
    client = ui_client.BackendClient(args.backend_python, device=args.device)
    print("[시작] AI 백엔드를 준비하고 있어요. 임베딩 장치·자료 색인·Ollama 상태를 확인합니다. (처음 실행은 시간이 걸릴 수 있어요)")
    try:
        try:
            info = client.start()
        except ui_client.BackendGone as error:
            print(f"[실행 불가] {error}")
            return 1
        status = info.get("status") or {}
        print(f"[준비] 상태: {status.get('level')} {status.get('text') or ''}".rstrip())
        print(f"[준비] 세션 폴더: .safemate/ui_sessions/{info.get('run_id')} (시연 데이터, Git에 올라가지 않음)")
        print(f"[화면] 브라우저에서 http://127.0.0.1:{args.port} 을 여세요. 이 컴퓨터에서만 접속돼요. (종료: Ctrl+C)")
        controller = ui_client.BackendController(client, wait_limit=float(args.wait_limit))
        demo = ui.build_ui(controller)
        return _launch(ui, demo, args.port)
    finally:
        print("[종료] 백엔드를 정리하고 있어요. 처리 중인 요청이 있으면 끝날 때까지 기다립니다.")
        client.close()


def _launch(ui, demo, port: int) -> int:
    try:
        ui.launch(demo, port=port, blocked=BLOCKED_PATHS)
    except OSError as error:
        print(f"[실행 불가] 포트 {port}을(를) 쓸 수 없어요({error}). --port {port + 1} 처럼 다른 포트로 다시 실행해 주세요.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
