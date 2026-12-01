"""SafeMate 7단계 백엔드 통신 루프 (.venv-xpu 에서 app.py가 자식 프로세스로 실행)

핵심 요약
- 표준 입력으로 요청 한 줄(JSON)을 받고, 표준 출력으로 응답 한 줄(JSON)을 보낸다. 네트워크 포트를 열지 않는다.
- 백엔드 모듈을 import하기 전에 원래 표준 출력(fd 1)을 복제해 통신 전용으로 쓰고, fd 1·sys.stdout은 표준 오류로 돌린다.
  → 라이브러리나 네이티브 코드가 print해도 통신 줄이 오염되지 않는다. (터미널에는 그대로 보임)
- 처리 줄 2개: 변경 줄(스레드 1개, 모든 세션의 변경 작업을 순서대로) · 읽기 줄(스레드 1개, 패널 조회).
  출력은 출력 담당 스레드 1개만 쓴다. (응답·생존 신호가 섞이지 않음)
- 정해진 작업 목록(op)만 받는다. 임의 함수 이름·파일 경로는 받지 않는다. 전송은 ASCII JSON(ensure_ascii=True).
- 생존 신호: 5초마다 {"type": "alive", "busy": 처리 중 요청 id, "elapsed": 초}를 보낸다.
- 표준 입력이 닫히면(화면 프로세스 종료) 새 작업을 받지 않고, 처리 중인 작업을 마친 뒤 스스로 끝난다.
- (8단계 선택 옵션) --check-runtime: 준비 신호에 임베딩 장치와 A·B 설정을 함께 보낸다.
  --require-gpu: 위 내용에 더해, 모델이 GPU에 없으면 새 질문을 막고 실행기에 알린다. 옵션이 없으면 기존과 같다.

사용 (직접 실행하지 않음): python ui_backend.py --device auto
"""

# %% 1. 공통 라이브러리와 설정값 (표준 라이브러리만. 백엔드 모듈은 통신 채널을 분리한 뒤 main()에서 불러온다)
import argparse
import json
import os
import queue
import sys
import threading
import time
from typing import Any, BinaryIO, Callable

PROTOCOL_VERSION = 1
MAX_REQUEST_BYTES = 64 * 1024
MAX_TEXT = 2000
ALIVE_SECONDS = 5.0
CHANGE_OPS = ("open_session", "send", "press", "end_consultation", "new_conversation", "reset_demo")
READ_OPS = ("startup_status", "recheck_ollama", "session_view", "panel", "close_session")
GUARD_OPS = ("gpu_lock", "gpu_unlock")     # --require-gpu일 때만 받는다. 질문과 겹치지 않게 변경 줄에서 처리한다
HEX32 = set("0123456789abcdef")


def log(message: str) -> None:
    print(f"[ui_backend] {message}", file=sys.stderr, flush=True)


# %% 2. 통신 채널 분리
# 핵심 요약: 원래 stdout(fd 1)을 복제해 통신 전용으로 쓰고, fd 1·sys.stdout은 stderr로 돌린다.
#            라이브러리·네이티브 코드의 출력은 터미널(stderr)로 가고 통신 줄을 오염하지 않는다. main()에서만 부른다.
def claim_stdout() -> BinaryIO:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "wb", buffering=0)


# %% 3. 출력 담당: 큐로 받은 응답을 한 줄씩 쓴다
class Writer:
    def __init__(self, stream: Any):
        self.stream = stream
        self.queue: "queue.Queue[dict[str, Any] | None]" = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="writer", daemon=True)
        self.thread.start()

    def send(self, message: dict[str, Any]) -> None:
        self.queue.put(message)

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join(timeout=5)

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                return
            try:
                line = json.dumps(item, ensure_ascii=True, separators=(",", ":"), default=str) + "\n"
                self.stream.write(line.encode("ascii"))
            except (OSError, ValueError) as error:      # 화면 프로세스가 끝나 파이프가 닫힌 경우
                log(f"응답을 보내지 못했어요: {type(error).__name__}")
                return


# %% 4. 인자 검사
def _hex32(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 32 and set(value) <= HEX32


def check_args(op: str, args: Any) -> str | None:
    """문제가 있으면 문제 이름. 세션 id·토큰은 32자 16진수, 문장은 길이 상한"""
    if not isinstance(args, dict):
        return "args_not_object"
    if op in ("send", "press", "end_consultation", "new_conversation", "reset_demo", "session_view", "panel",
              "close_session") and not _hex32(args.get("session_id")):
        return "bad_session_id"
    if op in ("send", "press", "end_consultation", "new_conversation", "reset_demo") and not _hex32(args.get("token")):
        return "bad_token"
    if op == "send" and (not isinstance(args.get("text"), str) or len(args["text"]) > MAX_TEXT):
        return "bad_text"
    if op == "press" and (args.get("decision") not in ("approve", "reject") or not isinstance(args.get("action_id"), str)
                          or len(args["action_id"]) > 128):
        return "bad_press"
    if op == "panel" and (args.get("kind") not in ("schedule", "records", "evidence", "guide")
                          or args.get("day") not in (None, "오늘", "내일")
                          or (args.get("ref") is not None and (not isinstance(args["ref"], str) or len(args["ref"]) > 32))):
        return "bad_panel"
    return None


# %% 5. 서버 본체
class Backend:
    def __init__(self, registry: Any, writer: Writer):
        self.registry = registry
        self.writer = writer
        self.guard = getattr(registry.runtime, "gpu_guard", None)
        if self.guard:
            self.guard.on_lock = lambda state: writer.send({"type": "gpu_guard", "state": state})
        self.change_q: "queue.Queue[tuple[Any, str, dict] | None]" = queue.Queue()
        self.read_q: "queue.Queue[tuple[Any, str, dict] | None]" = queue.Queue()
        self.busy: dict[str, Any] = {"id": None, "since": 0.0}
        self.inflight: set[Any] = set()
        self.changing: dict[Any, int] = {}        # 세션별 접수했지만 아직 끝나지 않은 변경 작업 수 (순서를 기다리는 것 포함)
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.workers = [threading.Thread(target=self._lane, args=(self.change_q, True), name="change", daemon=True),
                        threading.Thread(target=self._lane, args=(self.read_q, False), name="read", daemon=True)]
        for worker in self.workers:
            worker.start()
        threading.Thread(target=self._alive, name="alive", daemon=True).start()

    def handlers(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        r = self.registry
        return {"open_session": lambda a: r.open_session(),
                "send": lambda a: r.send(a["session_id"], a["token"], a["text"]),
                "press": lambda a: r.press(a["session_id"], a["token"], a["action_id"], a["decision"]),
                "end_consultation": lambda a: r.end_consultation(a["session_id"], a["token"]),
                "new_conversation": lambda a: r.new_conversation(a["session_id"], a["token"]),
                "reset_demo": lambda a: r.reset_demo(a["session_id"], a["token"]),
                "startup_status": lambda a: {"status": r.runtime.status()},
                "recheck_ollama": lambda a: self._recheck(),
                "session_view": lambda a: self._session_view(a["session_id"]),
                "panel": lambda a: r.panel(a["session_id"], a.get("kind"), a.get("day"), a.get("ref")),
                "close_session": lambda a: r.close_session(a["session_id"]),
                "gpu_lock": lambda a: self.guard.lock_if_needed(),
                "gpu_unlock": lambda a: self.guard.unlock()}

    def _session_view(self, session_id: str) -> Any:
        """세션의 현재 화면. 접수한 변경 작업이 남아 있으면(앞이나 뒤에 한 번이라도) 처리 중으로 알리고 토큰을 비운다."""
        before = self._is_changing(session_id)
        view = self.registry.session_view(session_id)
        if (before or self._is_changing(session_id)) and isinstance(view, dict):
            view = {**view, "busy": True, "token": "", "needs_refresh": True}
        return view

    def _is_changing(self, session_id: Any) -> bool:
        with self.lock:
            return self.changing.get(session_id, 0) > 0

    def _reject(self, rid: Any, code: str, message: str) -> None:
        """실행 전 거절. executed=False로 '실행하지 않음'이 확실하다고 알린다(처리 중 오류에는 붙이지 않음)."""
        self.writer.send({"id": rid, "ok": False, "code": code, "executed": False, "message": message})

    def _recheck(self) -> dict[str, Any]:
        import device_utils as du    # 추론 없이 서버·모델 상태만 다시 본다
        self.registry.runtime.report["ollama"] = du.ollama_report(probe=False)
        return {"status": self.registry.runtime.status()}

    # %% 5-1. 요청 한 줄 처리
    def accept_line(self, raw: bytes) -> None:
        if len(raw) > MAX_REQUEST_BYTES:
            self._reject(None, "too_large", "요청이 너무 커요.")
            return
        try:
            request = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._reject(None, "bad_json", "요청 형식이 올바르지 않아요.")
            return
        if not isinstance(request, dict):
            self._reject(None, "bad_request", "요청 형식이 올바르지 않아요.")
            return
        rid, op, args = request.get("id"), request.get("op"), request.get("args", {})
        if not isinstance(rid, int) or isinstance(rid, bool):
            self._reject(None, "bad_id", "요청 번호가 없어요.")
            return
        if op == "shutdown":
            self.writer.send({"id": rid, "ok": True, "result": {"stopping": True}})
            self.stop()
            return
        change_ops = CHANGE_OPS + (GUARD_OPS if self.guard else ())
        if op not in change_ops + READ_OPS:
            self._reject(rid, "unknown_op", "허용하지 않는 작업이에요.")
            return
        problem = check_args(op, args) if op != "open_session" else None
        if problem:
            self._reject(rid, problem, "요청 값이 올바르지 않아요.")
            return
        with self.lock:
            if rid in self.inflight:
                # 같은 번호의 먼저 온 요청은 실행 중일 수 있으므로 executed=False를 붙이지 않는다.
                self.writer.send({"id": rid, "ok": False, "code": "duplicate_id", "message": "같은 번호의 요청이 이미 있어요."})
                return
            if self.stopping.is_set():
                self._reject(rid, "stopping", "프로그램을 끝내는 중이에요.")
                return
            self.inflight.add(rid)
            if op in CHANGE_OPS and isinstance(args, dict) and args.get("session_id"):
                self.changing[args["session_id"]] = self.changing.get(args["session_id"], 0) + 1
        (self.change_q if op in change_ops else self.read_q).put((rid, op, args))

    def _lane(self, q: "queue.Queue", change: bool) -> None:
        handlers = self.handlers()
        while True:
            item = q.get()
            if item is None:
                return
            rid, op, args = item
            if change:
                self.busy = {"id": rid, "since": time.monotonic()}
            try:
                result = handlers[op](args)
                reply = {"id": rid, "ok": True, "result": result}
            except Exception as error:  # noqa: BLE001 - 실패를 성공처럼 보내지 않는다
                log(f"{op} 처리 오류: {type(error).__name__}")
                reply = {"id": rid, "ok": False, "code": "server_error",
                         "message": "처리 중 오류가 났어요. 결과를 화면에서 다시 확인해 주세요."}
            # 처리 중 표시를 먼저 지우고 응답을 보낸다. 응답을 받은 화면이 바로 확인해도 '처리 중'으로 보이지 않는다.
            if change:
                self.busy = {"id": None, "since": 0.0}
            with self.lock:
                self.inflight.discard(rid)
                if change and isinstance(args, dict) and args.get("session_id") in self.changing:
                    self.changing[args["session_id"]] -= 1
                    if self.changing[args["session_id"]] <= 0:
                        del self.changing[args["session_id"]]
            self.writer.send(reply)

    def _alive(self) -> None:
        while not self.stopping.is_set():
            busy = self.busy
            elapsed = round(time.monotonic() - busy["since"], 1) if busy["id"] is not None else 0
            self.writer.send({"type": "alive", "busy": busy["id"], "elapsed": elapsed})
            self.stopping.wait(ALIVE_SECONDS)

    def stop(self) -> None:
        """새 작업을 받지 않고, 처리 중인 작업을 마친 뒤 끝낸다."""
        self.stopping.set()
        self.change_q.put(None)
        self.read_q.put(None)

    def join(self, timeout: float | None = None) -> None:
        for worker in self.workers:
            worker.join(timeout)


# %% 6. 시작
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SafeMate 화면용 백엔드 (app.py가 실행)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "xpu", "cpu"))
    parser.add_argument("--check-runtime", action="store_true", help="준비 신호에 임베딩 장치와 A·B 설정을 포함")
    parser.add_argument("--require-gpu", action="store_true", help="모델이 GPU에 없으면 새 질문을 막음 (--device cuda·xpu 필요)")
    args = parser.parse_args(argv)
    if args.require_gpu and args.device not in ("cuda", "xpu"):
        parser.error("--require-gpu는 --device cuda 또는 xpu와 함께 써야 합니다.")
    writer = Writer(claim_stdout())
    writer.send({"type": "hello", "protocol": PROTOCOL_VERSION})
    log("[1/3] 임베딩 장치·B 색인·Ollama 상태를 확인하고 있어요. (처음 실행은 시간이 걸릴 수 있어요)")
    import ui_session    # 백엔드 모듈은 통신 채널을 분리한 뒤에 불러온다
    runtime = ui_session.UiRuntime.start(args.device)
    if args.require_gpu:
        runtime.gpu_guard = ui_session.GpuGuard()
    registry = ui_session.SessionRegistry(runtime)
    log(f"[2/3] 준비 결과: {runtime.status()['level']} · 실행 폴더 .safemate/ui_sessions/{runtime.run_id}")
    backend = Backend(registry, writer)
    ready = {"type": "ready", "status": runtime.status(), "run_id": runtime.run_id}
    if args.check_runtime or args.require_gpu:
        ready["facts"] = runtime.facts()
    writer.send(ready)
    stdin = sys.stdin.buffer
    while not backend.stopping.is_set():
        line = stdin.readline(MAX_REQUEST_BYTES + 1)
        if not line:                         # 화면 프로세스가 끝남(EOF): 처리 중인 작업을 마치고 끝낸다
            log("화면 프로세스 연결이 끊겨 백엔드를 마칩니다.")
            backend.stop()
            break
        if len(line) > MAX_REQUEST_BYTES and not line.endswith(b"\n"):
            while True:                      # 너무 긴 줄은 줄 끝까지 버리고 한 번만 거절한다
                rest = stdin.readline(MAX_REQUEST_BYTES)
                if not rest or rest.endswith(b"\n"):
                    break
        if line.strip():
            backend.accept_line(line.rstrip(b"\r\n"))
    backend.join()
    writer.close()
    log("[3/3] 백엔드를 마쳤어요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
