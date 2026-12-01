"""SafeMate 7단계 화면 쪽 백엔드 연결 (.venv-ui 에서 실행)

핵심 요약
- 백엔드(ui_backend.py)를 백엔드 가상환경의 python으로 자식 프로세스로 실행하고, 표준 입출력 파이프로 JSON 한 줄씩 주고받는다.
- 요청 쓰기는 잠금 하나로 감싸 여러 Gradio 스레드가 동시에 보내도 줄이 섞이지 않는다. 요청 번호는 잠금 안에서 1씩 늘린다.
- 응답 읽기 스레드가 파이프를 계속 비우고, 요청 번호로 대기 중인 요청에 짝을 맞춘다. 생존 신호 시각을 기록한다.
- 백엔드 stderr는 파이프로 받지 않고 터미널로 그대로 보낸다(읽지 않은 버퍼가 차서 멈추는 문제 방지).
- Windows에서는 자식을 새 프로세스 그룹으로 시작해 터미널 Ctrl+C가 자식에게 바로 전달되지 않게 하고, 부모가 순서대로 끝낸다.
- 시간 초과·연결 끊김이어도 요청을 다시 보내지 않는다. 결과를 받지 못한 요청은 '결과 미확인'으로 돌려주고,
  실제 상태를 확인할 때까지 그 세션의 새 변경 요청을 막는다. 보내지 않은 것이 확실한 요청(NotSent)과는 구분한다.
- (8단계) 실행기는 백엔드에만 줄 환경변수·추가 인자·로그 파일을 정하고 콘솔 창을 숨길 수 있다. 정하지 않으면 기존과 같다.
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
BACKEND_SCRIPT = ROOT / "ui_backend.py"
PROTOCOL_VERSION = 1
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_BYTES = 64 * 1024   # ui_backend와 같은 값: 넘는 요청은 보내지 않는다
MAX_TEXT = 2000                 # ui_backend와 같은 값: send 문장 길이 통신 상한
MAX_MESSAGE_LENGTH = 600        # 공통 입력 계약(백엔드가 다시 검사)
MAX_CLOSED_SCREENS = 32         # 닫힌 화면의 기억을 남겨 두는 최대 개수
PANEL_READS = 3                 # 읽는 동안 화면이 바뀌었을 때 패널을 읽는 최대 횟수 (첫 읽기 포함)
ALIVE_GAP = 15.0           # 생존 신호가 이 시간 이상 끊기면 백엔드 무응답
READ_TIMEOUT = 30.0        # 읽기 작업(패널 등) 대기 상한
SHUTDOWN_WAIT = 120.0      # 정상 종료 때 처리 중인 작업을 기다리는 최대 시간
BAD_LINE_LIMIT = 3


class BackendGone(RuntimeError):
    """백엔드가 끝났거나 통신이 고장 났다. 결과는 확인할 수 없다."""


class NotSent(BackendGone):
    """요청을 쓰기 전에 멈췄다. 실행되지 않은 것이 확실하다."""


class _Pending:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: dict[str, Any] | None = None


# %% 1. 백엔드 프로세스와 통신
class BackendClient:
    def __init__(self, backend_python: str | Path, device: str = "auto", *, extra_args: Sequence[str] = (),
                 env: Mapping[str, str] | None = None, log_path: str | Path | None = None,
                 hide_window: bool = False) -> None:
        self.backend_python = str(backend_python)
        self.device = device
        # (8단계) 실행기용 선택 옵션: 정하지 않으면 추가 인자 없음 · 현재 환경 · 터미널 출력 · 창 설정 그대로
        self.extra_args = list(extra_args)
        self.env = env
        self.log_path = Path(log_path) if log_path else None
        self.hide_window = hide_window
        self.gpu_lock_state: str | None = None       # 백엔드가 새 질문을 막은 이유
        self.gpu_locked = threading.Event()
        self.cancelled = False                       # 준비가 끝나기 전에 실행기가 취소함
        self.forced = False                          # 정상 종료를 기다리다 강제 종료함 (마지막 요청은 결과 미확인)
        self.proc: subprocess.Popen | None = None
        self.write_lock = threading.Lock()
        self.next_id = 0
        self.pending: dict[int, _Pending] = {}
        self.pending_lock = threading.Lock()
        self.abandoned: dict[int, Callable[[dict[str, Any]], None] | None] = {}   # 포기한 번호 → 늦은 응답 처리 함수
        self.reader: threading.Thread | None = None
        self.last_alive = 0.0
        self.busy_id: int | None = None
        self.busy_elapsed = 0.0
        self.bad_lines = 0
        self.gone_reason: str | None = None
        self.ready = threading.Event()
        self.ready_info: dict[str, Any] = {}

    # %% 1-1. 시작: 자식 프로세스 실행 → hello(규약 버전) → ready(시작 점검 결과)
    def start(self, wait: float = 900.0) -> dict[str, Any]:
        if not Path(self.backend_python).exists():
            raise BackendGone(f"백엔드 python을 찾지 못했어요: {Path(self.backend_python).name} (--backend-python으로 지정)")
        base_env = os.environ if self.env is None else self.env
        env = dict(base_env, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")   # 자식에게만 적용
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        if self.hide_window and os.name == "nt":
            flags |= subprocess.CREATE_NO_WINDOW
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # 로그 파일도 파이프가 아니므로 읽지 않은 버퍼가 차서 멈추지 않는다. 자식이 시작되면 부모 쪽 파일은 닫는다.
        log_file = self.log_path.open("ab") if self.log_path else None
        try:
            self.proc = subprocess.Popen([self.backend_python, str(BACKEND_SCRIPT), "--device", self.device, *self.extra_args],
                                         cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_file,
                                         env=env, creationflags=flags)
        finally:
            if log_file:
                log_file.close()
        self.reader = threading.Thread(target=self._read_loop, name="backend-reader", daemon=True)
        self.reader.start()
        if not self.ready.wait(wait):
            raise BackendGone("백엔드가 정해진 시간 안에 준비되지 않았어요. 터미널 메시지를 확인해 주세요.")
        if self.cancelled:
            raise BackendGone("백엔드 시작을 취소했어요.")
        if self.gone_reason:
            raise BackendGone(self.gone_reason)
        return self.ready_info

    # %% 1-2. 응답 읽기: 줄마다 JSON → 생존 신호·시작 신호·요청 응답으로 나눈다
    def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        stream = self.proc.stdout
        while True:
            line = stream.readline(MAX_RESPONSE_BYTES + 1)
            if not line:
                self._mark_gone("AI 백엔드가 멈췄어요.")
                return
            if len(line) > MAX_RESPONSE_BYTES:
                self._bad_line("응답이 너무 커요")
                continue
            try:
                message = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._bad_line("JSON이 아닌 줄")
                continue
            if not isinstance(message, dict):
                self._bad_line("형식이 맞지 않는 줄")
                continue
            kind = message.get("type")
            if kind == "alive":
                self.last_alive = time.monotonic()
                elapsed = message.get("elapsed")
                self.busy_id = message.get("busy")
                self.busy_elapsed = float(elapsed) if isinstance(elapsed, (int, float)) else 0.0
                continue
            if kind == "hello":
                self.last_alive = time.monotonic()
                if message.get("protocol") != PROTOCOL_VERSION:
                    self._mark_gone("화면과 백엔드의 통신 규약 버전이 달라요. 같은 저장소의 파일인지 확인해 주세요.")
                    return
                continue
            if kind == "ready":
                self.last_alive = time.monotonic()
                self.ready_info = message
                self.ready.set()
                continue
            if kind == "gpu_guard":       # (8단계) 새 질문이 막힘: 실행기가 보고 GPU 추론을 다시 확인한다
                self.gpu_lock_state = str(message.get("state"))
                self.gpu_locked.set()
                continue
            rid = message.get("id")
            if not isinstance(rid, int):
                continue                  # 번호 없는 거절(형식 오류 안내 등)은 짝을 맞출 요청이 없다
            with self.pending_lock:
                slot = self.pending.pop(rid, None)
                late = rid in self.abandoned
                on_late = self.abandoned.pop(rid, None)
            if slot is not None:
                slot.response = message
                slot.event.set()
            elif late:
                print(f"[ui_client] 기다리기를 멈춘 요청 {rid}의 늦은 응답은 화면에 반영하지 않았어요.", file=sys.stderr)
                if on_late is not None:
                    on_late(message)

    def _bad_line(self, why: str) -> None:
        self.bad_lines += 1
        print(f"[ui_client] 백엔드 응답 줄 무시: {why}", file=sys.stderr)
        if self.bad_lines >= BAD_LINE_LIMIT:
            self._mark_gone("백엔드와의 통신이 고장 났어요.")

    def _mark_gone(self, reason: str) -> None:
        # 종료 표시와 대기 목록 비우기를 같은 잠금 안에서 한다. (그 사이에 등록된 요청이 영영 기다리는 일 방지)
        with self.pending_lock:
            if self.gone_reason is None:
                self.gone_reason = reason
            slots = list(self.pending.values())
            self.pending.clear()
        self.ready.set()
        for slot in slots:
            slot.event.set()       # response None → 결과 미확인

    @property
    def alive(self) -> bool:
        return self.gone_reason is None and (time.monotonic() - self.last_alive) < ALIVE_GAP

    # %% 1-3. 요청 보내기 (재전송 없음)
    def submit(self, op: str, args: dict[str, Any] | None = None) -> tuple[int, _Pending]:
        """한 줄을 쓰고 (번호, 대기 칸)을 돌려준다.
        NotSent = 쓰기 전에 멈춤(실행 안 됨이 확실), 그 밖의 BackendGone = 쓰다가 끊김(전달됐을 수 있음)"""
        if not self.proc or not self.proc.stdin:
            raise NotSent(self.gone_reason or "백엔드가 시작되지 않았어요.")
        slot = _Pending()
        with self.write_lock:
            rid = self.next_id + 1
            line = (json.dumps({"id": rid, "op": op, "args": args or {}}, ensure_ascii=True) + "\n").encode("ascii")
            if len(line) > MAX_REQUEST_BYTES:
                raise NotSent("요청이 너무 커요.")
            with self.pending_lock:
                if self.gone_reason:
                    raise NotSent(self.gone_reason)
                self.next_id = rid
                self.pending[rid] = slot
            try:
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                with self.pending_lock:
                    self.pending.pop(rid, None)
                self._mark_gone("AI 백엔드에 요청을 보내지 못했어요.")
                raise BackendGone(self.gone_reason or "") from None
        return rid, slot

    def abandon(self, rid: int, on_late: Callable[[dict[str, Any]], None] | None = None) -> bool:
        """기다리기를 멈춘다. True면 늦게 온 응답은 화면에 반영하지 않는다(백엔드는 계속 처리·기록, on_late만 호출).
        False면 그 사이 응답이 이미 도착했다(버리지 말고 사용)."""
        with self.pending_lock:
            if self.pending.pop(rid, None) is None:
                return False
            self.abandoned[rid] = on_late
            return True

    def call(self, op: str, args: dict[str, Any] | None = None, timeout: float = READ_TIMEOUT) -> dict[str, Any]:
        """읽기 작업: 응답을 기다린다. 생존 신호가 끊기면 시간 제한까지 기다리지 않고 멈춘다."""
        if not self.gone_reason and not self.alive:
            raise NotSent("AI 백엔드가 응답하지 않아요.")
        rid, slot = self.submit(op, args)
        end = time.monotonic() + timeout
        while not slot.event.wait(max(0.01, min(1.0, end - time.monotonic()))):
            expired = time.monotonic() >= end
            if expired or not self.alive:
                if self.abandon(rid):
                    if expired:
                        raise TimeoutError(op)
                    raise BackendGone("AI 백엔드가 응답하지 않아요.")
                slot.event.wait(1.0)      # 멈추기 직전에 도착한 응답은 사용한다
                break
        if slot.response is None:
            raise BackendGone(self.gone_reason or "AI 백엔드 응답을 받지 못했어요.")
        return slot.response

    def cancel_start(self) -> None:
        """(8단계) 준비를 기다리는 start()를 바로 끝낸다. 아직 세션이 없으므로 처리 중인 요청도 없다. 정리는 close()가 한다."""
        if not self.ready_info:
            self.cancelled = True
            self.ready.set()

    def lock_gpu(self, timeout: float = READ_TIMEOUT) -> bool:
        """(8단계) GPU를 다시 확인하기 전에 부른다. True면 새 질문이 막혔고, 처리 중인 질문도 없다.
        False면 모델이 GPU에 있어 막지 않았다. 응답을 받지 못하면 예외가 나며, 이때는 다시 확인을 시작하지 않는다."""
        result = self.call("gpu_lock", timeout=timeout).get("result")
        if not isinstance(result, dict) or type(result.get("locked")) is not bool:
            raise RuntimeError("GPU 차단 상태를 확인하지 못했어요.")
        return result["locked"]

    def unlock_gpu(self, timeout: float = READ_TIMEOUT) -> bool:
        """(8단계) 실행기가 GPU 추론을 다시 확인한 뒤에만 부른다. 화면 컨트롤러에는 이 작업이 없어 브라우저에서 부를 수 없다."""
        self.gpu_locked.clear()           # 먼저 지워야 푼 뒤에 새로 온 차단 알림을 잃지 않는다
        try:
            response = self.call("gpu_unlock", timeout=timeout)
        except Exception:
            self.gpu_locked.set()
            raise
        result = response.get("result")
        if response.get("ok") and isinstance(result, dict) and result.get("unlocked") is True:
            return True
        self.gpu_locked.set()
        return False

    # %% 1-4. 끝내기: shutdown → 처리 중 작업 대기 → 그래도 남으면 강제 종료
    def close(self, wait: float = SHUTDOWN_WAIT) -> None:
        proc = self.proc
        if not proc or proc.poll() is not None:
            return
        try:
            if self.gone_reason is None:
                self.submit("shutdown")
        except BackendGone:
            pass
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(wait)
        except subprocess.TimeoutExpired:
            busy = f"(처리 중이던 요청 {self.busy_id})" if self.busy_id else ""
            print(f"[ui_client] 백엔드가 끝나지 않아 강제 종료합니다. 마지막 요청 결과는 확인되지 않았어요{busy}. "
                  "세션 폴더(.safemate/ui_sessions)에서 확인할 수 있어요.", file=sys.stderr)
            self.forced = True
            proc.kill()
            proc.wait(10)
        finally:
            if self.reader is not None:        # 응답 읽기 스레드가 EOF를 보고 끝난 뒤 파이프를 닫는다
                self.reader.join(5)
            if proc.stdout and not (self.reader and self.reader.is_alive()):
                proc.stdout.close()


# %% 2. 화면 컨트롤러: safemate_ui.build_ui가 부르는 함수 모양을 맞춘다
# 핵심 요약: 변경 작업 하나는 반드시 아래 넷 중 하나로 끝난다. 어떤 경우에도 같은 요청을 다시 보내지 않는다.
#   ① 성공: 백엔드가 준 화면   ② 실행 전 거절(executed=False): 화면·토큰 그대로 + 안내
#   ③ 보내지 않음(NotSent): 실행되지 않은 것이 확실 + 입력 문장 보존
#   ④ 결과 미확인: 시간 초과·생존 신호 끊김·백엔드 종료·처리 중 오류. 저장됐을 수 있으므로 성공도 실패도 말하지 않는다.
#      → 화면을 잠그고(토큰 없음) '처리 결과 확인'으로 실제 상태를 받을 때까지 그 세션의 새 변경 요청을 보내지 않는다.
NOT_SENT = "이번 요청은 보내지 않았어요."
NO_RESEND = "같은 요청을 다시 보내지 않았어요."
UNCONFIRMED_NOTICE = {
    "timeout": f"결과를 아직 받지 못했어요(결과 미확인). {NO_RESEND} 잠시 뒤 ‘처리 결과 확인’을 누르면 실제 상태를 볼 수 있어요.",
    "error": f"처리 중 오류가 나서 결과를 알 수 없어요(결과 미확인). {NO_RESEND} ‘처리 결과 확인’을 눌러 주세요.",
    "stopped": f"화면이 기다리기를 멈춰 결과를 받지 못했어요(결과 미확인). {NO_RESEND} ‘처리 결과 확인’을 눌러 주세요.",
    "frozen": f"결과를 받지 못했어요(결과 미확인). {NO_RESEND}",
    "gone": f"마지막 요청의 결과를 받지 못했어요(결과 미확인). 저장됐는지는 화면에서 확인할 수 없어요. {NO_RESEND}",
}
FROZEN_STATUS = ("AI 백엔드가 응답하지 않아요. 잠시 뒤에도 응답이 없으면 터미널을 확인하고 SafeMate를 다시 시작해 주세요.")
GONE_STATUS = ("터미널을 확인하고 SafeMate를 다시 시작해 주세요. "
               "이전 대화와 시연 기록은 화면에서 다시 볼 수 없고, 새 시연으로 시작합니다.")
OPEN_STATUS = "화면을 준비하는 데 시간이 오래 걸려요. 잠시 뒤 브라우저를 새로 고침(F5)해 주세요."


class _Screen:
    """세션 하나의 화면 기억: 마지막으로 확인한 화면, 처리 중 여부, 결과 미확인 화면(있으면 새 변경 요청을 막음)"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.vm: dict[str, Any] | None = None
        self.in_flight = False
        self.unconfirmed: dict[str, Any] | None = None
        self.closed = False            # 화면 연결이 끊겼다고 알려짐 (다시 쓰면 해제)


class BackendController:
    def __init__(self, client: BackendClient, *, wait_limit: float = 300.0):
        self.client = client
        self.wait_limit = wait_limit
        self.screens: dict[str, _Screen] = {}
        self.screens_lock = threading.Lock()

    # %% 2-1. 화면 기억
    def _screen(self, session: Any) -> _Screen:
        """세션의 화면 기억. 모르는 세션이면 저장하지 않는 빈 기억을 돌려준다."""
        with self.screens_lock:
            return self.screens.get(session) or _Screen()

    def _remember(self, vm: dict[str, Any]) -> None:
        """백엔드가 준 최신 화면만 기억한다(처리 중 화면·더 낮은 rev는 기억하지 않음)."""
        session = vm.get("session_id")
        if not session or vm.get("busy"):
            return
        with self.screens_lock:
            screen = self.screens.setdefault(session, _Screen())
        with screen.lock:
            screen.closed = False
            if screen.vm is None or (vm.get("rev") or 0) >= (screen.vm.get("rev") or 0):
                screen.vm = vm

    def _base(self, screen: _Screen) -> dict[str, Any]:
        """안내를 붙일 바탕 화면: 마지막으로 확인한 화면(대화·카드 유지). 없으면 빈 화면"""
        blank = {"session_id": "", "token": "", "rev": 0, "generation": 0, "status": {"level": "ok", "text": ""},
                 "messages": [], "card": None, "can_end_consultation": False, "busy": False, "panel": None, "dev": None,
                 "latest_evidence": None}
        return {**blank, **(screen.vm or {}), "notice": None, "input_text": None, "needs_refresh": False}

    def _down_status(self) -> dict[str, str] | None:
        """백엔드가 끝났거나 응답하지 않으면 실행 불가 상태, 정상이면 None"""
        if self.client.gone_reason:
            return {"level": "unavailable", "text": f"{self.client.gone_reason} {GONE_STATUS}"}
        return None if self.client.alive else {"level": "unavailable", "text": FROZEN_STATUS}

    # %% 2-2. 결과 미확인·막힘·보내지 않음 화면
    def _unconfirm(self, screen: _Screen, reason: str, shown: dict[str, Any] | None = None) -> dict[str, Any]:
        """결과 미확인 화면을 만들고 잠근다. shown = 사용자가 보고 있던 화면(보낸 문장 포함), 대기 말풍선만 바꾼다."""
        base = {**self._base(screen), **(shown or screen.unconfirmed or {})}
        messages = [{"role": "assistant", "kind": "notice", "text": "답변을 아직 받지 못했어요(결과 미확인)."}
                    if m.get("kind") == "waiting" else m for m in base["messages"]]
        vm = {**base, "messages": messages, "token": "", "busy": True, "input_text": None,
              "notice": UNCONFIRMED_NOTICE[reason], "needs_refresh": reason != "gone",
              "status": self._down_status() or self._base(screen)["status"]}
        with screen.lock:
            screen.unconfirmed = vm
        return vm

    def _blocked(self, screen: _Screen, text: str | None = None) -> dict[str, Any]:
        """앞 요청이 처리 중이거나 결과 미확인: 새 요청을 보내지 않고, 쓴 문장을 입력창에 남긴다."""
        if screen.unconfirmed is not None:
            vm = self._unconfirm(screen, "gone") if self.client.gone_reason else screen.unconfirmed
            first = "이전 요청이 아직 처리 중이거나 결과를 확인하지 못했어요(결과 미확인)."
            then = "‘처리 결과 확인’을 먼저 눌러 주세요." if vm["needs_refresh"] else "저장됐는지는 화면에서 확인할 수 없어요."
            return {**vm, "notice": f"{first} {NOT_SENT} {then}", "input_text": text}
        return {**self._base(screen), "token": "", "busy": True, "needs_refresh": True, "input_text": text,
                "notice": f"이전 요청이 아직 처리 중이에요. {NOT_SENT}"}

    def _not_sent(self, screen: _Screen, reason: str, text: str | None) -> dict[str, Any]:
        vm = {**self._base(screen), "notice": f"{reason} {NOT_SENT}", "input_text": text}
        down = self._down_status()
        return {**vm, "status": down} if down else vm

    def _result(self, response: dict[str, Any]) -> dict[str, Any]:
        if response.get("ok") and isinstance(response.get("result"), dict):
            return response["result"]
        raise RuntimeError(response.get("message") or "처리하지 못했어요.")

    # %% 2-3. 변경 작업 공통
    def _change(self, op: str, args: dict[str, Any], *, waiting_vm: dict[str, Any] | None = None,
                show_waiting: bool = False) -> Iterator[dict[str, Any]]:
        """변경 작업 1회: (대기 화면들) → 최종 화면 정확히 1개. 대기 문구는 실제 경과 시간·생존 신호로만 바꾼다."""
        screen = self._screen(args.get("session_id"))
        text = args.get("text")
        # 1. 앞 요청이 처리 중이거나 결과 미확인이면 보내지 않는다.
        with screen.lock:
            blocked = screen.in_flight or screen.unconfirmed is not None
            if not blocked:
                screen.in_flight = True
        if blocked:
            yield self._blocked(screen, text)
            return
        rid: int | None = None
        final: dict[str, Any] | None = None
        try:
            if show_waiting and waiting_vm is not None:
                yield waiting_vm
            # 2. 보내기 (한 번만)
            reason: str | None = None
            slot: _Pending | None = None
            try:
                if not self.client.gone_reason and not self.client.alive:
                    raise NotSent("AI 백엔드가 응답하지 않아요.")
                rid, slot = self.client.submit(op, args)
            except NotSent as error:
                final = self._not_sent(screen, str(error), text)
            except BackendGone:                       # 쓰는 도중 끊김: 전달됐을 수 있다
                reason = "gone"
            # 3. 기다리기: 5초마다(또는 대기 한도가 더 가까우면 그때) 깨어나 생존 신호·경과 시간을 확인한다.
            started = time.monotonic()
            while slot is not None and rid is not None and not slot.event.wait(
                    max(0.05, min(5.0, self.wait_limit - (time.monotonic() - started)))):
                elapsed = time.monotonic() - started
                if not self.client.alive:
                    reason = "gone" if self.client.gone_reason else "frozen"
                elif elapsed >= self.wait_limit:
                    reason = "timeout"
                if reason:
                    if self.client.abandon(rid, self._close_late if op == "open_session" else None):
                        break
                    slot.event.wait(1.0)              # 포기하기 직전에 응답이 도착했으면 그 응답을 쓴다
                    reason = None
                    break
                if waiting_vm is not None and elapsed >= 60:
                    yield {**waiting_vm, "messages": waiting_vm["messages"][:-1] + [{
                        "role": "assistant", "kind": "waiting",
                        "text": f"평소보다 오래 걸리고 있어요({int(elapsed)}초). 처음 답변이나 복잡한 질문은 오래 걸릴 수 있어요."}]}
            # 4. 결과 구분
            if final is None:
                response = slot.response if slot is not None and reason is None else None
                if response is None:
                    final = self._unconfirm(screen, reason or "gone", waiting_vm)
                elif response.get("ok") and isinstance(response.get("result"), dict):
                    final = response["result"]
                    self._remember(final)
                elif response.get("executed") is False:
                    final = {**self._base(screen), "input_text": text,
                             "notice": response.get("message") or f"요청을 받아들이지 않았어요. {NOT_SENT}"}
                else:
                    final = self._unconfirm(screen, "error", waiting_vm)
        finally:
            # 화면이 도중에 연결을 끊어 생성기가 끝난 경우: 보낸 요청이면 결과 미확인으로 남긴다.
            if final is None and rid is not None:
                self.client.abandon(rid, self._close_late if op == "open_session" else None)
                self._unconfirm(screen, "stopped", waiting_vm)
            with screen.lock:
                screen.in_flight = False
        yield final

    def _single(self, op: str, args: dict[str, Any]) -> dict[str, Any]:
        """대기 화면을 따로 그리지 않는 변경 작업: 최종 화면만 돌려준다(_change는 항상 최종 화면 1개로 끝남)."""
        return list(self._change(op, args))[-1]

    # %% 2-4. 화면이 부르는 변경 작업
    def open_session(self, request: Any = None) -> tuple[str, dict[str, Any]]:
        vm = self._single("open_session", {})
        if not vm.get("session_id") and vm.get("busy"):       # 결과 미확인: 아직 화면(세션)이 없으므로 새로 고침 안내만 한다
            vm = {**self._base(_Screen()), "status": self._down_status() or {"level": "unavailable", "text": OPEN_STATUS}}
        return vm.get("session_id") or "", vm

    def _close_late(self, response: dict[str, Any]) -> None:
        """기다리기를 멈춘 뒤 만들어진 세션은 아무 화면도 쓰지 않으므로 닫힘을 알린다(세션 수 상한 보호)."""
        result = response.get("result")
        session = result.get("session_id") if isinstance(result, dict) else None
        if session:     # 응답 읽기 스레드가 쓰기를 기다리지 않도록 따로 보낸다
            threading.Thread(target=self.close_session, args=(session,), daemon=True).start()

    def send(self, session: str, token: str, text: str) -> Iterator[dict[str, Any]]:
        raw = text or ""
        stripped = raw.strip()
        payload = raw if len(raw) <= MAX_TEXT else stripped
        screen = self._screen(session)
        locked = screen.in_flight or screen.unconfirmed is not None
        # 통신 상한을 넘는 긴 문장은 보내지 않고 바로 알린다. (600자 검사는 백엔드가 다시 한다)
        if len(payload) > MAX_TEXT and not locked:
            yield {**self._base(screen), "input_text": raw,
                   "notice": f"말씀이 너무 길어요. {MAX_MESSAGE_LENGTH}자 이내로 줄여 주세요. (지금 {len(stripped)}자)"}
            return
        waiting = None
        if screen.vm is not None and 0 < len(stripped) <= MAX_MESSAGE_LENGTH:
            # 대기 화면: 마지막으로 확인한 화면 + 보낸 문장 + 실제 대기 문구. 버튼을 잠그고 토큰은 비운다.
            base = self._base(screen)
            waiting = {**base, "busy": True, "token": "", "input_text": "",
                       "messages": base["messages"] + [{"role": "user", "kind": "answer", "text": stripped},
                                                       {"role": "assistant", "kind": "waiting",
                                                        "text": "답변을 준비하고 있어요."}]}
        yield from self._change("send", {"session_id": session, "token": token, "text": raw if locked else payload},
                                waiting_vm=waiting, show_waiting=True)

    def press(self, session: str, token: str, action_id: str, decision: str) -> dict[str, Any]:
        return self._single("press", {"session_id": session, "token": token, "action_id": action_id or "",
                                      "decision": decision})

    def end_consultation(self, session: str, token: str) -> dict[str, Any]:
        return self._single("end_consultation", {"session_id": session, "token": token})

    def new_conversation(self, session: str, token: str) -> dict[str, Any]:
        return self._single("new_conversation", {"session_id": session, "token": token})

    def reset_demo(self, session: str, token: str) -> dict[str, Any]:
        return self._single("reset_demo", {"session_id": session, "token": token})

    # %% 2-5. 읽기: 처리 결과 확인·패널
    def session_view(self, session: str) -> dict[str, Any]:
        """처리 결과 확인(읽기만, 재전송 아님). 처리가 끝난 화면을 받았을 때만 잠금을 푼다."""
        screen = self._screen(session)
        with screen.lock:
            in_flight, before = screen.in_flight, screen.unconfirmed
            old_rev = (screen.vm or {}).get("rev")
        if in_flight:
            return self._blocked(screen)
        try:
            vm = self._result(self.client.call("session_view", {"session_id": session}))
        except (BackendGone, TimeoutError, RuntimeError):
            reason = "gone" if self.client.gone_reason else "timeout" if self.client.alive else "frozen"
            if before:
                return self._unconfirm(screen, reason)
            base = self._base(screen)
            return {**base, "status": self._down_status() or base["status"],
                    "notice": "지금 상태를 읽지 못했어요. 잠시 뒤 다시 확인해 주세요."}
        # 1. 아직 처리 중(순서를 기다리는 것 포함): 완료로 보이지 않게 잠금을 유지한다.
        if vm.get("busy"):
            locked = {**self._base(screen), **(before or {}), "status": vm.get("status"), "token": "", "busy": True,
                      "needs_refresh": True, "input_text": None,
                      "notice": "아직 처리하고 있어요(결과 미확인). 잠시 뒤 ‘처리 결과 확인’을 다시 눌러 주세요."}
            with screen.lock:
                screen.unconfirmed = locked
            return locked
        # 2. 세션이 이미 정리됨: 결과를 확인할 방법이 없다.
        if not vm.get("session_id"):
            return {**vm, "messages": (before or self._base(screen))["messages"],
                    "notice": "이전 요청의 결과를 확인하지 못했어요(결과 미확인)." if before else vm.get("notice")}
        # 3. 처리가 끝난 실제 화면: 기억하고 잠금을 푼다.
        self._remember(vm)
        with screen.lock:
            if screen.in_flight:
                return self._base(screen) | {"token": "", "busy": True}
            screen.unconfirmed = None
        if before and vm.get("rev") == old_rev:
            return {**vm, "notice": "이전 요청은 접수되지 않아 바뀐 것이 없어요. 필요하면 다시 해 주세요."}
        return {**vm, "notice": "이전 요청의 처리는 끝났어요. 지금 보이는 화면이 실제 상태예요."} if before else vm

    def _is_old(self, session: str, result: dict[str, Any]) -> bool:
        """이 패널이 지금 화면보다 오래된 상태를 읽은 것인지 (응답을 받은 시점의 최신 화면과 비교)"""
        latest = self._screen(session).vm
        if latest is None:
            return False
        return (result.get("generation") or 0, result.get("rev") or 0) < (latest.get("generation") or 0,
                                                                         latest.get("rev") or 0)

    def panel(self, session: str, kind: str, day: str | None = None, ref: str | None = None) -> dict[str, Any]:
        """패널 읽기. 읽는 동안 화면이 바뀌었으면 다시 읽는다(읽기는 반복해도 안전). 그래도 오래됐으면 stale 표시"""
        try:
            for _ in range(PANEL_READS):
                result = self._result(self.client.call("panel", {"session_id": session, "kind": kind, "day": day,
                                                                 "ref": ref}))
                if not isinstance(result.get("panel"), dict):
                    raise RuntimeError("세션이 없어요.")
                if not self._is_old(session, result):
                    break
        except (BackendGone, TimeoutError, RuntimeError):
            return {"kind": kind, "status": "error", "items": [], "message": "정보를 불러오지 못했어요.", "day": day}
        return {**result["panel"], "rev": result.get("rev"), "generation": result.get("generation"),
                "stale": self._is_old(session, result)}

    def close_session(self, session: str) -> None:
        """화면 연결이 끊김. 잠깐 끊긴 것일 수 있으므로 기억(특히 결과 미확인 잠금)은 바로 지우지 않고,
        처리 중·결과 미확인이 아닌 닫힌 화면만 오래된 것부터 상한까지 줄인다."""
        if not session:
            return
        with self.screens_lock:
            if session in self.screens:
                self.screens[session].closed = True
            idle = [key for key, s in self.screens.items() if s.closed and not s.in_flight and s.unconfirmed is None]
            for key in idle[:max(0, len(idle) - MAX_CLOSED_SCREENS)]:
                del self.screens[key]
        try:
            self.client.submit("close_session", {"session_id": session})
        except BackendGone:
            pass
