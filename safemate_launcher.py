"""SafeMate 8단계 실행기 (.venv-ui에서 실행, 바탕화면 바로가기가 pythonw.exe로 시작)

핵심 요약
- 설치 확인 → 전용 Ollama → GPU 추론 확인 → 임베딩·RAG → A·B 설정 → 화면 순서로 준비하고, 실제로 끝난 단계만 완료로 표시한다.
- 브라우저는 화면이 실제로 응답한 뒤에 한 번만 자동으로 연다. 브라우저를 닫아도 SafeMate는 끝나지 않는다.
- LLM(G1~G4)과 임베딩(G5)을 모두 확인해야 'GPU 추론 확인'이다. 실패해도 스스로 CPU로 바꾸지 않고 사용자가 고르게 한다.
- 사용 중 모델이 GPU를 벗어나거나 전용 서버가 끝나면, 새 질문을 막고 처리 중인 질문이 없는지 확인한 뒤 한 번만 복구한다.
  막히거나 실패한 요청을 다시 보내지 않는다.
- 끝낼 때는 화면 → 백엔드(저장 중이면 최대 120초 대기) → 전용 Ollama 순서로, 직접 시작한 프로세스만 정리한다.
- 실행 순서(Engine)와 상태 창(Window)을 나눈다. 창은 상태를 읽어 그리기만 하고, 모든 작업은 Engine의 작업 스레드 하나가 한다.
- 이 파일을 import해도 프로세스 시작, 파일 생성, 창 열기는 하지 않는다.

사용 예
  .venv-ui\\Scripts\\pythonw.exe safemate_launcher.py             # 바탕화면 바로가기와 같음 (상태 창)
  .venv-ui\\Scripts\\python.exe safemate_launcher.py --console    # 문제를 찾을 때 터미널에서 같은 과정 보기
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import queue
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import safemate_runtime as rt
import ui_client

ROOT = Path(__file__).resolve().parent
BACKEND_PYTHON = ROOT / ".venv-xpu" / "Scripts" / "python.exe"
INSTANCE_PATH = rt.RUNTIME_DIR / "instance.json"
UI_PORTS = range(7860, 7870)
PAGE_WAIT = 30.0
AUTO_RECOVER_GAP = 60.0        # 복구한 뒤 이 시간 안에 서버가 또 끝나면 자동으로 반복하지 않는다
STEPS = ("설치 확인", "전용 Ollama 시작", "GPU 추론 확인", "임베딩·RAG 준비", "A·B 설정 비교", "화면 열기")
NEED_INSTALL = "설치 프로그램(install_safemate.cmd)을 다시 실행해 주세요."
KEEP_OPEN = "브라우저를 닫아도 SafeMate는 계속 실행돼요. 끝낼 때는 이 창의 [종료]를 눌러 주세요."

RETRY, CPU, CPU_YES, CPU_NO, CONTINUE, OPEN, STOP = "retry", "cpu", "cpu_yes", "cpu_no", "continue", "open", "stop"
ACTION_TEXT = {RETRY: "다시 확인", CPU: "CPU로 실행(느림)", CPU_YES: "새로 시작하고 CPU로 실행", CPU_NO: "취소",
               CONTINUE: "확인하지 못한 상태로 계속", OPEN: "브라우저 열기", STOP: "종료"}
GPU_TEXT = {None: "아직 확인하지 않음", "checking": "확인하고 있어요", "cpu": "CPU 실행 (직접 선택함)", **rt.STATUS_TEXT}


def log(message: str) -> None:
    """실행 로그에만 남긴다. 대화 내용과 비밀값은 넘기지 않는다."""
    print(f"[실행기 {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


class Cancelled(Exception):
    """사용자가 종료를 눌렀다."""


class NeedChoice(Exception):
    """준비에 실패했다. 시작한 것을 모두 정리한 뒤 사용자가 고르게 한다."""

    def __init__(self, problem: rt.RuntimeProblem, actions: tuple[str, ...] = (RETRY, STOP), chosen: str | None = None):
        super().__init__(str(problem))
        self.problem, self.actions = problem, actions
        self.chosen = chosen               # 이미 고른 동작이 있으면 정리한 뒤 다시 묻지 않고 적용한다


# %% 1. 상태 창에 보여 줄 값
@dataclass
class State:
    phase: str = "preparing"           # preparing · choice · running · recovering · blocked · stopping · stopped
    steps: list[str] = field(default_factory=lambda: ["wait"] * len(STEPS))     # wait · now · done · fail
    message: str = ""
    hint: str = ""
    code: str = ""
    gpu: str | None = None
    note: str = ""                     # 이미 켜져 있는 다른 Ollama 안내
    url: str = ""
    actions: tuple[str, ...] = (STOP,)

    def copy(self) -> "State":
        return State(**{**self.__dict__, "steps": list(self.steps)})


# %% 2. 실제 부품
# 핵심 요약: 테스트에서 가짜 부품으로 바꿀 수 있게 외부 작업을 한곳에 모은다.
class WebPage:
    """Gradio 화면. 127.0.0.1에서만 열고, 공유 링크는 만들지 않는다."""

    def __init__(self, client: ui_client.BackendClient):
        import safemate_ui as ui       # 불러오는 데 시간이 걸려 이 단계에서만 불러온다
        from app import BLOCKED_PATHS
        self.ui, self.blocked = ui, BLOCKED_PATHS
        self.controller = ui_client.BackendController(client)
        self.on_stop: Callable[[], None] | None = None      # Engine이 연결하는 종료 요청 (화면의 '프로그램 종료')
        self.demo = ui.build_ui(self.controller, on_stop=self._stop)

    def _stop(self) -> None:
        if self.on_stop:
            self.on_stop()

    def start(self, port: int) -> None:
        self.ui.launch(self.demo, port=port, blocked=self.blocked, block=False)

    def close(self) -> None:
        self.demo.close(verbose=False)


def check_install() -> None:
    """일반 실행에 필요한 파일을 확인한다. 없으면 알리기만 하고 내려받거나 고치지 않는다."""
    missing = [name for name, path in (("백엔드 실행 환경", BACKEND_PYTHON), ("화면 디자인 파일", ROOT / "assets" / "style.css"),
                                       ("안전수칙 자료", ROOT / "data" / "safety"), ("생활지원 자료", ROOT / "data" / "living"))
               if not path.exists()]
    unfinished = [name for name in (".venv-xpu", ".venv-ui") if (ROOT / name / rt.INSTALLING_MARK).exists()]
    if missing or unfinished:
        detail = ", ".join(missing) + (" 없음" if missing else "") + (" · 설치가 끝나지 않음" if unfinished else "")
        raise rt.RuntimeProblem("SM-30", f"SafeMate 설치를 확인해 주세요. ({detail.strip(' ·')})", NEED_INSTALL)


def page_ready(port: int) -> bool:
    """화면이 실제로 응답하는지 (프록시를 쓰지 않고 127.0.0.1에만 연결)"""
    connection = http.client.HTTPConnection(rt.LOCAL, port, timeout=5)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        return response.status == 200 and b"gradio" in response.read().lower()
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def owned_page(port: int, pid: int) -> bool:
    """이 포트를 127.0.0.1에서만 열었고, 연 프로세스가 pid인지"""
    rows = [(host, owner) for host, used, owner in rt.listeners() if used == port]
    return bool(rows) and all(row == (rt.LOCAL, pid) for row in rows)


def make_server(profile: str) -> rt.DedicatedOllama:
    settings = rt.load_settings()
    exe = rt.find_ollama(settings)
    if exe is None:
        raise rt.RuntimeProblem("SM-31", "Ollama를 찾지 못했어요.", NEED_INSTALL)
    return rt.DedicatedOllama(exe, profile, models_dir=settings.get("models_dir"))


def make_client(server: Any, profile: str, base_env: dict[str, str], proxies: dict[str, str]) -> ui_client.BackendClient:
    path = rt.new_log(rt.LOG_DIR, "backend")
    rt.prune_logs(rt.LOG_DIR, "backend", keep=path)
    return ui_client.BackendClient(BACKEND_PYTHON, rt.EMBEDDING_DEVICE[profile],
                                   extra_args=["--check-runtime" if profile == "cpu" else "--require-gpu"],
                                   env=rt.backend_env(server, base_env, proxies=proxies), log_path=path, hide_window=True)


@dataclass
class Parts:
    check_install: Callable[[], None] = check_install
    gpu_names: Callable[[], list[str]] = rt.gpu_names
    inspect_existing: Callable[[], dict[str, Any]] = rt.inspect_existing
    make_server: Callable[[str], Any] = make_server
    check_model: Callable[..., Any] = rt.check_model
    verify: Callable[[Any], dict[str, Any]] = rt.verify_llm
    recover: Callable[[Any], dict[str, Any]] = rt.recover_llm
    placement: Callable[[Any], str] = lambda server: rt.placement(rt.api(server.port, "/api/ps"))["state"]
    make_client: Callable[..., Any] = make_client
    make_page: Callable[[Any], Any] = WebPage
    page_ready: Callable[[int], bool] = page_ready
    owned_page: Callable[[int, int], bool] = owned_page
    used_ports: Callable[[], set[int]] = lambda: {port for _, port, _ in rt.listeners()}
    open_browser: Callable[[str], bool] = webbrowser.open
    process_tree: Callable[[int], Any] = rt.ProcessTree
    record: Callable[[dict[str, Any], str], None] = rt.record_check


# %% 3. 실행 순서
class Engine:
    """준비 → 실행 → 복구 → 종료. 작업은 run()을 실행하는 스레드 하나가 하고, 창은 snapshot()과 post()만 부른다."""

    def __init__(self, parts: Parts | None = None, instance_path: Path | None = None):
        self.parts = parts or Parts()
        self.instance_path = instance_path or INSTANCE_PATH
        self.state, self.lock = State(), threading.Lock()
        self.inbox: "queue.Queue[str]" = queue.Queue()
        self.cancel = threading.Event()
        self.interruptible = threading.Event()     # 준비·복구 중일 때만 전용 서버를 바로 중단할 수 있다
        self.finished = threading.Event()
        self.server: Any = None
        self.client: Any = None
        self.client_ready = False
        self.page: Any = None
        self.profile: str | None = None
        self.llm_status: str | None = None
        self.embedding_ok = False
        self.browser_opened = False
        self.last_recovery = -AUTO_RECOVER_GAP
        self.leftover = False
        # 백엔드에 넘길 환경은 시작할 때의 값을 쓴다. 실행기 프로세스의 프록시 예외 설정이 섞이지 않게 한다.
        self.base_env, self.proxies = dict(os.environ), urllib.request.getproxies()

    # %% 3-1. 창이 부르는 함수
    def snapshot(self) -> State:
        with self.lock:
            return self.state.copy()

    def post(self, action: str) -> None:
        """사용자가 누른 버튼. 지금 화면에 없는 버튼(늦은 클릭)은 무시한다."""
        with self.lock:
            allowed, url = action in self.state.actions, self.state.url
        if not allowed:
            return
        if action == OPEN:
            self._browse(url)
        elif action == STOP:
            self.request_stop()
        else:
            self.inbox.put(action)

    def request_stop(self) -> None:
        """종료 요청. 준비나 복구 중이면 오래 걸리는 작업을 중단시키고, 정리는 작업 스레드가 순서대로 한다.
        상태 창과 웹 화면에서 동시에 눌러도 한 번만 처리한다."""
        with self.lock:
            if self.cancel.is_set():
                return
            self.cancel.set()
        self.inbox.put(STOP)
        self._show(phase="stopping", message="SafeMate를 종료하고 있어요. 저장 중이면 끝날 때까지 기다려요(최대 120초).",
                   hint="", code="", actions=())
        threading.Thread(target=self._interrupt, name="interrupt", daemon=True).start()

    def _interrupt(self) -> None:
        while not self.finished.is_set():
            if self.interruptible.is_set():
                server, client = self.server, self.client
                with contextlib.suppress(OSError, rt.RuntimeProblem):
                    if server:
                        server.abort()
                if client and not self.client_ready:
                    client.cancel_start()
            time.sleep(0.2)

    # %% 3-2. 상태 바꾸기와 사용자 선택
    def _show(self, **changes: Any) -> None:
        with self.lock:
            if self.cancel.is_set() and changes.get("phase") not in (None, "stopping", "stopped"):
                return                     # 종료를 누른 뒤에는 다른 화면으로 돌아가지 않는다
            for key, value in changes.items():
                setattr(self.state, key, value)

    def _problem(self, problem: rt.RuntimeProblem, phase: str, actions: tuple[str, ...], **more: Any) -> None:
        log(f"{problem.code} {problem.message}")
        self._show(phase=phase, message=problem.message, hint=problem.hint, code=problem.code, actions=actions, **more)

    def _step(self, index: int, message: str) -> None:
        self._check_cancel()
        with self.lock:
            self.state.steps = ["done"] * index + ["now"] + ["wait"] * (len(STEPS) - index - 1)
        self._show(phase="preparing", message=message, hint="", code="", actions=(STOP,))
        log(f"[{index + 1}/{len(STEPS)}] {STEPS[index]}")

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled

    def _clear_inbox(self) -> None:
        with contextlib.suppress(queue.Empty):
            while True:
                self.inbox.get_nowait()

    def _ask(self, problem: rt.RuntimeProblem, actions: tuple[str, ...], **more: Any) -> str:
        """버튼을 보여 주고 사용자가 고를 때까지 기다린다. 앞 화면에서 누른 버튼은 쓰지 않는다."""
        self._check_cancel()
        self._clear_inbox()
        self._problem(problem, "choice", actions, **more)
        while True:
            self._check_cancel()
            action = self.inbox.get()
            self._check_cancel()
            if action in actions:
                return action

    def _browse(self, url: str) -> bool:
        """브라우저 열기. 실패하면 주소를 직접 열도록 안내한다."""
        try:
            opened = bool(url) and bool(self.parts.open_browser(url))
        except Exception as error:  # noqa: BLE001 - 브라우저를 열지 못해도 SafeMate는 계속 실행한다
            log(f"브라우저 열기 오류: {type(error).__name__}")
            opened = False
        if not opened:
            self._show(hint=f"브라우저가 열리지 않으면 주소를 직접 입력해 주세요: {url}")
        return opened

    def _record(self, result: dict[str, Any], cause: str) -> None:
        try:
            self.parts.record(result, cause)
        except OSError as error:
            log(f"GPU 확인 기록을 저장하지 못했어요: {type(error).__name__}")

    def _gpu_label(self) -> str:
        """LLM과 임베딩을 모두 확인했을 때만 '확인'. 하나라도 실패하면 '실패'"""
        if self.profile == "cpu":
            return "cpu"
        if not self.embedding_ok or self.llm_status not in (rt.VERIFIED, rt.UNCONFIRMED):
            return rt.FAILED
        return self.llm_status

    # %% 3-3. 전체 흐름 (작업 스레드)
    def run(self) -> int:
        mode = "gpu"
        try:
            while True:
                try:
                    self.interruptible.set()
                    self._prepare(mode)
                    self.interruptible.clear()
                    mode = self._watch()          # 종료는 Cancelled, 직접 고른 CPU는 "cpu"
                    self._show(phase="preparing", message="CPU로 다시 시작하고 있어요.", hint="", code="", url="", gpu=None,
                               actions=(STOP,))
                    self._cleanup()
                    self._stop_if_leftover()
                except NeedChoice as need:
                    self._check_cancel()
                    with self.lock:
                        self.state.steps = ["fail" if step == "now" else step for step in self.state.steps]
                    self._show(phase="preparing", message="시작한 프로그램을 정리하고 있어요.", hint="", code="", url="", actions=(STOP,))
                    self._cleanup()
                    self._stop_if_leftover()
                    chosen = need.chosen or self._ask(need.problem, need.actions)
                    if chosen == CPU:
                        mode = "cpu"
                finally:
                    self.interruptible.clear()
        except Cancelled:
            pass
        except Exception as error:  # noqa: BLE001 - 예상하지 못한 오류가 나도 반드시 정리한다
            log("예상하지 못한 오류\n" + traceback.format_exc())
            self.fatal = rt.RuntimeProblem("SM-99", "예상하지 못한 문제가 생겨 SafeMate를 종료했어요.",
                                           f"SafeMate를 다시 시작해 주세요. ({type(error).__name__})")
            self._problem(self.fatal, "stopping", ())
        finally:
            self.cancel.set()
            try:
                self._cleanup()
            finally:
                self.finished.set()
                self._finish()
        return 1 if self.leftover or self.fatal else 0

    def _stop_if_leftover(self) -> None:
        """앞에서 시작한 프로세스가 남았으면 새로 시작하지 않는다."""
        if self.leftover:
            self._ask(rt.RuntimeProblem("SM-60", "앞에서 시작한 프로그램이 아직 끝나지 않았어요.",
                                        "[종료]를 누르고 잠시 뒤 다시 시작해 주세요."), (STOP,))

    def _finish(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            if read_instance(self.instance_path).get("pid") == os.getpid():
                self.instance_path.unlink(missing_ok=True)
        forced = " 마지막 요청은 저장됐는지 확인하지 못했어요(결과 미확인)." if self.forced else ""
        if self.leftover:
            self._show(phase="stopped", code="SM-60", actions=(), url="",
                       message="일부 프로그램이 아직 끝나지 않았어요." + forced,
                       hint="잠시 뒤에도 문제가 있으면 컴퓨터를 다시 시작해 주세요.")
        elif self.fatal:
            self._show(phase="stopped", code=self.fatal.code, message=self.fatal.message + forced, hint=self.fatal.hint,
                       actions=(), url="")
        else:
            self._show(phase="stopped", code="", message="SafeMate를 종료했어요." + forced, hint="", actions=(), url="")
        log(f"종료 완료 (남은 프로세스: {'있음' if self.leftover else '없음'}, 백엔드 강제 종료: {'예' if self.forced else '아니요'})")

    # %% 3-4. 준비 1~6단계
    def _prepare(self, mode: str) -> None:
        parts = self.parts
        self.llm_status, self.embedding_ok = None, False
        self._show(gpu=None, note="", url="")
        try:
            # 1. 설치 파일과 장치. GPU가 없으면 CPU로 바꾸지 않고 물어본다.
            self._step(0, "설치 상태와 그래픽 장치를 확인하고 있어요.")
            parts.check_install()
            self.profile = "cpu" if mode == "cpu" else rt.pick_profile(parts.gpu_names())
            if self.profile is None:
                raise NeedChoice(rt.RuntimeProblem("SM-32", "SafeMate가 사용할 수 있는 GPU를 찾지 못했어요.",
                                                   "NVIDIA 또는 Intel Arc와 그래픽 드라이버를 확인해 주세요."), (RETRY, CPU, STOP))
            # 2. 전용 서버와 모델. 이미 켜져 있는 Ollama는 조회만 한다.
            self._step(1, "SafeMate 전용 AI 서버를 시작하고 있어요.")
            existing = parts.inspect_existing()
            self._show(note=existing_note(existing))
            self.server = parts.make_server(self.profile)
            self.server.start()
            self._check_cancel()
            parts.check_model(self.server.port, existing)
            # 3. LLM의 GPU 추론(G1~G4). 직접 고른 CPU에서는 GPU를 확인하지 않는다.
            if self.profile == "cpu":
                self._step(2, "CPU로 실행하도록 선택했어요. GPU 확인은 하지 않아요.")
                self._show(gpu="cpu")
            else:
                self._step(2, "AI가 실제로 GPU에서 실행되는지 확인하고 있어요. 처음에는 1분 정도 걸릴 수 있어요.")
                self._show(gpu="checking")
                self._verify_first(existing)
            # 4. 백엔드: 임베딩(G5)과 RAG
            self._step(3, "안내 자료를 준비하고 있어요. 처음에는 시간이 걸릴 수 있어요.")
            self.client, self.client_ready = parts.make_client(self.server, self.profile, self.base_env, self.proxies), False
            facts = self._start_backend()
            self._check_embedding(facts)
            # 5. A와 B가 같은 전용 서버와 모델을 쓰는지
            self._step(4, "외출 안내와 생활 지원이 같은 AI를 쓰는지 확인하고 있어요.")
            targets = rt.judge_targets(facts.get("targets"), self.server)
            if not targets["ok"]:
                raise NeedChoice(rt.RuntimeProblem("SM-43", "외출 안내와 생활 지원의 AI 설정이 서로 달라요.", NEED_INSTALL))
            if self.profile != "cpu" and parts.placement(self.server) != "full":
                raise NeedChoice(rt.RuntimeProblem("SM-42", "안내 자료를 준비하는 동안 AI 모델이 GPU에서 벗어났어요.",
                                                   "GPU를 많이 쓰는 다른 프로그램이 있는지 확인해 주세요."), (RETRY, CPU, STOP))
            # 6. 화면: 실제로 응답한 뒤에만 브라우저를 연다.
            self._step(5, "화면을 준비하고 있어요.")
            self.interruptible.clear()         # 화면이 열리면 질문이 올 수 있으므로, 여기부터는 정해진 순서로만 종료한다
            url = self._open_page()
        except rt.RuntimeProblem as problem:
            self._check_cancel()
            raise NeedChoice(problem) from problem
        except (Cancelled, NeedChoice):
            self._check_cancel()
            raise
        except Exception as error:  # noqa: BLE001 - 준비 중 오류는 정리한 뒤 다시 시도할 수 있게 한다
            self._check_cancel()
            log("준비 중 오류\n" + traceback.format_exc())
            raise NeedChoice(rt.RuntimeProblem("SM-99", "준비하는 중 예상하지 못한 문제가 생겼어요.",
                                               f"다시 확인해도 같으면 로그를 확인해 주세요. ({type(error).__name__})")) from error
        self._check_cancel()
        with self.lock:
            self.state.steps = ["done"] * len(STEPS)
        first = not self.browser_opened
        self._show_running(url, "SafeMate를 사용할 수 있어요." if first else
                           "SafeMate를 다시 시작했어요. 이전 브라우저 화면은 닫고 [브라우저 열기]를 눌러 주세요."
                           + (" 다시 시작하기 전의 마지막 요청은 저장됐는지 확인하지 못했어요(결과 미확인)." if self.forced else ""))
        if first:
            self.browser_opened = True        # 성공 여부와 관계없이 자동으로는 한 번만 연다
            self._browse(url)

    def _show_running(self, url: str, message: str) -> None:
        self._show(phase="running", url=url, gpu=self._gpu_label(), message=message, hint=KEEP_OPEN, code="", actions=(OPEN, STOP))

    def _verify_first(self, existing: dict[str, Any]) -> None:
        """첫 GPU 확인. 실패면 CPU로 바꾸지 않고 멈추며, 측정할 수 없을 때만 '미확인'으로 계속할 수 있다."""
        result = self.parts.verify(self.server)
        self._check_cancel()
        self._record(result, "시작")
        self.llm_status = result["status"]
        if self.llm_status == rt.VERIFIED:
            return
        if self.llm_status == rt.UNCONFIRMED:
            action = self._ask(unconfirmed_problem(), (RETRY, CPU, CONTINUE, STOP), gpu=rt.UNCONFIRMED)
            if action == CONTINUE:
                log("사용자가 'GPU 추론 미확인' 상태로 계속하기를 선택함 (통과로 세지 않음)")
                return
            raise NeedChoice(unconfirmed_problem(), (action,), chosen=action)
        self._show(gpu=rt.FAILED)
        raise NeedChoice(failed_problem(result, existing), (RETRY, CPU, STOP))

    def _start_backend(self) -> dict[str, Any]:
        try:
            ready = self.client.start()
        except ui_client.BackendGone as error:
            self._check_cancel()
            raise NeedChoice(rt.RuntimeProblem("SM-40", "SafeMate 백엔드를 시작하지 못했어요.", NEED_INSTALL)) from error
        self._check_cancel()
        self.client_ready = True
        status, facts = ready.get("status") or {}, ready.get("facts")
        facts = facts if isinstance(facts, dict) else {}
        # 임베딩 장치 실패는 아래에서 더 자세히 안내하므로, 여기서는 자료·서버 문제만 본다.
        if status.get("level") == "partial":
            raise NeedChoice(rt.RuntimeProblem("SM-44", f"준비하지 못한 기능이 있어요. {status.get('text') or ''}".strip(), NEED_INSTALL))
        self.backend_level = status.get("level")
        return facts

    def _check_embedding(self, facts: dict[str, Any]) -> None:
        result = rt.judge_embedding(facts.get("embedding"), self.profile or "")
        self._record({"status": "embedding_ok" if result["ok"] else "embedding_failed", "checks": {"G5": result}},
                     "임베딩(CPU 직접 선택)" if self.profile == "cpu" else "임베딩")
        self.embedding_ok = result["ok"]
        if not result["ok"]:
            if self.profile == "cpu":
                raise NeedChoice(rt.RuntimeProblem("SM-41", "안내 자료를 준비하지 못했어요.", NEED_INSTALL))
            self._show(gpu=rt.FAILED)
            raise NeedChoice(rt.RuntimeProblem("SM-41", "안내 자료를 찾는 기능이 GPU에서 실행되지 않았어요.",
                                               "그래픽 드라이버와 설치 상태를 확인해 주세요. CPU로 바꾸지 않았어요."), (RETRY, CPU, STOP))
        if self.backend_level != "ok":
            raise NeedChoice(rt.RuntimeProblem("SM-40", "SafeMate 백엔드를 준비하지 못했어요.", NEED_INSTALL))

    def _open_page(self) -> str:
        """비어 있는 포트에서 화면을 열고, 실제 응답과 주소(127.0.0.1)를 확인한다. 포트를 쓰는 다른 프로그램은 건드리지 않는다."""
        used = self.parts.used_ports()
        for port in [port for port in UI_PORTS if port not in used] + [rt.free_port()]:
            self._check_cancel()
            self.page = self.parts.make_page(self.client)
            self.page.on_stop = self.request_stop      # 웹 화면의 종료도 상태 창과 같은 순서로 정리한다
            try:
                self.page.start(port)
            except OSError:                    # 확인한 뒤 다른 프로그램이 먼저 쓴 경우: 다음 포트로
                log(f"화면 포트 {port}을(를) 쓸 수 없어 다음 포트를 사용합니다.")
                self.page.close()
                self.page = None
                continue
            end = time.monotonic() + PAGE_WAIT
            while True:
                self._check_cancel()
                if self.parts.page_ready(port):
                    break
                if time.monotonic() >= end:
                    raise NeedChoice(rt.RuntimeProblem("SM-51", "SafeMate 화면이 응답하지 않아요.", "다시 확인해 주세요."))
                time.sleep(0.2)
            if not self.parts.owned_page(port, os.getpid()):
                raise NeedChoice(rt.RuntimeProblem("SM-52", "SafeMate 화면 주소가 안전한지 확인하지 못해 열지 않았어요.",
                                                   "다른 프로그램이 같은 포트를 쓰는지 확인해 주세요."))
            write_instance(self.instance_path, port)
            return f"http://{rt.LOCAL}:{port}"
        raise NeedChoice(rt.RuntimeProblem("SM-50", "SafeMate 화면에 쓸 수 있는 포트를 찾지 못했어요.",
                                           "사용하지 않는 프로그램을 닫고 다시 확인해 주세요."))

    # %% 3-5. 실행 중 감시와 복구
    def _watch(self) -> str:
        """사용 중 상태를 살핀다. 종료하면 Cancelled, 사용자가 CPU를 확정하면 "cpu"를 돌려준다."""
        failed = False                        # 자동 복구에 실패해 사용자의 선택을 기다리는 중
        frozen = False
        while True:
            self._check_cancel()
            with contextlib.suppress(queue.Empty):
                action = self.inbox.get(timeout=0.3)
                self._check_cancel()
                if action not in self.snapshot().actions:
                    continue                   # 화면이 바뀌기 전에 한 번 더 누른 버튼은 실행하지 않는다
                if action == CPU:
                    self._show(phase="blocked", code="", actions=(CPU_YES, CPU_NO, STOP),
                               message="CPU로 바꾸려면 SafeMate를 새로 시작해야 해요.",
                               hint="지금 대화와 확인 카드가 사라지고 새 시연으로 시작해요. 이미 저장한 기록 파일은 지우지 않아요.")
                elif action == CPU_YES:
                    return "cpu"
                elif action == CPU_NO:
                    self._blocked_again()
                elif action == CONTINUE:
                    failed = not self._unlock()
                elif action == RETRY:
                    failed = not self._recover("사용자 다시 확인")
                continue
            # 1. 백엔드가 끝났거나 응답하지 않으면 다시 시작하거나 요청을 다시 보내지 않는다.
            if self.client.gone_reason:
                self._ask(rt.RuntimeProblem("SM-45", "SafeMate 백엔드가 멈췄어요. 마지막 요청은 저장됐는지 확인하지 못했어요(결과 미확인).",
                                            "[종료]를 누른 뒤 SafeMate를 다시 시작해 주세요. 이전 대화는 다시 볼 수 없어요."), (STOP,))
            if self.client.alive == frozen:
                frozen = not frozen
                if frozen or not failed:
                    self._show(hint="백엔드의 응답을 기다리고 있어요. 계속 응답하지 않으면 [종료]를 눌러 주세요." if frozen else KEEP_OPEN)
                else:
                    self._blocked_again()
            # 2. 전용 서버가 끝났거나 새 질문이 막혔으면 문제마다 한 번만 자동으로 복구한다.
            if failed:
                continue
            if not self.server.alive:
                soon = time.monotonic() - self.last_recovery < AUTO_RECOVER_GAP
                failed = not self._recover("전용 서버 종료", repeated=soon)
            elif self.client.gpu_locked.is_set():
                failed = not self._recover(f"새 질문 차단({self.client.gpu_lock_state})")

    def _recover(self, cause: str, *, repeated: bool = False) -> bool:
        """새 질문을 막은 것을 확인한 뒤 한 번만 복구한다. 성공하면 True. 실패하면 막아 둔 채 사용자가 고르게 한다."""
        self._check_cancel()
        choices = (RETRY, STOP) if self.profile == "cpu" else (RETRY, CPU, STOP)
        log(f"복구 시작: {cause}")
        self._show(phase="recovering", hint="확인이 끝날 때까지 새 질문을 보낼 수 없어요. 확인 카드와 입력한 내용은 그대로 있어요.",
                   message="AI 서버를 다시 확인하고 있어요.", code="", actions=(STOP,), **({} if self.profile == "cpu" else {"gpu": "checking"}))
        try:
            if self.profile == "cpu":
                return self._recover_cpu(repeated)
            # 1. 변경 작업 줄에서 막는다. 응답이 왔다면 처리 중인 질문이 없으므로 모델을 내려도 된다.
            if not self.client.lock_gpu():
                if self.server.alive:          # 그사이 정상으로 돌아와 막지 않았다면 복구할 것이 없다
                    self.client.gpu_locked.clear()
                    self._show_running(self.state.url, "SafeMate를 사용할 수 있어요.")
                    return True
                raise rt.RuntimeProblem("SM-46", "새 질문을 막지 못해 복구를 시작하지 않았어요.", "다시 확인해 주세요.")
            if repeated:
                raise rt.RuntimeProblem("SM-47", "AI 서버가 짧은 시간에 다시 멈췄어요.", "자동으로 반복하지 않았어요. 원인을 확인한 뒤 골라 주세요.")
            # 2. 서버 재시작 또는 모델 재적재 → G1~G4 재확인 (한 번)
            self.last_recovery = time.monotonic()
            self.interruptible.set()
            try:
                result = self.parts.recover(self.server)
            finally:
                self.interruptible.clear()
            self._check_cancel()
            self._record(result, cause)
            self.llm_status = result["status"]
        except (rt.RuntimeProblem, ui_client.BackendGone, TimeoutError, RuntimeError, OSError) as error:
            self._check_cancel()
            self.llm_status = rt.FAILED
            problem = error if isinstance(error, rt.RuntimeProblem) else rt.RuntimeProblem(
                "SM-46", "처리 중인 질문이 끝났는지 확인하지 못해 복구를 시작하지 않았어요.", "잠시 뒤 다시 확인해 주세요.")
            # 같은 포트를 되찾지 못한 경우(SM-12)와 앞 서버가 남은 경우(SM-14)는 다시 시작해야 한다.
            only_stop = problem.code in ("SM-12", "SM-14")
            return self._blocked(problem, (STOP,) if only_stop else choices)
        # 3. 확인된 경우에만 자동으로 차단을 푼다. 막혔던 질문을 다시 보내지는 않는다.
        if self.llm_status == rt.VERIFIED:
            return self._unlock()
        if self.llm_status == rt.UNCONFIRMED:
            return self._blocked(unconfirmed_problem(), (RETRY, CPU, CONTINUE, STOP))
        return self._blocked(failed_problem(result, {}), choices)

    def _recover_cpu(self, repeated: bool) -> bool:
        """직접 고른 CPU 실행에서 전용 서버가 끝난 경우: 같은 주소에서 한 번 다시 시작한다."""
        if self.server.alive:
            self._show_running(self.state.url, "SafeMate를 사용할 수 있어요.")
            return True
        if repeated:
            raise rt.RuntimeProblem("SM-47", "AI 서버가 짧은 시간에 다시 멈췄어요.", "자동으로 반복하지 않았어요. 원인을 확인한 뒤 골라 주세요.")
        self.last_recovery = time.monotonic()
        self.server.restart()
        self.parts.check_model(self.server.port)
        self._show_running(self.state.url, "AI 서버를 다시 시작했어요. 필요한 질문은 다시 보내 주세요.")
        return True

    def _unlock(self) -> bool:
        """백엔드가 적재 상태를 한 번 더 확인하고 차단을 풀었을 때만 True"""
        try:
            unlocked = self.client.unlock_gpu()
        except (ui_client.BackendGone, TimeoutError, RuntimeError):
            unlocked = False
        self._check_cancel()
        if not unlocked:
            self.llm_status = rt.FAILED
            return self._blocked(rt.RuntimeProblem("SM-48", "AI 모델이 GPU에 있는지 확인하지 못해 새 질문을 계속 막고 있어요.",
                                                   "다시 확인해 주세요. CPU로 바꾸지 않았어요."), (RETRY, CPU, STOP))
        self._show_running(self.state.url, "다시 사용할 수 있어요. 막혔던 질문은 자동으로 보내지 않았으니 필요하면 다시 보내 주세요.")
        return True

    def _blocked(self, problem: rt.RuntimeProblem, actions: tuple[str, ...]) -> bool:
        self._clear_inbox()
        self.blocked = (problem, actions)
        self._problem(problem, "blocked", actions, gpu=self._gpu_label())
        return False

    def _blocked_again(self) -> None:
        problem, actions = self.blocked
        self._problem(problem, "blocked", actions)

    # %% 3-6. 정리: 화면 → 백엔드 → 전용 서버
    forced = False                         # 백엔드를 강제 종료한 적이 있음 (그때의 마지막 요청은 결과 미확인)
    fatal: rt.RuntimeProblem | None = None
    backend_level: str | None = None
    blocked: tuple[rt.RuntimeProblem, tuple[str, ...]] = (rt.RuntimeProblem("SM-99", ""), (STOP,))

    def _cleanup(self) -> None:
        """직접 시작한 것만 정리한다. 한 단계에서 오류가 나도 나머지를 계속 정리하고, 남은 프로세스가 있으면 기록한다."""
        page, client, server, ready = self.page, self.client, self.server, self.client_ready
        self.page = self.client = self.server = None
        self.client_ready = False
        left: set[int] = set()

        def attempt(what: str, work: Callable[[], Any]) -> Any:
            try:
                return work()
            except Exception as error:  # noqa: BLE001
                log(f"{what} 정리 오류: {type(error).__name__}")
                self.leftover = True
                return None

        # 1. 화면을 먼저 닫아 새 요청을 받지 않는다.
        if page:
            attempt("화면", page.close)
        # 2. 백엔드: 처리 중인 저장을 기다린다. 준비가 끝나기 전이면 세션이 없으므로 기다리지 않는다.
        if client and client.proc:
            tree = attempt("백엔드 확인", lambda: self.parts.process_tree(client.proc.pid))
            attempt("백엔드", lambda: client.close(ui_client.SHUTDOWN_WAIT if ready else 0))
            self.forced = self.forced or (ready and client.forced)
            if tree:
                left |= attempt("백엔드 확인", tree.wait) or set()
        # 3. 전용 서버: Job 안의 프로세스만 끝낸다.
        if server:
            left |= attempt("전용 서버", server.stop) or set()
        if left:
            log(f"끝나지 않은 프로세스: {sorted(left)}")
            self.leftover = True


def unconfirmed_problem() -> rt.RuntimeProblem:
    return rt.RuntimeProblem("SM-33", "모델은 GPU에 있지만 실제로 GPU로 실행되는지 잴 수 없어요.",
                             "계속하면 'GPU 추론 미확인'으로 표시하며, GPU 검증을 통과한 것으로 세지 않아요.")


def failed_problem(result: dict[str, Any], existing: dict[str, Any]) -> rt.RuntimeProblem:
    busy = any(state in ("full", "partial") for state in (existing.get("models") or {}).values())
    hint = ("이미 켜져 있는 Ollama가 GPU 메모리를 쓰고 있어요. 필요하면 직접 종료한 뒤 다시 확인해 주세요." if busy else
            "그래픽 드라이버와 GPU를 많이 쓰는 다른 프로그램을 확인해 주세요.")
    reason = result.get("reason")
    return rt.RuntimeProblem("SM-34", "AI가 GPU에서 실행되는지 확인하지 못했어요." + (f" ({reason})" if reason else ""),
                             hint + " CPU로 바꾸지 않았어요.")


def existing_note(existing: dict[str, Any]) -> str:
    """이미 켜져 있는 Ollama 안내 (조회만 했고, 종료하거나 쓰지 않음)"""
    if not existing.get("running"):
        return ""
    words = {"full": "GPU", "partial": "GPU와 CPU", "cpu": "CPU"}
    places = sorted({words.get(state, "위치 미확인") for state in (existing.get("models") or {}).values()})
    loaded = f" 올라간 모델: {', '.join(places)}." if places else ""
    return f"이미 켜져 있는 Ollama({existing.get('version') or '버전 미확인'})는 그대로 두고 사용하지 않아요.{loaded}"


# %% 4. 중복 실행
# 핵심 요약: 실행 중인지는 Windows 잠금으로 정한다. 상태 파일은 화면 주소를 찾는 데만 쓰고, pid·시작 시각·포트 주인이 맞을 때만 믿는다.
def read_instance(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("형식 오류")
    return data


def write_instance(path: Path, port: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pid": os.getpid(), "started": rt.process_started(os.getpid()), "port": port}), encoding="utf-8")
    os.replace(temporary, path)


def running_url(path: Path) -> str | None:
    """실행 중인 SafeMate의 화면 주소. 확인할 수 없으면 None (어떤 프로세스도 종료하지 않음)"""
    try:
        data = read_instance(path)
        pid, port, started = data["pid"], data["port"], data["started"]
        if not all(type(value) is int for value in (pid, port, started)):
            return None
        if rt.process_started(pid) == started and owned_page(port, pid) and page_ready(port):
            return f"http://{rt.LOCAL}:{port}"
    except (OSError, ValueError, KeyError):
        pass
    return None


def clear_stale_instance(path: Path) -> None:
    """강제 종료로 남은 상태 파일만 지운다. 중복 실행 잠금을 얻은 뒤에만 부르며, 어떤 프로세스도 종료하지 않는다."""
    try:
        if path.exists():
            path.unlink()
            log("앞의 실행이 남긴 상태 파일을 정리했어요.")
    except OSError as error:               # 지우지 못해도 주소를 믿기 전에 모두 다시 확인하므로 계속 실행한다
        log(f"남은 상태 파일을 지우지 못했어요: {type(error).__name__}")


def open_running(path: Path, open_browser: Callable[[str], Any] = webbrowser.open) -> str:
    """두 번째 실행: 확인된 화면만 연다. 새 서버를 시작하거나 앞의 실행을 끝내지 않는다. 사용자에게 보여 줄 안내를 돌려준다."""
    url = running_url(path)
    if url is None:
        return "SafeMate가 이미 실행 중이에요. 준비하거나 종료하고 있을 수 있으니 열려 있는 SafeMate 상태 창을 확인해 주세요."
    if open_browser(url):
        return ""
    return f"SafeMate가 이미 실행 중이에요. 브라우저에서 이 주소를 열어 주세요: {url}"


# %% 5. 상태 창 (tkinter)
# 핵심 요약: 0.2초마다 상태를 읽어 다시 그린다. 작업 스레드는 창을 직접 건드리지 않는다.
MARKS = {"wait": "○", "now": "▶", "done": "✓", "fail": "✕"}


class Window:
    def __init__(self, engine: Engine, root: Any = None):
        import tkinter as tk
        from tkinter import messagebox
        self.engine, self.ask_yes = engine, messagebox.askyesno
        self.root = root or tk.Tk()
        self.root.title("SafeMate")
        self.root.minsize(520, 420)
        self.root.protocol("WM_DELETE_WINDOW", self.close_clicked)
        font = "맑은 고딕"
        frame = tk.Frame(self.root, padx=24, pady=18)
        frame.pack(fill="both", expand=True)

        def label(size: int, bold: bool = False, **options: Any) -> Any:
            made = tk.Label(frame, font=(font, size, "bold" if bold else "normal"), anchor="w", justify="left", wraplength=480, **options)
            made.pack(fill="x", pady=2)
            return made
        label(16, True, text="SafeMate 실행")
        self.steps = [label(11) for _ in STEPS]
        self.gpu = label(11, True)
        self.message = label(12, True)
        self.hint = label(11)
        self.url = label(11)
        self.note = label(10)
        self.buttons = tk.Frame(frame, pady=10)
        self.buttons.pack(fill="x")
        self.shown: State | None = None
        self.closing = False
        self.draw()

    def draw(self) -> None:
        import tkinter as tk
        state = self.engine.snapshot()
        if state != self.shown:
            for index, made in enumerate(self.steps):
                made.config(text=f"{MARKS[state.steps[index]]}  [{index + 1}/{len(STEPS)}] {STEPS[index]}")
            self.gpu.config(text=f"GPU 상태: {GPU_TEXT[state.gpu]}")
            self.message.config(text=state.message)
            self.hint.config(text=state.hint + (f"  (오류 번호 {state.code})" if state.code else ""))
            self.url.config(text=f"화면 주소: {state.url}" if state.url else "")
            self.note.config(text=state.note)
            if self.shown is None or state.actions != self.shown.actions:
                for old in self.buttons.winfo_children():
                    old.destroy()
                for row, action in enumerate(state.actions):
                    tk.Button(self.buttons, text=ACTION_TEXT[action], font=("맑은 고딕", 11), padx=12, pady=6,
                              command=lambda chosen=action: self.engine.post(chosen)).grid(row=row // 2, column=row % 2, padx=4, pady=4,
                                                                                          sticky="w")
            before = self.shown.phase if self.shown else None
            self.shown = state
            # 웹 화면에서 종료하면 이 창이 브라우저에 가려져 있을 수 있다. 종료를 시작할 때와 알릴 문제가 있을 때 한 번씩 앞으로 보인다.
            if state.phase != before and (state.phase == "stopping" or state.phase == "stopped" and self.must_read(state)):
                self.bring_to_front()
        if state.phase == "stopped" and not self.closing:
            self.closing = True
            # 정상 종료면 창을 바로 닫고, 알려야 할 문제가 있으면 읽을 수 있게 창을 남긴다.
            if not self.must_read(state):
                self.root.after(600, self.root.destroy)
                return
        self.root.after(200, self.draw)

    @staticmethod
    def must_read(state: State) -> bool:
        """종료한 뒤에도 사용자가 읽어야 하는 안내가 있는지 (남은 프로그램, 오류, 결과 미확인)"""
        return bool(state.code) or "결과 미확인" in state.message

    def bring_to_front(self) -> None:
        """창을 잠깐 맨 위에 두었다가 되돌린다. 항상 위에 고정하지 않으며, 실패해도 종료는 계속한다."""
        import tkinter as tk
        with contextlib.suppress(tk.TclError):
            if self.root.state() == "iconic":
                self.root.deiconify()
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(500, lambda: self.root.attributes("-topmost", False))

    def close_clicked(self) -> None:
        """창의 닫기(X): 실행 중이면 확인한 뒤 [종료]와 같은 순서로 정리한다."""
        phase = self.engine.snapshot().phase
        if phase == "stopped":
            self.root.destroy()
        elif phase != "stopping" and (phase == "preparing" or self.ask_yes("SafeMate", "SafeMate를 종료할까요?\n지금 대화는 다시 볼 수 없어요.")):
            self.engine.request_stop()

    def loop(self) -> None:
        self.root.mainloop()


# %% 6. 터미널 표시 (--console)
def console_loop(engine: Engine, read: Callable[[str], str] = input, write: Callable[[str], None] = print) -> None:
    """상태가 바뀔 때마다 한 번 출력하고, 선택이 필요하면 번호를 받는다. Ctrl+C를 누르면 정리한 뒤 끝낸다."""
    shown: State | None = None
    while True:
        try:
            state = engine.snapshot()
            if state != shown:
                shown = state
                write(f"[{state.phase}] {' '.join(MARKS[s] for s in state.steps)} | GPU: {GPU_TEXT[state.gpu]} | {state.message} {state.hint}"
                      + (f" ({state.code})" if state.code else "") + (f" | {state.url}" if state.url else ""))
            if state.phase == "stopped":
                return
            if state.phase in ("choice", "blocked") and state.actions:
                numbered = dict(enumerate(state.actions, 1))
                answer = read(" / ".join(f"{n}. {ACTION_TEXT[a]}" for n, a in numbered.items()) + " > ").strip()
                if answer.isdigit() and int(answer) in numbered:
                    engine.post(numbered[int(answer)])
            time.sleep(0.3)
        except (KeyboardInterrupt, EOFError):
            engine.request_stop()


# %% 7. 시작
def use_log_file() -> None:
    """바로가기(pythonw)에는 터미널이 없으므로 출력을 실행 로그 파일로 보낸다."""
    if sys.stdout is None or sys.stderr is None:
        path = rt.new_log(rt.LOG_DIR, "launcher")
        stream = path.open("a", encoding="utf-8", buffering=1, errors="replace")
        sys.stdout, sys.stderr = sys.stdout or stream, sys.stderr or stream
        rt.prune_logs(rt.LOG_DIR, "launcher", keep=path)


def skip_proxy_for_local() -> None:
    """이 프로세스의 화면 준비 확인(127.0.0.1)이 프록시를 거치지 않게 한다. 실행기 프로세스에만 적용한다."""
    old = os.environ.get("NO_PROXY", "")
    items = [item.strip() for item in old.split(",") if item.strip()]
    os.environ["NO_PROXY"] = ",".join(dict.fromkeys([*items, rt.LOCAL, "localhost"]))


def show_message(text: str) -> None:
    import tkinter as tk
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("SafeMate", text)
    root.destroy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SafeMate 실행기")
    parser.add_argument("--console", action="store_true", help="상태 창 대신 터미널에 진행 상황을 표시")
    args = parser.parse_args(argv)
    use_log_file()
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")
    # 1. 한 번에 하나만 실행한다. 이미 실행 중이면 확인된 화면만 연다.
    instance = rt.SingleInstance()
    if not instance.first:
        message = open_running(INSTANCE_PATH)
        if message:
            print(message) if args.console else show_message(message)
        return 0
    worker = None
    try:
        clear_stale_instance(INSTANCE_PATH)
        # 2. 작업은 별도 스레드에서, 창은 주 스레드에서 실행한다.
        engine = Engine()
        skip_proxy_for_local()
        result: dict[str, int] = {}
        worker = threading.Thread(target=lambda: result.update(code=engine.run()), name="engine", daemon=True)
        worker.start()
        try:
            if args.console:
                console_loop(engine)
            else:
                Window(engine).loop()
        finally:
            # 3. 창에 문제가 생겨도 정리가 끝날 때까지 기다린 뒤 프로그램을 끝낸다.
            engine.request_stop()
            worker.join()
        return result.get("code", 1)
    finally:
        instance.release()


def run_program() -> int:
    """시작 자체에 실패해도 이유를 보여 준다(바로가기에는 터미널이 없으므로 창으로 알림)."""
    try:
        return main()
    except Exception as error:  # noqa: BLE001
        log("실행 오류\n" + traceback.format_exc())
        text = f"SafeMate를 시작하지 못했어요. {NEED_INSTALL} (오류 번호 SM-98, {type(error).__name__})"
        print(text) if "--console" in sys.argv else show_message(text)
        return 1


if __name__ == "__main__":
    exit_code = run_program()
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(exit_code)        # 정리는 이미 끝났다. 화면 서버의 스레드가 남아 있어도 프로그램을 끝낸다
