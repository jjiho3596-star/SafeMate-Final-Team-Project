"""SafeMate 8단계 실행기 테스트 (화면 환경 .venv-ui에서 실행, 실제 Ollama·Qwen·GPU 추론 없음)

핵심 요약
- S층: 준비 순서, 브라우저 실행 횟수, 단계별 실패와 정리, GPU 실패·미확인·CPU 직접 선택, 포트 충돌, 준비 중 취소
- R층: 사용 중 복구 — 새 질문을 막은 것을 확인한 뒤 한 번만 복구, 자동 재전송 없음, CPU로 바꾸기 전 확인
- C층: 화면 → 백엔드 → 전용 서버 순서의 정리, 정리 오류와 남은 프로세스 알림
- I층: 중복 실행 — 확인된 화면만 열고, 앞의 실행이나 다른 프로그램을 끝내지 않음
- T층: 상태 창(tkinter)과 터미널 표시
- P층: 가짜 AI 서버·백엔드를 실제 프로세스로 실행하고 실제 Gradio 화면을 열어 시작 → 복구 → 종료, 실행기 강제 종료를 확인한다.
       모든 서버는 127.0.0.1에서만 연다. 실제 브라우저는 열지 않는다.
실행: .venv-ui\\Scripts\\python.exe test_safemate_launcher.py -v
"""

# %% 공통 라이브러리와 가짜 부품
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # 이 테스트 프로세스에서만 (전역 설정 변경 아님)

import safemate_launcher as sl  # noqa: E402
import safemate_runtime as rt  # noqa: E402
import test_safemate_runtime as tr  # noqa: E402
import ui_client  # noqa: E402

ROOT = Path(__file__).resolve().parent
ARC = ["Intel(R) Arc(TM) 140T GPU (16GB)"]
OK = {"status": rt.VERIFIED, "checks": {}, "reason": ""}
UNSURE = {"status": rt.UNCONFIRMED, "checks": {}, "reason": "잴 수 없음"}
BAD = {"status": rt.FAILED, "checks": {}, "reason": "GPU 사용이 늘지 않음"}


def facts(device: str, url: str) -> dict:
    places = {key: f"{device}:0" if device != "cpu" else "cpu" for key in ("weights", "token_input", "token_output", "embedding")}
    target = {"url": url, "model": rt.MODEL, "num_ctx": rt.NUM_CTX}
    return {"embedding": {"requested": device, "selected": device, "details": {**places, "dimensions": 384}},
            "targets": {"a": dict(target), "b": dict(target)}}


class FakeServer:
    def __init__(self, case, profile):
        self.case, self.profile, self.port, self.url = case, profile, 5001, "http://127.0.0.1:5001"
        self.alive, self.left, self.aborted = False, set(), threading.Event()

    def start(self):
        self.case.note("server.start")
        self.case.hold("server.start", self.aborted)
        self.alive = True

    def restart(self):
        self.case.note("server.restart")
        self.alive = True

    def abort(self):
        self.aborted.set()

    def stop(self):
        self.case.note("server.stop")
        self.alive = False
        return self.left


class FakeClient:
    def __init__(self, case, server, profile):
        self.case, self.server, self.profile = case, server, profile
        self.device = rt.EMBEDDING_DEVICE[profile]
        self.proc, self.gone_reason, self.alive = mock.Mock(pid=4242), None, True
        self.forced, self.cancelled, self.gpu_lock_state = False, threading.Event(), None
        self.gpu_locked = threading.Event()
        self.lock_result, self.unlock_result, self.close_error = True, True, None
        self.sent = []

    def start(self):
        self.case.note("client.start")
        self.case.hold("client.start", self.cancelled)
        if self.cancelled.is_set():
            raise ui_client.BackendGone("취소")
        if isinstance(self.case.ready, Exception):
            raise self.case.ready
        return self.case.ready or {"status": {"level": "ok", "text": ""}, "facts": facts(self.device, self.server.url)}

    def cancel_start(self):
        self.cancelled.set()

    def lock_gpu(self):
        self.case.note("lock")
        if isinstance(self.lock_result, Exception):
            raise self.lock_result
        return self.lock_result

    def unlock_gpu(self):
        self.case.note("unlock")
        if isinstance(self.unlock_result, Exception):
            raise self.unlock_result
        if self.unlock_result:
            self.gpu_locked.clear()
        return self.unlock_result

    def submit(self, op, args=None):
        self.sent.append(op)
        raise AssertionError("실행기가 요청을 보내면 안 됨")

    def close(self, wait):
        self.case.note(f"client.close({wait:g})")
        if self.close_error:
            raise self.close_error


class FakePage:
    def __init__(self, case):
        self.case = case

    def start(self, port):
        self.case.note(f"page.start({port})")
        if port in self.case.busy_ports:
            raise OSError("port")

    def close(self):
        self.case.note("page.close")


class EngineCase(unittest.TestCase):
    """가짜 부품으로 Engine을 실행하는 공통 준비. calls에 실행 순서를 남긴다."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SafeMate 시험 ", ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)
        self.calls, self.held, self.entered = [], {}, threading.Event()
        self.ready, self.busy_ports, self.names = None, set(), ARC
        self.verify_results, self.recover_results = [OK], [OK]
        self.servers, self.clients, self.opened, self.records = [], [], [], []
        self.tree_left = set()
        self.page_answers = [True]
        for target in (mock.patch.object(sl, "log"), mock.patch.object(sl, "PAGE_WAIT", 0.5)):
            target.start()
            self.addCleanup(target.stop)

    def note(self, name):
        self.calls.append(name)

    def hold(self, name, until):
        """정한 작업에서 취소될 때까지 멈춘다(오래 걸리는 작업 흉내)."""
        if self.held.get(name):
            self.entered.set()
            until.wait(20)

    @staticmethod
    def take(values):
        value = values.pop(0) if len(values) > 1 else values[0]
        if isinstance(value, Exception):
            raise value
        return value

    def parts(self, **changes):
        def make_server(profile):
            self.note(f"make_server({profile})")
            self.servers.append(FakeServer(self, profile))
            return self.servers[-1]

        def make_client(server, profile, env, proxies):
            self.clients.append(FakeClient(self, server, profile))
            return self.clients[-1]

        def verify(server):
            self.note("verify")
            self.hold("verify", server.aborted)
            return BAD if server.aborted.is_set() else self.take(self.verify_results)

        def recover(server):
            self.note("recover")
            self.hold("recover", server.aborted)
            result = self.take(self.recover_results)
            server.alive = True
            return result

        def page_ready(port):
            self.note("page_ready")
            return self.take(self.page_answers)

        def open_browser(url):
            self.note("browser")
            self.opened.append(url)
            return True
        values = dict(check_install=lambda: self.note("check_install"), gpu_names=lambda: self.names,
                      inspect_existing=lambda: {"running": False, "models": {}}, make_server=make_server,
                      check_model=lambda *args: self.note("check_model"), verify=verify, recover=recover,
                      placement=lambda server: "full", make_client=make_client, make_page=lambda client: FakePage(self),
                      page_ready=page_ready, owned_page=lambda port, pid: True, used_ports=lambda: set(),
                      open_browser=open_browser, process_tree=lambda pid: mock.Mock(wait=lambda: self.tree_left),
                      record=lambda result, cause: self.records.append((cause, result["status"])))
        return sl.Parts(**{**values, **changes})

    def engine(self, **changes) -> sl.Engine:
        engine = sl.Engine(self.parts(**changes), Path(self.temp.name) / "runtime 폴더" / "instance.json")
        self.codes = []
        self.worker = threading.Thread(target=lambda: self.codes.append(engine.run()), daemon=True)
        self.worker.start()
        self.addCleanup(self.finish, engine)
        return engine

    def finish(self, engine):
        engine.request_stop()
        self.worker.join(10)

    def stop(self, engine) -> sl.State:
        self.finish(engine)
        self.assertFalse(self.worker.is_alive())
        return engine.snapshot()

    def until(self, test, seconds=8.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if test():
                return True
            time.sleep(0.02)
        return bool(test())

    def phase(self, engine, *names) -> sl.State:
        self.assertTrue(self.until(lambda: engine.snapshot().phase in names), engine.snapshot())
        return engine.snapshot()

    def running(self, **changes):
        engine = self.engine(**changes)
        self.phase(engine, "running")
        self.assertTrue(self.until(lambda: self.opened))
        self.calls.clear()
        return engine, self.servers[-1], self.clients[-1]


# %% S층: 준비
class S_Start(EngineCase):
    def test_S01_order_and_browser_after_page_answers(self):
        """S-01 정해진 순서로 준비하고, 화면이 실제로 응답한 뒤 브라우저를 한 번만 연다"""
        self.page_answers = [False, False, False, True]
        engine = self.engine()
        state = self.phase(engine, "running")
        self.assertTrue(self.until(lambda: self.opened))
        self.assertEqual(self.calls, ["check_install", "make_server(intel_arc)", "server.start", "check_model", "verify", "client.start",
                                      "page.start(7860)", "page_ready", "page_ready", "page_ready", "page_ready", "browser"])
        self.assertEqual((state.steps, state.gpu, state.actions, state.url),
                         (["done"] * 6, rt.VERIFIED, (sl.OPEN, sl.STOP), "http://127.0.0.1:7860"))
        self.assertIn("브라우저를 닫아도", state.hint)
        time.sleep(0.8)
        self.assertEqual(self.opened, ["http://127.0.0.1:7860"])
        self.assertEqual(json.loads(engine.instance_path.read_text(encoding="utf-8"))["port"], 7860)
        engine.post(sl.OPEN)                                  # 사용자가 직접 누르면 다시 연다
        self.assertEqual(len(self.opened), 2)
        last = self.stop(engine)
        self.assertEqual((last.phase, last.code, self.codes, engine.instance_path.exists()), ("stopped", "", [0], False))

    def test_S02_browser_failure_shows_address(self):
        """S-02 브라우저를 열지 못하면 주소를 보여 주고 계속 실행하며, 자동으로 다시 열지 않는다"""
        for index, fail in enumerate((mock.Mock(return_value=False), mock.Mock(side_effect=OSError("x")))):
            with self.subTest(index=index):
                engine = self.engine(open_browser=fail)
                self.phase(engine, "running")
                self.assertTrue(self.until(lambda: "7860" in engine.snapshot().hint))
                time.sleep(0.6)
                self.assertEqual((fail.call_count, engine.snapshot().phase), (1, "running"))
                self.stop(engine)

    def test_S03_every_failure_cleans_up_and_never_opens_browser(self):
        """S-03 어느 단계에서 실패해도 시작한 것을 먼저 정리한 뒤 원인을 보여 준다. 브라우저는 열지 않고, 다시 확인할 수 있다"""
        def broken(code):
            return mock.Mock(side_effect=rt.RuntimeProblem(code, "문제", "해결 방법"))
        wrong = facts("xpu", "http://127.0.0.1:5001")
        wrong["targets"]["b"]["model"] = "other:1b"
        bare = {"level": "ok", "text": ""}
        cases = {
            "설치": ("SM-30", {"check_install": broken("SM-30")}, {}),
            "Ollama 없음": ("SM-31", {"make_server": broken("SM-31")}, {}),
            "모델 없음": ("SM-21", {"check_model": broken("SM-21")}, {}),
            "예상하지 못한 오류": ("SM-99", {"inspect_existing": mock.Mock(side_effect=KeyError("x"))}, {}),
            "백엔드 시작 실패": ("SM-40", {}, {"ready": ui_client.BackendGone("x")}),
            "일부 기능 없음": ("SM-44", {}, {"ready": {"status": {"level": "partial", "text": "자료 없음"}, "facts": wrong}}),
            "백엔드 준비 실패": ("SM-41", {}, {"ready": {"status": {"level": "unavailable", "text": "x"}, "facts": {}}}),
            "확인 값 없음": ("SM-41", {}, {"ready": {"status": bare}}),
            "A·B 설정 다름": ("SM-43", {}, {"ready": {"status": bare, "facts": wrong}}),
            "모델이 GPU를 벗어남": ("SM-42", {"placement": lambda server: "partial"}, {}),
            "화면 무응답": ("SM-51", {}, {"page_answers": [False]}),
            "화면 주소 확인 실패": ("SM-52", {"owned_page": lambda port, pid: False}, {}),
        }
        for name, (code, parts, values) in cases.items():
            with self.subTest(name):
                self.setUp()
                for key, value in values.items():
                    setattr(self, key, value)
                engine = self.engine(**parts)
                state = self.phase(engine, "choice")
                self.assertEqual((state.code, self.opened, bool(state.message), bool(state.hint)), (code, [], True, True))
                self.assertIn(sl.RETRY, state.actions)
                self.assertIn("fail", state.steps)
                self.assertNotIn("done", state.steps[state.steps.index("fail"):])
                self.assertEqual((engine.page, engine.client, engine.server), (None, None, None))
                self.assertEqual(self.calls.count("server.stop"), len(self.servers))
                self.assertEqual(sum(c.startswith("client.close") for c in self.calls), len(self.clients))
                self.assertEqual(self.calls.count("page.close"), sum(c.startswith("page.start") for c in self.calls))
                self.assertFalse([server for server in self.servers if server.profile == "cpu"])
                before = self.calls.count("check_install")
                engine.post(sl.RETRY)
                if "check_install" not in parts:
                    self.assertTrue(self.until(lambda: self.calls.count("check_install") > before))
                self.stop(engine)
                self.assertEqual(self.opened, [])

    def test_S04_no_gpu_never_becomes_cpu_by_itself(self):
        """S-04 GPU를 찾지 못해도 CPU로 시작하지 않는다. 사용자가 고른 경우에만 LLM과 임베딩을 모두 CPU로 실행한다"""
        self.names = ["Intel(R) UHD Graphics"]
        engine = self.engine()
        state = self.phase(engine, "choice")
        time.sleep(0.5)
        self.assertEqual((state.code, self.servers, engine.snapshot().phase), ("SM-32", [], "choice"))
        engine.post(sl.CPU)
        state = self.phase(engine, "running")
        self.assertEqual((state.gpu, self.servers[-1].profile, self.clients[-1].device), ("cpu", "cpu", "cpu"))
        self.assertNotIn("verify", self.calls)
        self.assertIn("CPU", sl.GPU_TEXT[state.gpu])

    def test_S05_gpu_failure_stops_server_before_asking(self):
        """S-05 GPU 확인에 실패하면 전용 서버를 끝낸 뒤 묻는다. 측정하지 못한 상태로 계속하는 버튼은 없다"""
        self.verify_results = [BAD, OK]
        engine = self.engine()
        state = self.phase(engine, "choice")
        self.assertEqual((state.code, state.gpu, state.actions, self.calls[-1]), ("SM-34", rt.FAILED, (sl.RETRY, sl.CPU, sl.STOP), "server.stop"))
        self.assertIn("CPU로 바꾸지 않았어요", state.hint)
        engine.post(sl.CONTINUE)
        time.sleep(0.4)
        self.assertEqual((engine.snapshot().phase, len(self.clients)), ("choice", 0))
        engine.post(sl.RETRY)
        self.assertEqual(self.phase(engine, "running").gpu, rt.VERIFIED)
        self.assertEqual([server.profile for server in self.servers], ["intel_arc"] * 2)
        self.assertEqual(self.records[:2], [("시작", rt.FAILED), ("시작", rt.VERIFIED)])

    def test_S06_unconfirmed_is_never_shown_as_verified(self):
        """S-06 '미확인'은 직접 고른 경우에만 계속하고, 화면과 기록에 미확인으로 남는다"""
        self.verify_results = [UNSURE]
        engine = self.engine()
        state = self.phase(engine, "choice")
        self.assertEqual((state.code, state.gpu, state.actions), ("SM-33", rt.UNCONFIRMED, (sl.RETRY, sl.CPU, sl.CONTINUE, sl.STOP)))
        self.assertEqual((self.clients, self.opened), ([], []))
        engine.post(sl.CONTINUE)
        state = self.phase(engine, "running")
        self.assertEqual((state.gpu, sl.GPU_TEXT[state.gpu]), (rt.UNCONFIRMED, "GPU 추론 미확인"))
        self.assertNotIn(("시작", rt.VERIFIED), self.records)
        self.assertEqual(self.calls.count("verify"), 1)

    def test_S07_choice_on_unconfirmed_is_applied_once(self):
        """S-07 '미확인' 화면에서 고른 다시 확인·CPU는 정리한 뒤 다시 묻지 않고 적용한다"""
        for action, wanted in ((sl.RETRY, ["intel_arc", "intel_arc"]), (sl.CPU, ["intel_arc", "cpu"])):
            with self.subTest(action=action):
                self.setUp()
                self.verify_results = [UNSURE, OK]
                engine = self.engine()
                self.phase(engine, "choice")
                engine.post(action)
                self.phase(engine, "running")
                self.assertEqual([server.profile for server in self.servers], wanted)
                self.assertEqual(self.calls.count("server.stop"), 1)
                self.stop(engine)

    def test_S08_llm_and_embedding_must_both_use_gpu(self):
        """S-08 LLM이 확인됐어도 임베딩이 CPU면 전체는 실패다(한쪽만으로 통과시키지 않음)"""
        mixed = facts("xpu", "http://127.0.0.1:5001")
        mixed["embedding"]["details"]["embedding"] = "cpu"
        self.ready = {"status": {"level": "ok", "text": ""}, "facts": mixed}
        engine = self.engine()
        state = self.phase(engine, "choice")
        self.assertEqual((state.code, state.gpu, state.actions), ("SM-41", rt.FAILED, (sl.RETRY, sl.CPU, sl.STOP)))
        self.assertEqual((self.opened, self.records[-1]), ([], ("임베딩", "embedding_failed")))
        for llm, embedding, wanted in ((rt.VERIFIED, False, rt.FAILED), (None, True, rt.FAILED), (rt.FAILED, True, rt.FAILED),
                                       (rt.UNCONFIRMED, True, rt.UNCONFIRMED), (rt.VERIFIED, True, rt.VERIFIED)):
            probe = sl.Engine(self.parts())
            probe.profile, probe.llm_status, probe.embedding_ok = "nvidia", llm, embedding
            self.assertEqual(probe._gpu_label(), wanted)

    def test_S09_port_conflict_uses_next_port(self):
        """S-09 쓰고 있는 포트는 건너뛰고, 확인한 뒤 빼앗긴 포트도 화면을 정리하고 다음 포트를 쓴다"""
        self.busy_ports = {7862}
        engine = self.engine(used_ports=lambda: {7860, 7861})
        state = self.phase(engine, "running")
        self.assertEqual(state.url, "http://127.0.0.1:7863")
        started = self.calls[self.calls.index("page.start(7862)"):]
        self.assertEqual(started[:3], ["page.start(7862)", "page.close", "page.start(7863)"])
        self.assertFalse([call for call in self.calls if call in ("page.start(7860)", "page.start(7861)")])

    def test_S10_no_port_left(self):
        """S-10 쓸 수 있는 포트가 없으면 다른 프로그램을 끝내지 않고 안내한다"""
        self.busy_ports = set(range(7860, 7870)) | {9999}
        with mock.patch.object(rt, "free_port", return_value=9999):
            engine = self.engine()
            self.assertEqual(self.phase(engine, "choice").code, "SM-50")
        self.assertEqual(self.calls.count("page.close"), 11)

    def test_S11_cancel_at_each_stage(self):
        """S-11 서버 시작·GPU 확인·백엔드 준비·화면 준비·선택 화면 중 어디서 종료해도 빨리 끝나고 모두 정리한다"""
        for stage in ("server.start", "verify", "client.start", "page", "choice"):
            with self.subTest(stage=stage):
                self.setUp()
                self.held = {stage: True}
                if stage == "page":
                    self.page_answers = [False]
                if stage == "choice":
                    self.verify_results = [UNSURE]
                with mock.patch.object(sl, "PAGE_WAIT", 30):
                    engine = self.engine()
                    if stage == "page":
                        self.assertTrue(self.until(lambda: "page_ready" in self.calls))
                    elif stage == "choice":
                        self.phase(engine, "choice")
                    else:
                        self.assertTrue(self.entered.wait(5))
                    started = time.monotonic()
                    state = self.stop(engine)
                self.assertLess(time.monotonic() - started, 4)
                self.assertEqual((state.phase, state.code, self.opened, self.codes), ("stopped", "", [], [0]))
                self.assertEqual(self.calls.count("server.stop"), len(self.servers))
                wait = ui_client.SHUTDOWN_WAIT if stage == "page" else 0      # 준비 전에는 세션이 없으므로 기다리지 않는다
                self.assertEqual([c for c in self.calls if c.startswith("client.close")], [f"client.close({wait:g})"] * len(self.clients))
                self.assertEqual(self.calls.count("make_server(intel_arc)"), 1)        # 취소한 뒤 다시 시작하지 않는다
                if stage == "page":            # 화면이 열리면 질문이 올 수 있으므로 서버를 먼저 중단하지 않는다
                    self.assertFalse(self.servers[0].aborted.is_set())

    def test_S12_late_and_hidden_buttons_are_ignored(self):
        """S-12 지금 화면에 없는 버튼은 받지 않고, 종료를 누른 뒤에는 다른 화면으로 돌아가지 않는다"""
        engine, _, _ = self.running()
        for action in (sl.RETRY, sl.CPU, sl.CPU_YES, sl.CONTINUE, "unknown"):
            engine.post(action)
        time.sleep(0.6)
        self.assertEqual((engine.snapshot().phase, self.calls), ("running", []))
        engine.post(sl.STOP)
        engine._show(phase="running", message="늦은 변경")
        self.assertIn(engine.snapshot().phase, ("stopping", "stopped"))
        self.stop(engine)

    def test_S13_backend_environment_is_taken_at_start(self):
        """S-13 실행기의 프록시 예외 설정은 이 프로세스에만 적용하고, 백엔드에는 시작할 때의 환경과 프록시를 넘긴다"""
        with mock.patch.dict(os.environ, {"NO_PROXY": "intra.test"}), \
                mock.patch.object(sl.urllib.request, "getproxies", return_value={"http": "http://proxy.test:80"}):
            engine = sl.Engine(self.parts())
            sl.skip_proxy_for_local()
            self.assertEqual(os.environ["NO_PROXY"], "intra.test,127.0.0.1,localhost")
        self.assertEqual((engine.base_env["NO_PROXY"], engine.proxies), ("intra.test", {"http": "http://proxy.test:80"}))
        server = mock.Mock(url="http://127.0.0.1:5001", port=5001)
        for profile, flag, device in (("intel_arc", "--require-gpu", "xpu"), ("nvidia", "--require-gpu", "cuda"),
                                      ("cpu", "--check-runtime", "cpu")):
            with mock.patch.object(rt, "LOG_DIR", Path(self.temp.name) / "로그"):
                client = sl.make_client(server, profile, {"B_OLLAMA_MODEL": "x"}, {})
            self.assertEqual((client.extra_args, client.device, client.hide_window), ([flag], device, True))
            self.assertEqual((client.env["OLLAMA_BASE_URL"], "B_OLLAMA_MODEL" in client.env), (server.url, False))

    def test_S14_install_check_only_reports(self):
        """S-14 설치 확인은 없거나 끝나지 않은 항목을 알리기만 하고 파일을 만들거나 지우지 않는다"""
        folder = Path(self.temp.name) / "한글 설치 폴더"
        python = folder / ".venv-xpu" / "Scripts" / "python.exe"
        for path in (python, folder / "assets" / "style.css"):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"")
        with mock.patch.object(sl, "ROOT", folder), mock.patch.object(sl, "BACKEND_PYTHON", python):
            with self.assertRaises(rt.RuntimeProblem) as caught:
                sl.check_install()
            self.assertIn("안전수칙 자료", caught.exception.message)
            (folder / "data" / "safety").mkdir(parents=True)
            (folder / "data" / "living").mkdir()
            sl.check_install()
            mark = folder / ".venv-xpu" / rt.INSTALLING_MARK
            mark.write_text("", encoding="utf-8")
            before = sorted(folder.rglob("*"))
            with self.assertRaises(rt.RuntimeProblem) as caught:
                sl.check_install()
            self.assertIn("설치가 끝나지 않음", caught.exception.message)
            self.assertEqual(sorted(folder.rglob("*")), before)

    def test_S15_existing_ollama_is_only_described(self):
        """S-15 이미 켜져 있는 Ollama는 상태만 안내하고, GPU 확인에 실패하면 GPU 메모리를 쓰는지도 알려 준다"""
        self.assertEqual(sl.existing_note({"running": False}), "")
        note = sl.existing_note({"running": True, "version": "0.40.19", "models": {"a": "cpu", "b": "full"}})
        self.assertIn("그대로 두고 사용하지 않아요", note)
        self.assertIn("CPU, GPU", note)
        self.assertIn("직접 종료", sl.failed_problem(BAD, {"models": {"a": "full"}}).hint)
        self.assertNotIn("직접 종료", sl.failed_problem(BAD, {"models": {"a": "cpu"}}).hint)


# %% R층: 사용 중 복구
class R_Recover(EngineCase):
    def lock(self, client, state="not_loaded"):
        client.gpu_lock_state = state
        client.gpu_locked.set()

    def test_R01_lock_then_recover_then_unlock(self):
        """R-01 새 질문을 막은 것을 확인한 뒤 한 번 복구하고, 확인됐을 때만 푼다. 질문을 다시 보내거나 브라우저를 열지 않는다"""
        engine, server, client = self.running()
        self.lock(client)
        self.assertTrue(self.until(lambda: "unlock" in self.calls))
        state = self.phase(engine, "running")
        time.sleep(0.8)
        self.assertEqual((self.calls, state.gpu, client.sent, len(self.opened)), (["lock", "recover", "unlock"], rt.VERIFIED, [], 1))
        self.assertIn("자동으로 보내지 않았으니", state.message)
        self.assertEqual(self.records[-1], ("새 질문 차단(not_loaded)", rt.VERIFIED))
        self.lock(client, "gpu_memory_partial")               # 새로 생긴 문제는 다시 한 번 복구한다
        self.assertTrue(self.until(lambda: self.calls.count("unlock") == 2))

    def test_R02_failed_recovery_is_automatic_only_once(self):
        """R-02 복구에 실패하면 막아 둔 채 기다린다. 자동으로 반복하거나 CPU로 바꾸지 않고, 연속으로 눌러도 한 번만 확인한다"""
        self.recover_results = [BAD]
        engine, server, client = self.running()
        self.lock(client)
        state = self.phase(engine, "blocked")
        time.sleep(1.2)
        self.assertEqual((self.calls, state.gpu, state.actions), (["lock", "recover"], rt.FAILED, (sl.RETRY, sl.CPU, sl.STOP)))
        self.assertTrue(client.gpu_locked.is_set())
        for _ in range(3):
            engine.post(sl.RETRY)
        self.assertTrue(self.until(lambda: self.calls.count("recover") == 2))
        time.sleep(1.0)
        self.assertEqual((self.calls.count("recover"), self.calls.count("unlock"), len(self.servers)), (2, 0, 1))
        self.recover_results = [OK]
        for _ in range(3):
            engine.post(sl.RETRY)
        self.assertEqual(self.phase(engine, "running").gpu, rt.VERIFIED)
        time.sleep(1.2)                                       # 성공한 뒤에도 남은 클릭으로 다시 복구하지 않는다
        self.assertEqual((self.calls.count("recover"), self.calls.count("unlock"), engine.snapshot().phase), (3, 1, "running"))

    def test_R03_unconfirmed_recovery_waits_for_choice(self):
        """R-03 복구 결과가 '미확인'이면 사용자가 고르기 전까지 풀지 않고, 계속해도 미확인으로 표시한다"""
        self.recover_results = [UNSURE, OK]
        engine, server, client = self.running()
        self.lock(client)
        state = self.phase(engine, "blocked")
        time.sleep(0.6)
        self.assertEqual((state.gpu, "unlock" in self.calls), (rt.UNCONFIRMED, False))
        self.assertIn(sl.CONTINUE, state.actions)
        engine.post(sl.CONTINUE)
        self.assertEqual(self.phase(engine, "running").gpu, rt.UNCONFIRMED)
        self.lock(client)                                     # 나중에 모두 확인되면 그때부터만 '확인'
        self.assertTrue(self.until(lambda: engine.snapshot().gpu == rt.VERIFIED and engine.snapshot().phase == "running"))
        self.assertEqual([status for cause, status in self.records if "차단" in cause], [rt.UNCONFIRMED, rt.VERIFIED])

    def test_R04_unlock_refusal_keeps_blocking(self):
        """R-04 백엔드가 차단 해제를 거부하거나 응답하지 않으면 계속 막고 '확인'으로 표시하지 않는다"""
        for refusal in (False, TimeoutError("x"), ui_client.BackendGone("x")):
            with self.subTest(refusal=refusal):
                self.setUp()
                engine, server, client = self.running()
                client.unlock_result = refusal
                self.lock(client)
                state = self.phase(engine, "blocked")
                time.sleep(0.6)
                self.assertEqual((state.code, state.gpu, self.calls), ("SM-48", rt.FAILED, ["lock", "recover", "unlock"]))
                self.stop(engine)

    def test_R05_no_recovery_unless_lock_is_confirmed(self):
        """R-05 새 질문을 막았다는 응답이 없으면 처리 중인 질문이 있을 수 있으므로 복구를 시작하지 않는다"""
        for error in (TimeoutError("x"), ui_client.NotSent("x"), RuntimeError("x")):
            with self.subTest(error=type(error).__name__):
                self.setUp()
                engine, server, client = self.running()
                client.lock_result = error
                self.lock(client)
                self.assertEqual(self.phase(engine, "blocked").code, "SM-46")
                time.sleep(0.6)
                self.assertEqual(self.calls, ["lock"])
                self.stop(engine)

    def test_R06_dead_server_recovers_once_and_never_loops(self):
        """R-06 전용 서버가 끝나면 질문을 기다리지 않고 복구한다. 곧바로 또 끝나면 자동으로 반복하지 않는다"""
        engine, server, client = self.running()
        server.alive = False
        self.assertTrue(self.until(lambda: "unlock" in self.calls))
        self.phase(engine, "running")
        self.assertEqual(self.calls, ["lock", "recover", "unlock"])
        server.alive = False
        state = self.phase(engine, "blocked")
        time.sleep(0.8)
        self.assertEqual((state.code, self.calls.count("recover"), self.calls[-1]), ("SM-47", 1, "lock"))
        engine.post(sl.RETRY)
        self.phase(engine, "running")
        self.assertEqual(self.calls.count("recover"), 2)
        engine.last_recovery = time.monotonic() - sl.AUTO_RECOVER_GAP - 1
        server.alive = False                                  # 충분히 지난 뒤의 새 문제는 다시 한 번 복구한다
        self.assertTrue(self.until(lambda: self.calls.count("recover") == 3))

    def test_R07_problem_that_needs_restart_offers_only_stop(self):
        """R-07 같은 포트를 되찾지 못하거나 앞 서버가 남았으면 종료만 안내하고, 다른 포트나 CPU로 바꾸지 않는다"""
        for code in ("SM-12", "SM-14"):
            with self.subTest(code=code):
                self.setUp()
                self.recover_results = [rt.RuntimeProblem(code, "문제", "해결 방법")]
                engine, server, client = self.running()
                server.alive = False
                state = self.phase(engine, "blocked")
                self.assertEqual((state.code, state.actions, len(self.servers)), (code, (sl.STOP,), 1))
                self.stop(engine)

    def test_R08_cpu_while_running_needs_second_yes(self):
        """R-08 사용 중 CPU로 바꾸려면 대화가 사라진다는 안내 뒤 다시 동의해야 한다. 순서대로 정리하고 브라우저는 다시 열지 않는다"""
        self.recover_results = [BAD]
        engine, server, client = self.running()
        self.lock(client)
        first = self.phase(engine, "blocked")
        engine.post(sl.CPU)
        self.assertTrue(self.until(lambda: sl.CPU_YES in engine.snapshot().actions))
        self.assertIn("사라지고", engine.snapshot().hint)
        self.assertEqual(len(self.servers), 1)
        engine.post(sl.CPU_NO)
        self.assertTrue(self.until(lambda: engine.snapshot().actions == first.actions))
        self.assertEqual((engine.snapshot().code, len(self.servers)), (first.code, 1))
        client.forced = True                                  # 저장을 기다리다 강제 종료한 경우
        engine.post(sl.CPU)
        self.assertTrue(self.until(lambda: sl.CPU_YES in engine.snapshot().actions))
        self.calls.clear()
        engine.post(sl.CPU_YES)
        state = self.phase(engine, "running")
        self.assertEqual(self.calls[:4], ["page.close", "client.close(120)", "server.stop", "check_install"])
        self.assertEqual((state.gpu, self.servers[-1].profile, self.clients[-1].device, len(self.opened)), ("cpu", "cpu", "cpu", 1))
        self.assertIn("결과 미확인", state.message)
        self.assertIn("결과 미확인", self.stop(engine).message)

    def test_R09_backend_gone_is_unconfirmed_and_not_restarted(self):
        """R-09 백엔드가 끝나면 '결과 미확인'으로 알리고, 다시 시작하거나 요청을 다시 보내지 않는다"""
        engine, server, client = self.running()
        client.gone_reason = "끝남"
        state = self.phase(engine, "choice")
        time.sleep(0.6)
        self.assertEqual((state.code, state.actions, self.calls, len(self.clients)), ("SM-45", (sl.STOP,), [], 1))
        self.assertIn("결과 미확인", state.message)

    def test_R10_slow_backend_is_only_reported(self):
        """R-10 백엔드 응답이 늦으면 안내만 하고 종료하지 않는다. 다시 응답하면 원래 안내로 돌아간다"""
        engine, server, client = self.running()
        client.alive = False
        self.assertTrue(self.until(lambda: "기다리고" in engine.snapshot().hint))
        self.assertEqual((engine.snapshot().phase, self.calls), ("running", []))
        client.alive = True
        self.assertTrue(self.until(lambda: engine.snapshot().hint == sl.KEEP_OPEN))

    def test_R11_cpu_mode_restarts_same_server_once(self):
        """R-11 직접 고른 CPU 실행에서는 같은 서버를 한 번만 다시 시작하고 모델을 확인한다. GPU로 표시하지 않는다"""
        self.names = []
        engine = self.engine()
        self.phase(engine, "choice")
        engine.post(sl.CPU)
        self.phase(engine, "running")
        server = self.servers[-1]
        self.calls.clear()
        server.alive = False
        self.assertTrue(self.until(lambda: self.calls == ["server.restart", "check_model"]), self.calls)
        self.assertEqual(self.phase(engine, "running").gpu, "cpu")
        server.alive = False
        state = self.phase(engine, "blocked")
        self.assertEqual((state.code, state.gpu, state.actions, self.calls.count("server.restart")), ("SM-47", "cpu", (sl.RETRY, sl.STOP), 1))

    def test_R12_stop_during_recovery(self):
        """R-12 복구 중에 종료하면 전용 서버 작업을 중단하고, 백엔드는 처리 중인 저장을 기다리며 정리한다"""
        self.held = {"recover": True}
        engine, server, client = self.running()
        self.lock(client)
        self.assertTrue(self.entered.wait(5))
        started = time.monotonic()
        self.assertEqual(self.stop(engine).phase, "stopped")
        self.assertLess(time.monotonic() - started, 4)
        self.assertEqual(self.calls, ["lock", "recover", "page.close", "client.close(120)", "server.stop"])
        self.assertFalse(client.cancelled.is_set())

    def test_R13_server_is_not_aborted_while_backend_finishes(self):
        """R-13 사용 중에 종료하면 백엔드가 끝날 때까지 전용 서버를 중단하지 않는다(처리 중인 답변과 저장 보호)"""
        engine, server, client = self.running()
        seen = []
        client.close = lambda wait: (time.sleep(0.8), seen.append((server.aborted.is_set(), server.alive)))
        self.stop(engine)
        self.assertEqual((seen, self.calls), ([(False, True)], ["page.close", "server.stop"]))

    def test_R14_nothing_to_recover_when_model_is_on_gpu(self):
        """R-14 다시 확인했을 때 모델이 이미 GPU에 있어 막지 않았다면 모델을 내리거나 생성하지 않는다"""
        engine, server, client = self.running()
        client.lock_result = False
        self.lock(client)
        self.assertTrue(self.until(lambda: not client.gpu_locked.is_set()))
        self.assertEqual((self.phase(engine, "running").gpu, self.calls), (rt.VERIFIED, ["lock"]))


# %% C층: 정리
class C_Cleanup(EngineCase):
    def test_C01_normal_order(self):
        """C-01 화면 → 백엔드(최대 120초) → 전용 서버 순서로 정리하고, 다른 실행의 상태 파일은 지우지 않는다"""
        engine, _, _ = self.running()
        engine.instance_path.write_text(json.dumps({"pid": os.getpid() + 1}), encoding="utf-8")
        state = self.stop(engine)
        self.assertEqual((self.calls, state.code, self.codes), (["page.close", "client.close(120)", "server.stop"], "", [0]))
        self.assertTrue(engine.instance_path.exists())

    def test_C02_error_does_not_skip_the_rest(self):
        """C-02 백엔드를 정리하다 오류가 나도 전용 서버를 정리하고, 문제가 있었다고 알린다"""
        engine, server, client = self.running()
        client.close_error = RuntimeError("x")
        state = self.stop(engine)
        self.assertEqual((self.calls[-1], state.code, self.codes), ("server.stop", "SM-60", [1]))

    def test_C03_leftover_is_reported_and_not_restarted(self):
        """C-03 끝나지 않은 프로세스가 있으면 숨기지 않고, 그 상태에서 새로 시작하지 않는다"""
        for where in ("server", "backend"):
            with self.subTest(where=where):
                self.setUp()
                self.verify_results = [BAD] if where == "server" else [OK]
                self.tree_left = {77} if where == "backend" else set()
                parts = self.parts()
                if where == "server":
                    make = parts.make_server

                    def with_left(profile):
                        server = make(profile)
                        server.left = {88}
                        return server
                    engine = self.engine(make_server=with_left)
                else:
                    engine = self.engine(placement=lambda server: "cpu")
                state = self.phase(engine, "choice")
                self.assertEqual((state.code, state.actions), ("SM-60", (sl.STOP,)))
                engine.post(sl.RETRY)
                time.sleep(0.5)
                self.assertEqual(len(self.servers), 1)
                self.assertEqual((self.stop(engine).code, self.codes), ("SM-60", [1]))

    def test_C05_web_stop_uses_the_same_order(self):
        """C-05 웹 화면의 종료도 상태 창과 같은 순서로 정리하고, 처리 중인 작업이 끝날 때까지 전용 서버를 중단하지 않는다"""
        engine, server, client = self.running()
        seen = []
        client.close = lambda wait: (self.note(f"client.close({wait:g})"), time.sleep(0.8), seen.append((server.aborted.is_set(), server.alive)))
        engine.page.on_stop()
        self.worker.join(10)
        self.assertEqual((seen, self.calls), ([(False, True)], ["page.close", "client.close(120)", "server.stop"]))
        self.assertEqual((engine.snapshot().phase, self.codes), ("stopped", [0]))

    def test_C06_simultaneous_stops_are_handled_once(self):
        """C-06 웹 화면과 상태 창에서 동시에 종료해도 종료 처리와 정리는 한 번만 한다"""
        class SlowEvent(threading.Event):
            def is_set(self):
                value = super().is_set()
                time.sleep(0.05)            # 확인과 설정 사이에 다른 스레드가 끼어들 틈을 넓힌다
                return value
        engine = sl.Engine(self.parts(), Path(self.temp.name) / "instance.json")
        engine.cancel, engine._interrupt = SlowEvent(), mock.Mock()
        barrier = threading.Barrier(6)
        threads = [threading.Thread(target=lambda: (barrier.wait(5), engine.request_stop())) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertTrue(self.until(lambda: engine._interrupt.called))
        self.assertEqual((engine.inbox.qsize(), engine._interrupt.call_count), (1, 1))
        engine, _, _ = self.running()
        for stop in (engine.page.on_stop, engine.request_stop, engine.page.on_stop):
            threading.Thread(target=stop).start()
        self.worker.join(10)
        self.assertEqual(self.calls, ["page.close", "client.close(120)", "server.stop"])

    def test_C07_web_stop_works_while_blocked_or_recovering(self):
        """C-07 새 질문을 막은 상태나 복구 중에도 웹 화면에서 종료할 수 있고, 강제 종료했으면 결과 미확인 안내를 남긴다"""
        for held in (False, True):
            with self.subTest(recovering=held):
                self.held, self.recover_results, self.opened = {"recover": held}, [BAD], []
                self.entered.clear()
                engine, _, client = self.running()
                client.gpu_lock_state = "cpu"
                client.gpu_locked.set()
                if held:
                    self.assertTrue(self.entered.wait(5))
                else:
                    self.phase(engine, "blocked")
                client.forced = True
                engine.page.on_stop()
                self.worker.join(10)
                state = engine.snapshot()
                self.assertEqual((state.phase, self.calls[-3:]), ("stopped", ["page.close", "client.close(120)", "server.stop"]))
                self.assertIn("결과 미확인", state.message)
                self.assertTrue(sl.Window.must_read(state))

    def test_C04_unexpected_error_while_running(self):
        """C-04 사용 중 예상하지 못한 오류가 나도 모두 정리하고, 마지막 화면에 오류를 남긴다"""
        engine, server, client = self.running()
        with mock.patch.object(sl.traceback, "format_exc", return_value="x"):
            client.lock_gpu = mock.Mock(side_effect=KeyError("x"))
            client.gpu_locked.set()
            state = self.phase(engine, "stopped")
            self.worker.join(5)
        self.assertEqual((state.code, self.calls, self.codes), ("SM-99", ["page.close", "client.close(120)", "server.stop"], [1]))
        self.assertIn("다시 시작", state.hint)


# %% I층: 중복 실행
@unittest.skipUnless(os.name == "nt", "Windows 전용")
class I_Instance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SafeMate 시험 ")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "실행 정보" / "instance.json"

    def test_I01_url_needs_matching_process_port_and_page(self):
        """I-01 pid·시작 시각·포트 주인·화면 응답이 모두 맞을 때만 주소를 믿는다"""
        self.assertIsNone(sl.running_url(self.path))
        sl.write_instance(self.path, 7860)
        good = json.loads(self.path.read_text(encoding="utf-8"))
        with mock.patch.object(sl, "owned_page", return_value=True) as owned, mock.patch.object(sl, "page_ready", return_value=True) as ready:
            self.assertEqual(sl.running_url(self.path), "http://127.0.0.1:7860")
            for change in ({"started": good["started"] + 1}, {"pid": 999999}, {"port": "7860"}, {"pid": None}, {"started": True}):
                self.path.write_text(json.dumps({**good, **change}), encoding="utf-8")
                self.assertIsNone(sl.running_url(self.path), change)
            for text in ("{깨짐", "[]", "{}"):
                self.path.write_text(text, encoding="utf-8")
                self.assertIsNone(sl.running_url(self.path))
            self.path.write_text(json.dumps(good), encoding="utf-8")
            owned.return_value = False
            self.assertIsNone(sl.running_url(self.path))
            owned.return_value, ready.return_value = True, False
            self.assertIsNone(sl.running_url(self.path))

    def test_I02_second_run_only_opens_or_explains(self):
        """I-02 두 번째 실행은 확인된 화면만 열거나 안내한다. 새로 시작하지 않고 앞의 실행도 끝내지 않는다"""
        with mock.patch.object(sl, "running_url", return_value="http://127.0.0.1:7861"):
            browser = mock.Mock(return_value=True)
            self.assertEqual((sl.open_running(self.path, browser), browser.call_args.args), ("", ("http://127.0.0.1:7861",)))
            self.assertIn("7861", sl.open_running(self.path, mock.Mock(return_value=False)))
        browser = mock.Mock()
        self.assertIn("상태 창", sl.open_running(self.path, browser))
        browser.assert_not_called()
        second = mock.Mock(first=False)
        with mock.patch.object(rt, "SingleInstance", return_value=second), mock.patch.object(sl, "Engine") as engine, \
                mock.patch.object(sl, "open_running", return_value="안내") as opened, mock.patch.object(sl, "show_message") as show:
            self.assertEqual(sl.main([]), 0)
        self.assertEqual((engine.call_count, opened.call_count, show.call_args.args), (0, 1, ("안내",)))

    def test_I04_stale_file_is_removed_only_with_lock(self):
        """I-04 잠금을 얻은 실행만 남은 상태 파일을 지운다. 두 번째 실행은 지우지 않고, 지우지 못해도 계속 실행한다"""
        self.path.parent.mkdir(parents=True)
        other = self.path.with_name("settings.json")
        other.write_text("{}", encoding="utf-8")
        worker = mock.Mock()
        worker.snapshot.return_value = sl.State(phase="stopped")
        worker.run.return_value = 0
        for first in (False, True):
            self.path.write_text("{}", encoding="utf-8")
            with mock.patch.object(rt, "SingleInstance", return_value=mock.Mock(first=first)), mock.patch.object(sl, "INSTANCE_PATH", self.path),                     mock.patch.object(sl, "Engine", return_value=worker), mock.patch.object(sl, "Window"),                     mock.patch.object(sl, "show_message"), mock.patch.object(sl, "log"), mock.patch.dict(os.environ):
                self.assertEqual(sl.main([]), 0)
            self.assertEqual((self.path.exists(), other.exists()), (not first, True))
        with mock.patch.object(Path, "unlink", side_effect=PermissionError), mock.patch.object(sl, "log") as logged:
            self.path.write_text("{}", encoding="utf-8")
            sl.clear_stale_instance(self.path)
        self.assertIn("PermissionError", logged.call_args.args[0])

    def test_I03_lock_is_released_when_process_crashes(self):
        """I-03 한 번에 하나만 실행하고, 앞의 실행이 갑자기 끝나면 잠금이 풀린다"""
        name = f"Local\\SafeMate_Test_{os.getpid()}"
        code = ("import os, sys, safemate_runtime as rt\nlock = rt.SingleInstance(sys.argv[1])\nprint(lock.first, flush=True)\n"
                "sys.stdin.readline()\nos._exit(3)")
        proc = subprocess.Popen([sys.executable, "-c", code, name], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), "True")
            self.assertFalse(rt.SingleInstance(name).first)
        finally:
            proc.communicate("\n", timeout=20)
        lock = rt.SingleInstance(name)
        self.assertTrue(lock.first)
        lock.release()


# %% T층: 상태 창과 터미널 표시
class FakeEngine:
    def __init__(self, state=None):
        self.state, self.posted, self.stops = state or sl.State(), [], 0

    def snapshot(self):
        return self.state.copy()

    def post(self, action):
        self.posted.append(action)

    def request_stop(self):
        self.stops += 1


class T_Window(unittest.TestCase):
    def window(self, state=None):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"창을 만들 수 없음: {error}")
        root.withdraw()
        self.addCleanup(lambda: root.winfo_exists() and root.destroy() if self.alive(root) else None)
        return sl.Window(FakeEngine(state), root), root

    @staticmethod
    def alive(root):
        import tkinter as tk
        try:
            return bool(root.winfo_exists())
        except tk.TclError:
            return False

    def pump(self, root, seconds=0.5):
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.alive(root):
            root.update()
            time.sleep(0.02)

    def test_T01_shows_steps_status_and_current_buttons(self):
        """T-01 단계·GPU 상태·안내·오류 번호·주소와 지금 쓸 수 있는 버튼만 보여 준다"""
        window, root = self.window()
        window.engine.state = sl.State(phase="blocked", steps=["done", "done", "fail", "wait", "wait", "wait"], message="문제",
                                       hint="해결 방법", code="SM-34", gpu=rt.UNCONFIRMED, url="http://127.0.0.1:7860", note="다른 Ollama",
                                       actions=(sl.RETRY, sl.CPU, sl.STOP))
        self.pump(root)
        self.assertEqual([step.cget("text")[0] for step in window.steps], ["✓", "✓", "✕", "○", "○", "○"])
        self.assertEqual(window.gpu.cget("text"), "GPU 상태: GPU 추론 미확인")
        self.assertIn("SM-34", window.hint.cget("text"))
        self.assertIn("7860", window.url.cget("text"))
        buttons = window.buttons.winfo_children()
        self.assertEqual([button.cget("text") for button in buttons], ["다시 확인", "CPU로 실행(느림)", "종료"])
        buttons[0].invoke()
        self.assertEqual(window.engine.posted, [sl.RETRY])
        window.engine.state = sl.State(phase="running", actions=(sl.OPEN, sl.STOP))
        self.pump(root)
        self.assertEqual([button.cget("text") for button in window.buttons.winfo_children()], ["브라우저 열기", "종료"])

    def test_T02_window_closes_only_after_cleanup(self):
        """T-02 창을 닫아도 정리를 요청할 뿐 바로 닫지 않는다. 정상 종료면 닫고, 알릴 문제가 있으면 남긴다"""
        window, root = self.window(sl.State(phase="running", actions=(sl.OPEN, sl.STOP)))
        window.ask_yes = mock.Mock(return_value=False)
        window.close_clicked()
        self.assertEqual((window.engine.stops, window.ask_yes.call_count), (0, 1))
        window.ask_yes.return_value = True
        window.close_clicked()
        self.pump(root, 0.3)
        self.assertEqual((window.engine.stops, self.alive(root)), (1, True))
        window.engine.state = sl.State(phase="stopping", actions=())
        window.close_clicked()
        self.assertEqual((window.engine.stops, self.alive(root)), (1, True))
        window.engine.state = sl.State(phase="stopped", actions=())
        self.pump(root, 1.5)
        self.assertFalse(self.alive(root))
        for state in (sl.State(phase="stopped", code="SM-60", actions=()),
                      sl.State(phase="stopped", message="(결과 미확인)", actions=())):
            window, root = self.window(state)
            self.pump(root, 1.2)
            self.assertTrue(self.alive(root))
            window.close_clicked()
            self.assertFalse(self.alive(root))

    def test_T07_window_comes_to_front_only_when_needed(self):
        """T-07 종료를 시작할 때와 알릴 문제가 있을 때만 한 번씩 창을 앞으로 보이고, 항상 위에 고정하지 않는다"""
        window, root = self.window(sl.State(phase="running", actions=(sl.OPEN, sl.STOP)))
        with mock.patch.object(window, "bring_to_front") as front:
            self.pump(root, 0.4)
            self.assertEqual(front.call_count, 0)
            window.engine.state = sl.State(phase="stopping", message="종료 중", actions=())
            self.pump(root, 0.6)
            window.engine.state = sl.State(phase="stopping", message="종료 중", hint="기다려요", actions=())
            self.pump(root, 0.4)
            self.assertEqual(front.call_count, 1)
            window.engine.state = sl.State(phase="stopped", message="종료했어요. (결과 미확인)", actions=())
            self.pump(root, 0.6)
            self.assertEqual((front.call_count, self.alive(root)), (2, True))
        window.bring_to_front()
        self.assertTrue(root.attributes("-topmost"))
        self.pump(root, 1.0)
        self.assertFalse(root.attributes("-topmost"))
        window, root = self.window(sl.State(phase="running", actions=(sl.OPEN, sl.STOP)))
        with mock.patch.object(window, "bring_to_front") as front:
            window.engine.state = sl.State(phase="stopped", message="SafeMate를 종료했어요.", actions=())
            self.pump(root, 0.5)
            self.assertEqual(front.call_count, 0)

    def test_T03_every_action_and_status_has_text(self):
        """T-03 모든 버튼과 GPU 상태에 서로 다른 한국어 문구가 있다"""
        actions = {sl.RETRY, sl.CPU, sl.CPU_YES, sl.CPU_NO, sl.CONTINUE, sl.OPEN, sl.STOP}
        self.assertEqual((set(sl.ACTION_TEXT), len(set(sl.ACTION_TEXT.values()))), (actions, len(actions)))
        self.assertEqual(set(sl.GPU_TEXT), {None, "checking", "cpu", rt.VERIFIED, rt.UNCONFIRMED, rt.FAILED})
        self.assertEqual(len(set(sl.GPU_TEXT.values())), 6)

    def test_T04_console_prints_changes_and_reads_numbers(self):
        """T-04 터미널에서는 바뀐 상태를 한 번씩 출력하고, 올바른 번호만 전달하며, Ctrl+C는 종료 요청이 된다"""
        engine, lines = FakeEngine(sl.State(phase="choice", actions=(sl.RETRY, sl.STOP))), []
        answers = iter(["9", "x", "1", KeyboardInterrupt()])

        def read(prompt):
            answer = next(answers)
            if isinstance(answer, BaseException):
                engine.state = sl.State(phase="stopped", actions=())
                raise answer
            return answer
        with mock.patch.object(sl.time, "sleep"):
            sl.console_loop(engine, read, lines.append)
        self.assertEqual((engine.posted, engine.stops, len(lines)), ([sl.RETRY], 1, 2))

    def test_T05_start_failure_is_shown(self):
        """T-05 시작 자체에 실패해도 창으로 알리고, 창이 고장 나도 정리를 마친 뒤 끝낸다"""
        with mock.patch.object(sl, "main", side_effect=OSError("비공개 경로")), mock.patch.object(sl, "show_message") as show, \
                mock.patch.object(sl, "log"), mock.patch.object(sys, "argv", ["x"]):
            self.assertEqual(sl.run_program(), 1)
        self.assertIn("SM-98", show.call_args.args[0])
        self.assertNotIn("비공개", show.call_args.args[0])
        engine = mock.Mock()
        stopped = threading.Event()
        engine.request_stop.side_effect = stopped.set
        engine.run.side_effect = lambda: stopped.wait(5) and 0
        lock = mock.Mock(first=True)
        # main()은 잠금을 얻으면 남은 상태 파일을 지운다. 실행 중인 SafeMate의 파일을 건드리지 않게 임시 경로를 쓴다.
        with tempfile.TemporaryDirectory(prefix="SafeMate 시험 ") as name, \
                mock.patch.object(sl, "INSTANCE_PATH", Path(name) / "instance.json"), \
                mock.patch.object(rt, "SingleInstance", return_value=lock), mock.patch.object(sl, "Engine", return_value=engine), \
                mock.patch.object(sl, "Window", side_effect=RuntimeError("창 오류")), mock.patch.dict(os.environ), \
                self.assertRaises(RuntimeError):
            sl.main([])
        self.assertEqual((engine.request_stop.call_count, lock.release.call_count), (1, 1))

    def test_T06_no_terminal_uses_log_file(self):
        """T-06 터미널이 없으면 실행 로그 파일을 쓰고, 터미널이 있으면 그대로 둔다"""
        with tempfile.TemporaryDirectory(prefix="SafeMate 시험 ") as name, mock.patch.object(rt, "LOG_DIR", Path(name) / "로그"):
            sl.use_log_file()
            self.assertFalse((Path(name) / "로그").exists())
            with mock.patch.object(sys, "stdout", None), mock.patch.object(sys, "stderr", None):
                sl.use_log_file()
                sl.log("확인")
                stream = sys.stderr
            stream.close()
            logs = list((Path(name) / "로그").glob("launcher_*.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("확인", logs[0].read_text(encoding="utf-8"))


# %% P층: 실제 프로세스와 실제 화면
FAKE_BACKEND = textwrap.dedent("""
    import json, os, sys, threading, time
    from pathlib import Path
    folder, lock = Path(os.environ["SM_TEST_FOLDER"]), threading.Lock()
    device, url = sys.argv[sys.argv.index("--device") + 1], os.environ["OLLAMA_BASE_URL"]
    def send(obj):
        with lock:
            sys.stdout.buffer.write((json.dumps(obj) + "\\n").encode()); sys.stdout.buffer.flush()
    def note(text):
        with (folder / "backend.txt").open("a", encoding="utf-8") as f:
            f.write(text + "\\n")
    def beat():
        while True:
            send({"type": "alive", "busy": None, "elapsed": 0})
            if (folder / "lock_now").exists():
                (folder / "lock_now").unlink()
                send({"type": "gpu_guard", "state": "not_loaded"})
            time.sleep(0.2)
    place = {k: device + ":0" for k in ("weights", "token_input", "token_output", "embedding")}
    target = {"url": url, "model": os.environ["OLLAMA_MODEL"], "num_ctx": int(os.environ["OLLAMA_NUM_CTX"])}
    send({"type": "hello", "protocol": 1})
    note("start " + " ".join(sys.argv[1:]))
    send({"type": "ready", "status": {"level": "ok", "text": ""}, "run_id": "t", "facts": {
        "embedding": {"requested": device, "selected": device, "details": {**place, "dimensions": 384}},
        "targets": {"a": target, "b": target}}})
    threading.Thread(target=beat, daemon=True).start()
    for line in sys.stdin.buffer:
        req = json.loads(line)
        note(req["op"])
        if req["op"] == "shutdown":
            send({"id": req["id"], "ok": True, "result": {}}); break
        answer = {"gpu_lock": {"locked": True, "state": "x"}, "gpu_unlock": {"unlocked": True, "state": "gpu_memory_full"}}
        send({"id": req["id"], "ok": True, "result": answer.get(req["op"], {})})
    note("end")
""")


def real_parts(folder: Path, opened: list) -> sl.Parts:
    """AI 서버와 백엔드만 가짜로 바꾸고 나머지(프로세스·포트·Gradio 화면·응답 확인)는 실제 부품을 쓴다."""
    def make_server(profile):
        return rt.DedicatedOllama(sys.executable, profile, log_dir=folder / "logs",
                                  command=[sys.executable, str(folder / "fake_ollama.py"), str(folder)])

    def make_client(server, profile, env, proxies):
        return ui_client.BackendClient(sys.executable, rt.EMBEDDING_DEVICE[profile], extra_args=["--require-gpu"],
                                       env={**rt.backend_env(server, env, proxies=proxies), "SM_TEST_FOLDER": str(folder)},
                                       log_path=folder / "logs" / "backend.log", hide_window=True)

    def measured(server):
        return rt.generate_briefly(server.port, 0.1) and {"ok": True, "reason": ""}

    def verify(server):
        return rt.verify_llm(server, measure=measured)
    return sl.Parts(gpu_names=lambda: ARC, inspect_existing=lambda: {"running": False}, make_server=make_server, make_client=make_client,
                    verify=verify, recover=lambda server: rt.recover_llm(server, verify=verify),
                    open_browser=lambda url: opened.append(url) or True,
                    record=lambda result, cause: rt.record_check(result, cause, folder / "checks.jsonl"))


CRASH = textwrap.dedent("""
    import json, os, sys, threading, time
    from pathlib import Path
    from unittest import mock
    import safemate_launcher as sl, safemate_runtime as rt, test_safemate_launcher as t, ui_client
    folder, opened = Path(sys.argv[1]), []
    ui_client.BACKEND_SCRIPT = folder / "fake_backend.py"
    engine = sl.Engine(t.real_parts(folder, opened), folder / "instance.json")
    threading.Thread(target=engine.run, daemon=True).start()
    end = time.monotonic() + 60
    while time.monotonic() < end and not opened:
        time.sleep(0.1)
    pids = sorted(engine.server.pids() | {engine.client.proc.pid} | rt.descendants(engine.client.proc.pid))
    (folder / "crash.json").write_text(json.dumps({"opened": opened, "identity": t.tr.identify(pids), "ollama": engine.server.port}))
    os._exit(9)
""")


class P_Process(tr.FakeCase):
    def setUp(self):
        super().setUp()
        (self.folder / "fake_backend.py").write_text(FAKE_BACKEND, encoding="utf-8")
        for target in (mock.patch.object(ui_client, "BACKEND_SCRIPT", self.folder / "fake_backend.py"), mock.patch.object(sl, "log")):
            target.start()
            self.addCleanup(target.stop)

    def backend_notes(self):
        path = self.folder / "backend.txt"
        return path.read_text(encoding="utf-8").split("\n")[:-1] if path.exists() else []

    def test_P01_start_recover_and_stop(self):
        """P-01 실제 프로세스와 Gradio 화면: 시작 → 새 질문 차단 복구 → 서버 종료 복구 → 종료. 다른 서버는 그대로이고 남은 프로세스는 없다"""
        _, other = self.foreign()
        opened: list[str] = []
        engine = sl.Engine(real_parts(self.folder, opened), self.folder / "실행 정보" / "instance.json")
        codes: list[int] = []
        worker = threading.Thread(target=lambda: codes.append(engine.run()), daemon=True)
        worker.start()
        self.addCleanup(lambda: (engine.request_stop(), worker.join(30)))
        # 1. 시작: 화면이 응답하고 127.0.0.1에서만 열리며, 브라우저는 한 번만 연다.
        self.assertTrue(self.wait_for(lambda: opened or engine.snapshot().phase == "choice", 60), engine.snapshot())
        state = engine.snapshot()
        self.assertEqual((state.phase, state.gpu, opened), ("running", rt.VERIFIED, [state.url]))
        port = int(state.url.rsplit(":", 1)[1])
        self.assertTrue(sl.page_ready(port))
        self.assertEqual(sl.running_url(engine.instance_path), state.url)
        server, client = engine.server, engine.client
        pids = server.pids() | {client.proc.pid} | rt.descendants(client.proc.pid)
        mine = pids | {os.getpid()}
        self.assertEqual({host for host, _, pid in rt.listeners() if pid in mine}, {"127.0.0.1"})
        self.assertEqual(self.backend_notes()[0], "start --device xpu --require-gpu")
        # 2. 새 질문이 막히면 막은 것을 확인한 뒤 복구하고 푼다.
        (self.folder / "lock_now").write_text("", encoding="utf-8")
        self.assertTrue(self.wait_for(lambda: self.backend_notes().count("gpu_unlock") == 1, 30))
        self.assertTrue(self.wait_for(lambda: engine.snapshot().phase == "running"))
        # 3. 전용 서버가 끝나면 같은 포트에서 다시 시작해 확인한다.
        engine.last_recovery = -1000
        ollama, old = server.port, server.pids()
        server.job.terminate()
        self.assertTrue(self.wait_for(lambda: self.backend_notes().count("gpu_unlock") == 2, 30), engine.snapshot())
        self.assertTrue(self.wait_for(lambda: engine.snapshot().phase == "running"))
        self.assertEqual((server.port, server.alive, bool(old & server.pids())), (ollama, True, False))
        self.assertEqual(self.backend_notes()[1:], ["gpu_lock", "gpu_unlock"] * 2)      # 질문이나 승인을 다시 보내지 않음
        self.assertEqual((len(opened), self.count("/api/chat")), (1, 3))
        # 4. 종료: 백엔드가 스스로 끝나고, 프로세스·포트·상태 파일이 남지 않는다. 다른 서버는 그대로다.
        identity = tr.identify(pids | server.pids() | rt.descendants(client.proc.pid))
        engine.post(sl.STOP)
        worker.join(60)
        state = engine.snapshot()
        self.assertEqual((state.phase, state.code, codes, engine.forced), ("stopped", "", [0], False))
        self.assertEqual(self.backend_notes()[-2:], ["shutdown", "end"])
        self.assertEqual(tr.still_running(identity), [])
        self.assertFalse({port, ollama} & {used for _, used, _ in rt.listeners()})
        self.assertFalse(engine.instance_path.exists())
        self.assertTrue(self.responds(other))
        rows = [json.loads(line) for line in (self.folder / "checks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["cause"] for row in rows], ["시작", "임베딩", "새 질문 차단(not_loaded)", "전용 서버 종료"])

    def web_stop_during_save(self, seconds: float):
        """실제 화면에 HTTP로 종료를 요청한다. 가짜 백엔드는 저장에 seconds초 걸린다. (engine, 종료 코드, 확인 정보)를 돌려준다."""
        slow = FAKE_BACKEND.replace('    note(req["op"])\n',
                                    f'    note(req["op"])\n    if req["op"] == "press": time.sleep({seconds}); note("saved")\n')
        self.assertNotEqual(slow, FAKE_BACKEND)
        (self.folder / "fake_backend.py").write_text(slow, encoding="utf-8")
        opened: list[str] = []
        engine = sl.Engine(real_parts(self.folder, opened), self.folder / "instance.json")
        codes: list[int] = []
        worker = threading.Thread(target=lambda: codes.append(engine.run()), daemon=True)
        worker.start()
        self.addCleanup(lambda: (engine.request_stop(), worker.join(60)))
        self.assertTrue(self.wait_for(lambda: opened or engine.snapshot().phase == "choice", 60), engine.snapshot())
        url, server, client = engine.snapshot().url, engine.server, engine.client
        identity = tr.identify(server.pids() | {client.proc.pid} | rt.descendants(client.proc.pid))
        ports = {int(url.rsplit(":", 1)[1]), server.port}
        demo = engine.page.demo
        ids = {getattr(b, "elem_id", None): b._id for b in demo.blocks.values()}

        def click(elem_id, data=(), origin=url):
            number = next(d["id"] for d in demo.config["dependencies"]
                          if d["backend_fn"] and [list(t) for t in d["targets"]] == [[ids[elem_id], "click"]])
            request = urllib.request.Request(url + "/gradio_api/run/predict", method="POST",
                                             headers={"Content-Type": "application/json", "Origin": origin},
                                             data=json.dumps({"data": list(data), "fn_index": number, "session_hash": "tab-a"}).encode())
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as reply:
                return json.dumps(json.load(reply)["data"], ensure_ascii=False)

        def code():
            return re.findall(r'"([0-9a-f]{32})"', click("sm-nav-stop"))[0]
        # 1. 다른 사이트에서 보낸 요청과 취소로는 종료되지 않는다.
        first = code()
        self.assertIn("종료하지 않았어요", click("sm-stop-yes", [first], origin="http://evil.example"))
        click("sm-stop-no")
        self.assertIn("종료하지 않았어요", click("sm-stop-yes", [first]))
        time.sleep(1.5)
        self.assertEqual((engine.snapshot().phase, worker.is_alive()), ("running", True))
        # 2. 저장을 시작한 뒤 종료하면, 안내를 먼저 받고 같은 순서로 정리한다.
        client.submit("press", {})
        self.assertTrue(self.wait_for(lambda: "press" in self.backend_notes()))
        last = code()
        self.assertIn("종료하고 있어요", click("sm-stop-yes", [last]))
        with contextlib.suppress(OSError):           # 연속 클릭: 같은 안내를 받거나 이미 닫혀 연결되지 않는다
            self.assertIn("종료하고 있어요", click("sm-stop-yes", [last]))
        worker.join(60)
        self.assertFalse(worker.is_alive())
        self.assertEqual(tr.still_running(identity), [])
        self.assertFalse(ports & {used for _, used, _ in rt.listeners()})
        self.assertFalse(engine.instance_path.exists())
        return engine, codes

    def test_P04_web_stop_waits_for_saving(self):
        """P-04 웹 화면에서 종료: 저장을 한 번만 마친 뒤 백엔드와 서버를 정리하고, 다른 서버는 그대로 둔다"""
        _, other = self.foreign()
        engine, codes = self.web_stop_during_save(3)
        self.assertEqual(self.backend_notes()[-4:], ["press", "saved", "shutdown", "end"])
        self.assertEqual(self.backend_notes().count("saved"), 1)
        self.assertEqual((engine.snapshot().phase, engine.snapshot().code, codes, engine.forced), ("stopped", "", [0], False))
        self.assertNotIn("결과 미확인", engine.snapshot().message)
        self.assertTrue(self.responds(other))

    def test_P05_web_stop_after_waiting_too_long_is_unconfirmed(self):
        """P-05 기다리는 시간을 넘겨 강제 종료하면 성공으로 보이지 않고 결과 미확인으로 알린다. 남은 프로세스는 없고 다른 서버는 그대로다"""
        _, other = self.foreign()
        with mock.patch.object(ui_client, "SHUTDOWN_WAIT", 2.0), mock.patch.object(sys, "stderr", io.StringIO()):
            engine, _ = self.web_stop_during_save(60)
        self.assertEqual((engine.forced, self.backend_notes().count("saved")), (True, 0))
        self.assertIn("결과 미확인", engine.snapshot().message)
        self.assertTrue(sl.Window.must_read(engine.snapshot()))
        self.assertTrue(self.responds(other))

    def test_P02_cancel_while_backend_is_starting(self):
        """P-02 백엔드가 준비되기 전에 종료해도 기다리지 않고, 백엔드와 자식·전용 서버가 남지 않는다"""
        (self.folder / "fake_backend.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        opened: list[str] = []
        engine = sl.Engine(real_parts(self.folder, opened), self.folder / "instance.json")
        worker = threading.Thread(target=engine.run, daemon=True)
        worker.start()
        self.addCleanup(lambda: (engine.request_stop(), worker.join(30)))
        self.assertTrue(self.wait_for(lambda: engine.client is not None and engine.client.proc is not None, 30))
        self.assertTrue(self.wait_for(lambda: rt.descendants(engine.client.proc.pid)))
        identity = tr.identify(engine.server.pids() | {engine.client.proc.pid} | rt.descendants(engine.client.proc.pid))
        started = time.monotonic()
        with mock.patch.object(sys, "stderr", io.StringIO()):
            engine.request_stop()
            worker.join(30)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual((engine.snapshot().phase, engine.snapshot().code, opened), ("stopped", "", []))
        self.assertEqual(tr.still_running(identity), [])

    def test_P03_launcher_crash_leaves_nothing(self):
        """P-03 실행기가 정리 없이 끝나도 전용 서버는 함께 끝나고 백엔드는 스스로 끝난다. 남은 상태 파일은 믿지 않는다"""
        _, other = self.foreign()
        done = subprocess.run([sys.executable, "-c", CRASH, str(self.folder)], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=120, check=False,
                              env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        self.assertEqual(done.returncode, 9, done.stderr[-800:])
        data = json.loads((self.folder / "crash.json").read_text())
        self.assertEqual(len(data["opened"]), 1)
        identity = {int(pid): started for pid, started in data["identity"].items()}
        self.assertGreaterEqual(len(identity), 4)
        self.wait_for(lambda: not tr.still_running(identity))
        self.assertEqual(tr.still_running(identity), [])       # 실패하면 남은 프로세스의 번호와 이름이 보인다
        self.assertEqual(self.backend_notes()[-1], "end")
        self.assertNotIn(data["ollama"], {used for _, used, _ in rt.listeners()})
        self.assertTrue((self.folder / "instance.json").exists())
        self.assertIsNone(sl.running_url(self.folder / "instance.json"))
        self.assertTrue(self.responds(other))


# 공통 준비 클래스만 빌려 쓴다(실행 관리 테스트를 여기서 다시 실행하지 않음)
P_Process = unittest.skipUnless(os.name == "nt", "Windows 전용")(P_Process)


if __name__ == "__main__":
    unittest.main()
