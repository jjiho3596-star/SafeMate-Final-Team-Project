"""SafeMate 7단계 화면 쪽 테스트 (화면 환경 .venv-ui 에서 실행, 백엔드·GPU·Ollama 불필요)

핵심 요약
- R층: 출력 안전(이스케이프·링크), 긴 답변 구역 나누기(문장 보존), 승인 카드 구조(원문 보존·모의 안내), 패널 표시
- W층: Gradio 구성 (이벤트 비공개, 변경 작업 줄 하나·한 번만 실행, 분석 끔, 미리보기 날짜별 일정)
- P층(화면 쪽): BackendClient가 가짜 백엔드 자식 프로세스와 통신 — 요청 번호 짝, 늦은 응답 무시, 백엔드 종료·무응답 감지,
  화면 대기 한도에서 재전송하지 않음. --with-backend를 붙이면 실제 ui_backend(.venv-xpu)와 한 번 왕복한다.
- L층: (8단계) 실행기용 선택 옵션 — 쓰지 않으면 기존과 같음, 백엔드에만 적용, GPU 막힘 알림과 해제
실행: .venv-ui\\Scripts\\python.exe test_safemate_ui.py -v [--with-backend]
"""

# %% 공통 라이브러리와 실행 옵션
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
import uuid
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # 이 테스트 프로세스에서만 (전역 설정 변경 아님)

import httpx  # noqa: E402  (Gradio와 함께 설치된 패키지)

import safemate_ui as ui  # noqa: E402
import ui_client  # noqa: E402
import ui_preview  # noqa: E402

ROOT = Path(__file__).resolve().parent
WITH_BACKEND = "--with-backend" in sys.argv
if WITH_BACKEND:
    sys.argv.remove("--with-backend")


# %% R층: 렌더링·출력 안전
class R_Render(unittest.TestCase):
    def test_R01_chat_escapes_html(self):
        """R-01 사용자·AI 글자 속 HTML은 글자 그대로(이스케이프), 스크립트·이미지 태그가 만들어지지 않는다"""
        rows = ui.chat_value([{"role": "user", "kind": "answer", "text": "<img src=x onerror=alert(1)> <b>굵게</b>"},
                              {"role": "assistant", "kind": "answer", "text": "<script>alert(2)</script>"}])
        joined = "".join(r["content"] for r in rows)
        self.assertNotIn("<img", joined)
        self.assertNotIn("<script", joined)
        self.assertIn("&lt;img", joined)

    def test_R02_long_answer_sections_keep_text(self):
        """R-02 백엔드 고정 형식(빈 줄·• ·[이름표])만 나누고 모든 문장을 그대로 담는다"""
        text = ("본문 첫 문장입니다.\n\n[공식 안전 안내] (원문)\n• “보온에 유의합니다.”\n  (출처: 기관, 「문서」 PDF 2면)\n\n"
                "[확인한 예보] (값)\n• 인천 15시~16시: 기온 4.1°C\n(예보 출처: Open-Meteo)")
        html = ui._answer_html(text)
        for piece in ("본문 첫 문장입니다.", "공식 안전 안내", "“보온에 유의합니다.”", "(출처: 기관, 「문서」 PDF 2면)",
                      "확인한 예보", "인천 15시~16시: 기온 4.1°C", "(예보 출처: Open-Meteo)"):
            self.assertIn(ui.esc(piece), html)
        self.assertEqual(html.count('class="sm-ans-sec"'), 2)
        self.assertEqual(ui._answer_html("짧은 답변이에요."), '<div class="sm-msg-text">짧은 답변이에요.</div>')

    def test_R03_facts_only_when_given(self):
        """R-03 예보 요약은 백엔드 facts가 있을 때만, 그때 예보 원문은 접어서(지우지 않고) 보관"""
        text = "본문\n\n[확인한 예보] (값)\n• 기온 4.1°C"
        self.assertNotIn("sm-ans-facts", ui._answer_html(text))
        with_facts = ui._answer_html(text, {"title": "15시 인천 예보", "items": [["기온", "4.1°C"]]})
        self.assertIn("sm-ans-facts", with_facts)
        self.assertIn("예보 원문 보기", with_facts)
        self.assertIn(ui.esc("• 기온 4.1°C")[2:], with_facts)

    def test_R07_facts_show_missing_and_zero(self):
        """R-07 예보 요약은 '정보 없음'과 0, 범위와 일부 누락 안내를 받은 그대로 보여 준다(0을 숨기거나 바꾸지 않음)"""
        items = [["기온", "정보 없음"], ["체감", "0~3°C (일부 정보 없음)"], ["바람", "0m/s"], ["강수확률", "0%"]]
        html = ui._answer_html("본문\n\n[확인한 예보] (값)\n• 기온 확인 안 됨", {"title": "11~14시 인천 예보", "items": items})
        self.assertIn("11~14시 인천 예보", html)
        for label, value in items:
            self.assertIn(f'<span class="sm-fact-k">{label}</span> <span class="sm-fact-v">{ui.esc(value)}</span>', html)

    def test_R08_waterside_note_is_body_text_above_facts(self):
        """R-08 하천 안내(제목 줄 + 본문 줄)는 작은 구역 설명이 아니라 일반 본문으로, 예보 요약보다 위에 나온다"""
        note = "하천·계곡 같은 물가의 실제 수위, 상류에 내린 비, 출입 통제 여부는 확인하지 못했어요."
        html = ui._answer_html(f"하천은 피하세요.\n\n물가 안전 안내\n{note}\n\n[공식 안전 안내] (원문)\n• “수칙”\n\n[확인한 예보] (값)\n• 기온 4.1°C",
                               {"title": "15시 인천 예보", "items": [["기온", "4.1°C"]]})
        self.assertIn(f'<div class="sm-ans-block"><p class="sm-ans-p">물가 안전 안내</p><p class="sm-ans-p">{note}</p></div>', html)
        self.assertLess(html.index(note), html.index("sm-ans-facts"))
        self.assertLess(html.index(note), html.index('class="sm-ans-sec"'))
        self.assertEqual(html.count('class="sm-ans-sec"'), 2)

    def test_R04_card_structure_and_fallback(self):
        """R-04 카드: 구조화 값이 있으면 항목으로, 없으면 원문. B는 모의 안내·보호자 문장이 항상 포함"""
        help_card = ui.render_card(ui_preview.CARD_HELP)
        self.assertIn("실제로 보호자에게 연락하지 않아요", help_card["foot"])
        self.assertIn(ui.esc(ui_preview.HELP_MESSAGE), help_card["body"])
        self.assertLess(help_card["body"].index("보호자에게 보낼 문장"), help_card["body"].index("요청할 물품"))
        plain = ui.render_card(ui_preview.CARD_PLAIN)
        self.assertIn(ui.esc(ui_preview.CARD_PLAIN["preview"]), plain["body"])
        self.assertEqual(ui.render_card(None), {"head": "", "body": "", "foot": ""})

    def test_R05_links_http_only(self):
        """R-05 근거 링크는 http(s)만 링크로, javascript:·file: 은 글자만"""
        self.assertIn('href="https://example.org/"', ui.link("https://example.org/"))
        for bad in ("javascript:alert(1)", "file:///C:/secret.txt", "data:text/html,x"):
            self.assertNotIn("href", ui.link(bad))

    def test_R06_status_preview_never_says_ok(self):
        """R-06 미리보기에서는 실제 연결이 아니므로 '사용 가능'을 표시하지 않는다"""
        preview = ui.render_status({"level": "ok", "text": ""}, preview=True)
        self.assertNotIn("사용 가능", preview)
        self.assertIn("백엔드 미연결", preview)
        self.assertIn("사용 가능", ui.render_status({"level": "ok", "text": ""}))


# %% W층: Gradio 구성
class W_Config(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = ui.build_ui(ui_preview.PreviewController(), preview=True, preview_states=ui_preview.PREVIEW_STATES)

    def test_W01_all_events_private(self):
        """W-01 모든 이벤트가 API 목록에 공개되지 않는다"""
        self.assertTrue(all(d["api_visibility"] == "private" for d in self.demo.config["dependencies"]))

    def test_W02_change_events_single_lane(self):
        """W-02 변경 작업 이벤트는 sm-change 줄 하나(동시 1개)·실행 중 중복 무시(once)"""
        change = [fn for fn in self.demo.fns.values() if getattr(fn, "concurrency_id", None) == "sm-change"]
        self.assertGreaterEqual(len(change), 6)
        self.assertTrue(all(fn.concurrency_limit == 1 and fn.trigger_mode == "once" for fn in change))

    def test_W03_analytics_off(self):
        """W-03 Gradio 분석(외부 전송)을 끈다"""
        self.assertFalse(self.demo.analytics_enabled)

    def test_W04_elem_ids(self):
        """W-04 화면 요소 이름(elem_id)이 있다 (CSS·접근성·시험의 기준)"""
        ids = {getattr(b, "elem_id", None) for b in self.demo.blocks.values()}
        for name in ("sm-sidebar", "sm-chat", "sm-input", "sm-send", "sm-card-box", "sm-approve", "sm-reject", "sm-panel",
                     "sm-token", "sm-card-id"):
            self.assertIn(name, ids)

    def test_W05_preview_schedule_follows_request(self):
        """W-05 미리보기 일정 패널은 요청한 날짜를 돌려준다(오늘·내일 되돌아감 오류 재발 방지)"""
        c = ui_preview.PreviewController()
        self.assertEqual([c.panel("s", "schedule", day=d)["day"] for d in ("오늘", "내일", "오늘")], ["오늘", "내일", "오늘"])


class W_PanelLane(unittest.TestCase):
    def test_W06_every_panel_update_uses_one_ordered_lane(self):
        """W-06 실제 화면에서 패널 내용을 바꾸는 이벤트는 모두 sm-panel 줄(1개씩, 누른 순서)에 있고 클릭을 버리지 않는다"""
        demo = ui.build_ui(SlowPanelController())
        body = next(b._id for b in demo.blocks.values() if getattr(b, "elem_id", None) == "sm-panel-body")
        fns = [fn for fn in demo.fns.values() if body in [o._id for o in fn.outputs]]
        self.assertGreaterEqual(len(fns), 13)
        for fn in fns:
            self.assertEqual((fn.concurrency_id, fn.concurrency_limit), ("sm-panel", 1))
            self.assertTrue(fn.queue)
            self.assertIn(fn.trigger_mode, ("multiple", "always_last"))


# %% P층(화면 쪽): 가짜 백엔드 자식 프로세스와 통신
FAKE_BACKEND = textwrap.dedent("""
    import json, sys, time, threading
    mode = sys.argv[-1]        # BackendClient는 '--device <값>'으로 실행하므로 마지막 인자를 모드로 쓴다
    out = sys.stdout.buffer
    lock = threading.Lock()
    def send(obj):
        with lock:
            out.write((json.dumps(obj, ensure_ascii=True) + "\\n").encode()); out.flush()
    send({"type": "hello", "protocol": 1})
    send({"type": "ready", "status": {"level": "ok", "text": ""}, "run_id": "test"})
    if mode == "alive":
        threading.Thread(target=lambda: [send({"type": "alive", "busy": None, "elapsed": 0}) or time.sleep(0.2)
                                         for _ in iter(int, 1)], daemon=True).start()
    for line in sys.stdin.buffer:
        req = json.loads(line)
        if mode == "die":
            sys.exit(3)
        if req["op"] == "shutdown":
            send({"id": req["id"], "ok": True, "result": {}}); break
        if req["op"] == "slow":
            time.sleep(1.5)
        send({"id": req["id"], "ok": True, "result": {"op": req["op"], "args": req["args"]}})
""")


class P_Client(unittest.TestCase):
    def client(self, mode: str) -> ui_client.BackendClient:
        folder = Path(tempfile.mkdtemp(prefix="sm_fake_backend_"))
        script = folder / "fake_backend.py"
        script.write_text(FAKE_BACKEND, encoding="utf-8")
        client = ui_client.BackendClient(sys.executable)
        original = ui_client.BACKEND_SCRIPT
        ui_client.BACKEND_SCRIPT = script
        self.addCleanup(setattr, ui_client, "BACKEND_SCRIPT", original)
        client.device = mode            # 가짜 백엔드는 --device 자리의 값을 모드로 받는다
        client.start(wait=30)
        self.addCleanup(client.close)
        return client

    def test_P10_call_roundtrip_unicode(self):
        """P-10 요청 번호로 짝을 맞추고 한글이 깨지지 않는다(ASCII 전송)"""
        client = self.client("alive")
        response = client.call("session_view", {"session_id": "가나다 😀"}, timeout=10)
        self.assertEqual(response["result"]["args"]["session_id"], "가나다 😀")

    def test_P11_wait_limit_abandons_without_resend(self):
        """P-11 화면 대기 한도를 넘기면 기다리기를 멈추고 같은 요청을 다시 보내지 않는다(늦은 응답은 무시)"""
        client = self.client("alive")
        controller = ui_client.BackendController(client, wait_limit=0.3)
        sent_before = client.next_id
        vms = list(controller._change("slow", {}, waiting_vm={"messages": [{"role": "user"}], "busy": True}))
        self.assertTrue(vms[-1].get("needs_refresh"))
        self.assertEqual(client.next_id, sent_before + 1)          # 재전송 없음
        time.sleep(2.0)                                            # 늦은 응답 도착 → 버려짐
        self.assertFalse(client.pending)

    def test_P12_backend_death_is_unconfirmed(self):
        """P-12 백엔드가 요청 도중 끝나면 '결과 미확인' 화면(성공·실패 단정 없음)과 재시작 안내"""
        client = self.client("die")
        controller = ui_client.BackendController(client, wait_limit=10)
        vm = controller._single("press", {"session_id": "a", "token": "b", "action_id": "c", "decision": "approve"})
        self.assertEqual(vm["status"]["level"], "unavailable")
        self.assertIn("다시 시작", vm["status"]["text"])

    def test_P13_no_alive_signal_means_unresponsive(self):
        """P-13 생존 신호가 끊기면 무응답으로 본다"""
        client = self.client("silent")
        client.last_alive -= ui_client.ALIVE_GAP + 1
        self.assertFalse(client.alive)


# %% L층: (8단계) 실행기용 선택 옵션
# 핵심 요약: 옵션을 쓰지 않으면 백엔드 실행 방법이 기존과 같다. 막힘 알림과 해제는 실행기만 쓴다.
GUARD_BACKEND = textwrap.dedent("""
    import json, os, sys
    def send(obj):
        sys.stdout.buffer.write((json.dumps(obj) + "\\n").encode()); sys.stdout.buffer.flush()
    print("stderr test", file=sys.stderr, flush=True)
    send({"type": "hello", "protocol": 1})
    send({"type": "ready", "status": {"level": "ok", "text": ""}, "run_id": "t", "facts": {"args": sys.argv[1:],
          "mark": os.environ.get("SM_TEST_MARK"), "path": "PATH" in os.environ}})
    answers = [{"unlocked": False, "state": "not_loaded"}, {"unlocked": True, "state": "gpu_memory_full"}]
    for line in sys.stdin.buffer:
        req = json.loads(line)
        if req["op"] == "shutdown":
            send({"id": req["id"], "ok": True, "result": {}}); break
        if req["op"] == "lock":
            send({"type": "gpu_guard", "state": "not_loaded"})
            send({"id": req["id"], "ok": True, "result": {}})
        elif req["op"] == "gpu_unlock" and answers:
            send({"id": req["id"], "ok": True, "result": answers.pop(0)})
        else:
            send({"id": req["id"], "ok": False, "code": "unknown_op", "executed": False, "message": "x"})
""")


class L_LauncherOptions(unittest.TestCase):
    def popen(self, **options) -> tuple[tuple, dict]:
        """실제로 실행하지 않고 Popen에 넘긴 값만 확인한다."""
        client = ui_client.BackendClient(sys.executable, "xpu", **options)
        with mock.patch.object(ui_client.subprocess, "Popen", side_effect=OSError("실행하지 않음")) as popen, \
                self.assertRaises(OSError):
            client.start()
        return popen.call_args.args, popen.call_args.kwargs

    def test_L01_defaults_are_unchanged(self):
        """L-01 옵션이 없으면 인자·환경·stderr·창 설정이 기존과 같다"""
        args, options = self.popen()
        self.assertEqual(args[0], [sys.executable, str(ui_client.BACKEND_SCRIPT), "--device", "xpu"])
        self.assertIsNone(options["stderr"])
        self.assertEqual(options["env"], dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"))
        self.assertEqual(options["creationflags"], ui_client.subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)

    def test_L02_options_reach_only_the_backend(self):
        """L-02 추가 인자·환경변수·로그·창 숨김은 백엔드에만 적용하고, 현재 환경과 넘긴 값은 바꾸지 않는다"""
        given, before = {"ONLY": "1"}, dict(os.environ)
        with tempfile.TemporaryDirectory(prefix="SafeMate 시험 ") as name:
            log = Path(name) / "로그 폴더" / "backend.log"
            args, options = self.popen(extra_args=["--require-gpu"], env=given, log_path=log, hide_window=True)
            self.assertTrue(options["stderr"].closed)            # 실행하지 못해도 로그 파일을 닫는다
        self.assertEqual(args[0][-3:], ["--device", "xpu", "--require-gpu"])
        self.assertEqual(options["env"], {"ONLY": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
        if os.name == "nt":
            self.assertTrue(options["creationflags"] & ui_client.subprocess.CREATE_NO_WINDOW)
        self.assertEqual((given, dict(os.environ)), ({"ONLY": "1"}, before))

    def test_L03_log_lock_notice_and_unlock(self):
        """L-03 실제 자식 프로세스: 한글·공백 경로에 로그를 남기고, 막힘 알림을 받고, 풀렸다는 답이 와야만 해제로 본다"""
        with tempfile.TemporaryDirectory(prefix="SafeMate 시험 ", ignore_cleanup_errors=True) as name:
            script, log = Path(name) / "가짜 백엔드.py", Path(name) / "로그 폴더" / "backend.log"
            script.write_text(GUARD_BACKEND, encoding="utf-8")
            client = ui_client.BackendClient(sys.executable, "xpu", extra_args=["--require-gpu"], log_path=log,
                                             env=dict(os.environ, SM_TEST_MARK="확인"), hide_window=True)
            with mock.patch.object(ui_client, "BACKEND_SCRIPT", script):
                info = client.start(wait=30)
            try:
                self.assertEqual(info["facts"], {"args": ["--device", "xpu", "--require-gpu"], "mark": "확인", "path": True})
                self.assertFalse(client.gpu_locked.is_set())
                client.call("lock")
                self.assertEqual((client.gpu_locked.wait(5), client.gpu_lock_state), (True, "not_loaded"))
                self.assertFalse(client.unlock_gpu())            # 아직 GPU에 없다는 답: 막힌 상태 유지
                self.assertTrue(client.gpu_locked.is_set())
                self.assertTrue(client.unlock_gpu())
                self.assertFalse(client.gpu_locked.is_set())
                client.call("lock")
                self.assertFalse(client.unlock_gpu())            # 거절 응답도 해제가 아니다
                self.assertTrue(client.gpu_locked.is_set())
            finally:
                client.close()
            self.assertIn("stderr test", log.read_text(encoding="utf-8"))
        self.assertNotIn("SM_TEST_MARK", os.environ)
        with self.assertRaises(ui_client.BackendGone):           # 백엔드가 끝났으면 막힌 상태를 유지한다
            client.unlock_gpu()
        self.assertTrue(client.gpu_locked.is_set())

    def test_L05_launch_waits_unless_told_not_to(self):
        """L-05 (8-2) 화면은 기본값이면 기존처럼 기다리고, block=False일 때만 바로 돌아온다. 주소와 공유 설정은 항상 같다"""
        calls = []
        for options in ({}, {"block": True}, {"block": False}):
            demo = mock.Mock()
            ui.launch(demo, port=7999, **options)
            calls.append(demo.launch.call_args.kwargs)
        self.assertEqual([call.pop("prevent_thread_lock") for call in calls], [False, False, True])
        for call in calls:
            self.assertEqual((call["server_name"], call["share"], call["inbrowser"], call["server_port"]), ("127.0.0.1", False, False, 7999))
            self.assertEqual(set(call), set(calls[0]))

    def test_L06_start_can_be_cancelled(self):
        """L-06 (8-2) 준비를 기다리는 중 취소하면 바로 끝난다. 이미 준비된 백엔드에는 적용되지 않는다"""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as name:
            script = Path(name) / "slow.py"
            script.write_text("import time; time.sleep(60)", encoding="utf-8")
            client = ui_client.BackendClient(sys.executable, "xpu", hide_window=True)
            threading.Timer(0.5, client.cancel_start).start()
            begun = time.monotonic()
            with mock.patch.object(ui_client, "BACKEND_SCRIPT", script), self.assertRaises(ui_client.BackendGone):
                client.start(wait=30)
            with mock.patch.object(sys, "stderr", io.StringIO()):
                client.close(0)
            self.assertLess(time.monotonic() - begun, 10)
            self.assertEqual((client.forced, client.proc.poll() is not None), (True, True))
        ready = ui_client.BackendClient(sys.executable)
        ready.ready_info = {"type": "ready"}
        ready.cancel_start()
        self.assertEqual((ready.cancelled, ready.ready.is_set(), ready.forced), (False, False, False))

    def test_L07_lock_needs_a_clear_answer(self):
        """L-07 (8-2) 막혔는지 분명한 응답만 믿고, 거절되거나 값이 이상하면 예외로 알린다"""
        client = ui_client.BackendClient(sys.executable)
        for answer, wanted in (({"locked": True}, True), ({"locked": False}, False)):
            with mock.patch.object(client, "call", return_value={"ok": True, "result": answer}) as call:
                self.assertIs(client.lock_gpu(), wanted)
            self.assertEqual(call.call_args.args[0], "gpu_lock")
        for response in ({"ok": False, "code": "unknown_op"}, {"ok": True, "result": {"locked": "yes"}}, {"ok": True, "result": None}):
            with mock.patch.object(client, "call", return_value=response), self.assertRaises(RuntimeError):
                client.lock_gpu()

    def test_L04_browser_cannot_unlock(self):
        """L-04 화면 컨트롤러와 화면 코드에는 차단 해제 작업이 없다"""
        self.assertFalse([name for name in dir(ui_client.BackendController) if "gpu" in name or "unlock" in name])
        self.assertNotIn("unlock", Path(ui.__file__).read_text(encoding="utf-8"))


# %% O층: 변경 작업의 결과 구분 (성공 · 실행 전 거절 · 보내지 않음 · 결과 미확인)
# 핵심 요약: 가짜 백엔드가 변경 작업을 늦게 처리하거나, 처리 도중 끝나거나, 오류로 답한다.
#            화면은 어떤 경우에도 화면 모델 하나로 끝나고, 요청은 한 번만 보낸다.
OUTCOME_BACKEND = textwrap.dedent("""
    import json, os, queue, sys, threading, time
    mode = sys.argv[-1]
    out, lock = sys.stdout.buffer, threading.Lock()
    SID = "a" * 32
    state = {"rev": 0, "busy": 0, "messages": [], "closed": 0}
    def send(obj):
        with lock:
            out.write((json.dumps(obj, ensure_ascii=True) + "\\n").encode()); out.flush()
    def vm(busy=False):
        return {"session_id": SID, "token": "" if busy else "%032x" % (state["rev"] + 1), "rev": state["rev"],
                "generation": 1, "status": {"level": "ok", "text": ""}, "messages": list(state["messages"]),
                "notice": None, "card": {"action_id": "card-1"} if state["rev"] == 0 else None,
                "can_end_consultation": False, "busy": busy, "input_text": None, "panel": None, "dev": None,
                "latest_evidence": None}
    jobs = queue.Queue()
    def work():
        while True:
            req = jobs.get()
            rid, op = req["id"], req["op"]
            if op == "open_session":
                time.sleep(1.0 if mode == "slow_open" else 0)
                send({"id": rid, "ok": True, "result": vm()}); continue
            if mode == "die":
                os._exit(3)
            if mode == "server_error":
                state["busy"] -= 1
                send({"id": rid, "ok": False, "code": "server_error", "message": "처리 중 오류가 났어요."}); continue
            time.sleep(1.2 if mode in ("slow", "frozen") else 0)
            state["rev"] += 1
            state["messages"].append({"role": "assistant", "kind": "answer", "text": "처리했어요: " + op})
            state["busy"] -= 1
            send({"id": rid, "ok": True, "result": vm()})
    threading.Thread(target=work, daemon=True).start()
    send({"type": "hello", "protocol": 1})
    send({"type": "ready", "status": {"level": "ok", "text": ""}, "run_id": "test"})
    if mode != "frozen":
        threading.Thread(target=lambda: [send({"type": "alive", "busy": None, "elapsed": 0}) or time.sleep(0.1)
                                         for _ in iter(int, 1)], daemon=True).start()
    for line in sys.stdin.buffer:
        req = json.loads(line); op = req["op"]
        if op == "shutdown":
            send({"id": req["id"], "ok": True, "result": {}}); break
        if op == "session_view":
            send({"id": req["id"], "ok": True, "result": vm(state["busy"] > 0)})
        elif op == "close_session":
            state["closed"] += 1
            send({"id": req["id"], "ok": True, "result": {"ok": True}})
        elif op == "stats":
            send({"id": req["id"], "ok": True, "result": dict(state)})
        elif mode == "rejected" and op != "open_session":
            send({"id": req["id"], "ok": False, "code": "bad_press", "executed": False,
                  "message": "요청 값이 올바르지 않아요."})
        else:
            if op != "open_session":
                state["busy"] += 1
            jobs.put(req)
""")
CHANGE_CALLS = {
    "send": lambda c, s, t: list(c.send(s, t, "안녕하세요"))[-1],
    "press": lambda c, s, t: c.press(s, t, "card-1", "approve"),
    "end_consultation": lambda c, s, t: c.end_consultation(s, t),
    "new_conversation": lambda c, s, t: c.new_conversation(s, t),
    "reset_demo": lambda c, s, t: c.reset_demo(s, t),
}


def all_text(vm: dict) -> str:
    """화면에 보이는 안내·상태·대화 글자를 한 문자열로 모은다."""
    return " ".join([vm.get("notice") or "", vm["status"].get("text") or "", *[m["text"] for m in vm["messages"]]])


class FakeBackendCase(unittest.TestCase):
    def start(self, mode: str, wait_limit: float = 10.0, source: str = OUTCOME_BACKEND):
        folder = Path(tempfile.mkdtemp(prefix="sm_outcome_"))
        script = folder / "fake_backend.py"
        script.write_text(source, encoding="utf-8")
        original = ui_client.BACKEND_SCRIPT
        ui_client.BACKEND_SCRIPT = script
        self.addCleanup(setattr, ui_client, "BACKEND_SCRIPT", original)
        client = ui_client.BackendClient(sys.executable, device=mode)
        client.start(wait=30)
        self.addCleanup(client.close)
        self.sent: list[str] = []                    # 실제로 보낸 작업 이름 (재전송 확인용)
        submit = client.submit

        def spy(op, args=None):
            result = submit(op, args)
            self.sent.append(op)
            return result
        client.submit = spy
        return client, ui_client.BackendController(client, wait_limit=wait_limit)

    def opened(self, mode: str, wait_limit: float = 10.0):
        client, controller = self.start(mode)
        sid, vm = controller.open_session()
        controller.wait_limit = wait_limit
        return client, controller, sid, vm


class O_Outcome(FakeBackendCase):
    def assert_unconfirmed(self, vm: dict, *, can_check: bool = True) -> None:
        text = all_text(vm)
        self.assertIn("결과 미확인", text)
        for claim in ("저장했어요", "처리하지 못했어요", "실패했"):     # 성공·실패로 단정하지 않는다
            self.assertNotIn(claim, text)
        self.assertEqual(vm["token"], "")                          # 확인 전에는 새 변경 요청을 할 수 없다
        self.assertTrue(vm["busy"])
        self.assertEqual(bool(vm.get("needs_refresh")), can_check)

    def test_O01_timeout_every_change_is_unconfirmed(self):
        """O-01 시간 초과: 보내기·승인·끝내기·새 대화·초기화 모두 '결과 미확인'(화면 유지, 잠금, 재전송 0)"""
        for name, call in CHANGE_CALLS.items():
            with self.subTest(op=name):
                _, controller, sid, vm = self.opened("slow", 0.3)
                out = call(controller, sid, vm["token"])
                self.assert_unconfirmed(out)
                self.assertEqual(out["status"]["level"], "ok")     # 백엔드는 살아 있으므로 '응답하지 않아요'가 아니다
                self.assertEqual(out["session_id"], sid)
                self.assertEqual((out.get("card") or {}).get("action_id"), "card-1")
                time.sleep(1.4)
                self.assertEqual(self.sent.count(name), 1)

    def test_O02_open_session_timeout(self):
        """O-02 세션 열기 시간 초과: StopIteration 없이 안내하고, 늦게 만들어진 세션은 닫힘을 알린다"""
        client, controller = self.start("slow_open", 0.2)
        sid, vm = controller.open_session()
        self.assertEqual((sid, vm["status"]["level"], vm["messages"]), ("", "unavailable", []))
        self.assertIn("새로", vm["status"]["text"])
        time.sleep(1.4)
        self.assertEqual(self.sent.count("open_session"), 1)
        self.assertEqual(client.call("stats")["result"]["closed"], 1)

    def test_O03_backend_death_keeps_screen(self):
        """O-03 승인 도중 백엔드 종료: 대화·카드는 남기고 '결과 미확인'과 재시작 안내, 확인 버튼 없음"""
        _, controller, sid, vm = self.opened("die")
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assert_unconfirmed(out, can_check=False)
        self.assertEqual(out["status"]["level"], "unavailable")
        self.assertIn("다시 시작", out["status"]["text"])
        self.assertIsNotNone(out["card"])
        # 그 뒤의 요청은 보내지 않고, 먼저 보낸 요청의 '결과 미확인' 안내를 지우지 않는다.
        again = controller.press(sid, vm["token"], "card-1", "approve")
        self.assertIn("결과 미확인", all_text(again))
        self.assertEqual(self.sent.count("press"), 1)

    def test_O04_not_sent_is_not_unconfirmed(self):
        """O-04 이미 끝난 백엔드에는 보내지 못함: '보내지 않았어요'이고 '결과 미확인'이 아니다"""
        client, controller, sid, vm = self.opened("ok")
        client._mark_gone("AI 백엔드가 멈췄어요.")
        out = list(controller.send(sid, vm["token"], "안녕하세요"))[-1]
        self.assertIn("보내지 않았어요", all_text(out))
        self.assertNotIn("결과 미확인", all_text(out))
        self.assertEqual((out["input_text"], self.sent.count("send")), ("안녕하세요", 0))

    def test_O05_rejected_vs_server_error(self):
        """O-05 실행 전 거절은 화면·토큰 유지, 처리 중 오류(server_error)는 '결과 미확인'"""
        _, controller, sid, vm = self.opened("rejected")
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assertEqual((out["token"], out["busy"], bool(out.get("needs_refresh"))), (vm["token"], False, False))
        self.assertNotIn("결과 미확인", all_text(out))
        _, controller, sid, vm = self.opened("server_error")
        self.assert_unconfirmed(controller.press(sid, vm["token"], "card-1", "approve"))

    def test_O06_locked_until_checked(self):
        """O-06 미확인 동안 새 변경은 보내지 않고 문장을 보존, 처리 중 확인은 계속 잠금, 끝난 뒤 확인하면 실제 결과"""
        _, controller, sid, vm = self.opened("slow", 0.3)
        controller.press(sid, vm["token"], "card-1", "approve")
        blocked = list(controller.send(sid, vm["token"], "다음 질문"))[-1]
        self.assert_unconfirmed(blocked)
        self.assertEqual(blocked["input_text"], "다음 질문")
        self.assert_unconfirmed(controller.session_view(sid))       # 아직 처리 중
        self.assertEqual((self.sent.count("send"), self.sent.count("press")), (0, 1))
        time.sleep(1.3)
        done = controller.session_view(sid)
        self.assertEqual((done["busy"], bool(done.get("needs_refresh")), done["card"]), (False, False, None))
        self.assertEqual(done["messages"][-1]["text"], "처리했어요: press")
        controller.wait_limit = 10
        self.assertEqual(list(controller.send(sid, done["token"], "다음 질문"))[-1]["rev"], 2)

    def test_O07_response_at_the_limit_is_used(self):
        """O-07 기다리기를 멈추기 직전에 도착한 응답은 버리지 않고 사용한다"""
        client, controller, sid, vm = self.opened("slow", 0.3)
        abandon = client.abandon

        def late_abandon(*args, **kw):
            time.sleep(1.5)                                         # 한도 초과와 포기 사이에 응답이 도착한 상황
            return abandon(*args, **kw)
        client.abandon = late_abandon
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assertEqual((out["rev"], out["busy"], out["messages"][-1]["text"]), (1, False, "처리했어요: press"))

    def test_O08_oversized_text_is_not_sent(self):
        """O-08 아주 긴 문장(64KB 초과 포함)은 보내지 않고 바로 안내, 문장·카드·토큰 유지"""
        _, controller, sid, vm = self.opened("ok", 1.0)
        for size in (2001, 70000):
            with self.subTest(size=size):
                out = list(controller.send(sid, vm["token"], "가" * size))[-1]
                self.assertIn("600자", out["notice"] or "")
                self.assertEqual((len(out["input_text"] or ""), out["token"], out["card"]["action_id"]),
                                 (size, vm["token"], "card-1"))
        self.assertEqual(self.sent.count("send"), 0)

    def test_O09_alive_gap_is_unconfirmed(self):
        """O-09 기다리는 중 생존 신호가 끊기면 '결과 미확인'이고, 백엔드가 돌아오면 확인할 수 있다"""
        client, controller, sid, vm = self.opened("frozen", 0.5)
        original = ui_client.ALIVE_GAP
        ui_client.ALIVE_GAP = 0.4
        self.addCleanup(setattr, ui_client, "ALIVE_GAP", original)
        client.last_alive = time.monotonic()                        # 보낼 때는 살아 있고, 기다리는 중에 끊긴다
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assert_unconfirmed(out)
        self.assertEqual(out["status"]["level"], "unavailable")
        ui_client.ALIVE_GAP = original
        client.last_alive = time.monotonic()
        time.sleep(1.2)
        self.assertEqual(controller.session_view(sid)["messages"][-1]["text"], "처리했어요: press")

    def test_O10_bad_message_does_not_kill_reader(self):
        """O-10 응답 번호·경과 시간의 형식이 이상해도 응답 읽기가 멈추지 않는다"""
        bad = 'send({"id": [1], "ok": True}); send({"type": "alive", "busy": None, "elapsed": "x"})\n'
        source = FAKE_BACKEND.replace("for line in sys.stdin.buffer:", bad + "for line in sys.stdin.buffer:", 1)
        client, _ = self.start("silent", source=source)
        self.assertTrue(client.call("session_view", {}, timeout=3)["ok"])

    def test_O09b_not_alive_before_send_is_not_sent(self):
        """O-09b 보내기 전부터 생존 신호가 없으면 보내지 않고 '보내지 않았어요'로 알린다(결과 미확인 아님)"""
        client, controller, sid, vm = self.opened("ok")
        original = ui_client.ALIVE_GAP
        ui_client.ALIVE_GAP = -1.0
        self.addCleanup(setattr, ui_client, "ALIVE_GAP", original)
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assertIn("보내지 않았어요", all_text(out))
        self.assertNotIn("결과 미확인", all_text(out))
        self.assertEqual((out["status"]["level"], self.sent.count("press")), ("unavailable", 0))

    def test_O11b_closed_generator_is_unconfirmed(self):
        """O-11b 보낸 뒤 화면 연결이 끊겨 생성기가 닫히면 결과 미확인으로 잠그고, 확인하면 실제 결과를 보여 준다"""
        _, controller, sid, vm = self.opened("slow")
        original = ui_client.time.monotonic
        stream = controller._change("send", {"session_id": sid, "token": vm["token"], "text": "안녕하세요"},
                                    waiting_vm={**vm, "messages": [{"role": "assistant", "kind": "waiting", "text": ""}]})
        jump = {"by": 0.0}
        ui_client.time.monotonic = lambda: original() + jump["by"]
        self.addCleanup(setattr, ui_client.time, "monotonic", original)
        controller.wait_limit = 61.1
        real_wait = ui_client.threading.Event.wait

        def short_wait(event, timeout=None):              # 첫 대기에서 61초가 지난 것으로 만든다(실제로 기다리지 않음)
            if timeout is not None and timeout > 2 and not jump["by"]:
                jump["by"] = 61.0
                self.client_alive()
                return False
            return real_wait(event, timeout)
        self.client_alive = lambda: setattr(controller.client, "last_alive", ui_client.time.monotonic())
        ui_client.threading.Event.wait = short_wait
        self.addCleanup(setattr, ui_client.threading.Event, "wait", real_wait)
        self.assertIn("오래 걸리고 있어요", next(stream)["messages"][-1]["text"])
        stream.close()                                    # 브라우저 연결 끊김
        ui_client.threading.Event.wait = real_wait
        ui_client.time.monotonic = original
        controller.client.last_alive = original()
        self.assert_unconfirmed(controller.press(sid, vm["token"], "card-1", "approve"))
        time.sleep(1.4)
        self.assertEqual(controller.session_view(sid)["messages"][-1]["text"], "처리했어요: send")
        self.assertEqual((self.sent.count("send"), self.sent.count("press")), (1, 0))

    def test_O13_check_says_when_nothing_was_accepted(self):
        """O-13 확인했더니 접수 기록(rev)이 그대로면 '바뀐 것이 없어요'로 알리고 잠금을 푼다"""
        _, controller, sid, vm = self.opened("server_error")
        controller.press(sid, vm["token"], "card-1", "approve")
        done = controller.session_view(sid)
        self.assertIn("바뀐 것이 없어요", done["notice"])
        self.assertEqual((done["token"], done["busy"]), (vm["token"], False))

    def test_O11_request_in_flight_blocks_new_change(self):
        """O-11 앞 요청을 기다리는 동안 온 다른 변경 요청은 보내지 않는다"""
        _, controller, sid, vm = self.opened("slow")
        stream = controller.send(sid, vm["token"], "안녕하세요")
        next(stream)                                                # 대기 화면
        worker = threading.Thread(target=lambda: next(stream, None), daemon=True)
        worker.start()                                              # 전송 뒤 기다리는 중
        time.sleep(0.2)
        self.assertIn("보내지 않았어요", all_text(controller.press(sid, vm["token"], "card-1", "approve")))
        worker.join(5)
        self.assertEqual((self.sent.count("send"), self.sent.count("press")), (1, 0))

    def test_O12_old_panel_is_read_again(self):
        """O-12 패널을 읽는 동안 화면이 바뀌면(rev 증가) 옛 응답 대신 다시 읽은 최신 패널을 돌려준다"""
        _, controller, sid, vm = self.opened("ok")
        replies = [{"panel": {"kind": "records", "items": ["옛"]}, "rev": 0, "generation": 1},
                   {"panel": {"kind": "records", "items": ["새"]}, "rev": 1, "generation": 1}]
        original = controller.client.call

        def call(op, args=None, timeout=5):
            if op != "panel":
                return original(op, args, timeout)
            if len(replies) == 2:                                   # 첫 읽기 도중 승인이 끝난 상황
                controller.press(sid, vm["token"], "card-1", "approve")
            return {"ok": True, "result": replies.pop(0)}
        controller.client.call = call
        self.assertEqual(controller.panel(sid, "records")["items"], ["새"])


class O_Close(FakeBackendCase):
    def test_O14_close_notice_keeps_unconfirmed_lock(self):
        """O-14 연결이 잠깐 끊겨 '닫힘'을 알린 뒤에도 결과 미확인 잠금은 남아 새 변경을 보내지 않는다"""
        _, controller, sid, vm = self.opened("slow", 0.3)
        controller.press(sid, vm["token"], "card-1", "approve")
        controller.close_session(sid)
        out = controller.press(sid, vm["token"], "card-1", "approve")
        self.assertIn("결과 미확인", all_text(out))
        self.assertEqual(self.sent.count("press"), 1)

    def test_O15_closed_screens_are_not_kept_forever(self):
        """O-15 닫힌 화면의 기억은 상한까지만 남긴다(새로고침을 반복해도 계속 쌓이지 않음)"""
        _, controller, sid, vm = self.opened("ok")
        for i in range(100):
            other = f"{i:032x}"
            controller._remember({**vm, "session_id": other})
            controller.close_session(other)
        self.assertLessEqual(len(controller.screens), 33)
        self.assertIn(sid, controller.screens)                      # 닫히지 않은 화면은 남긴다


# %% Q층: 패널 경쟁 (실제 Gradio 서버의 큐를 거친다)
# 핵심 요약: 시험용 브라우저가 실제 화면과 같은 규칙으로 이벤트를 보내고(once·always_last·multiple, 이어지는 이벤트 포함)
#            응답을 도착한 순서대로 반영한다. 마지막에 남은 패널이 마지막 동작·최신 데이터와 같아야 한다.
#            (실제 브라우저 확인은 따로 한다. 이 시험은 서버 쪽 처리 순서를 자동으로 되풀이해 확인하는 용도)
class PanelBrowser:
    def __init__(self, demo, url: str):
        self.config, self.api = demo.config, url.rstrip("/") + "/gradio_api"
        self.hash = uuid.uuid4().hex
        parts = self.config["components"]
        self.states = {c["id"] for c in parts if c["type"] == "state"}
        self.values = {c["id"]: c["props"].get("value") for c in parts}
        self.visible = {c["id"]: c["props"].get("visible", True) for c in parts}
        self.enabled = {c["id"]: c["props"].get("interactive") is not False for c in parts}
        self.ids = {c["props"].get("elem_id"): c["id"] for c in parts if c["props"].get("elem_id")}
        self.deps = {d["id"]: d for d in self.config["dependencies"]}
        self.waiting: dict[str, dict] = {}                # 큐 event_id → 이벤트 설정
        self.pending: dict[int, int] = {}
        self.again: set[int] = set()                      # always_last로 미룬 이벤트
        self.errors: list[Any] = []
        self.lock = threading.RLock()
        self.reader: threading.Thread | None = None

    # 1. 이벤트 보내기: 컴포넌트 값은 누른 시점 값, State는 서버가 처리 시점에 읽는다.
    def fire(self, elem_id: str | None, event: str, event_data: Any = None) -> None:
        target = self.ids[elem_id] if elem_id else None
        for dep in self.deps.values():
            if any(e == event and (target is None or t == target) for t, e in dep["targets"]):
                self._trigger(dep, event_data)

    def _trigger(self, dep: dict, event_data: Any = None) -> None:
        with self.lock:
            if self.pending.get(dep["id"]) and dep["trigger_mode"] != "multiple":
                if dep["trigger_mode"] == "always_last":
                    self.again.add(dep["id"])
                return
            self.pending[dep["id"]] = self.pending.get(dep["id"], 0) + 1
            body = {"data": [None if i in self.states else self.values.get(i) for i in dep["inputs"]],
                    "event_data": event_data, "fn_index": dep["id"], "session_hash": self.hash, "trigger_id": None}
            if not dep["backend_fn"]:
                self._finish(dep, None)
            elif dep["queue"]:
                reply = httpx.post(self.api + "/queue/join", json=body, timeout=30)
                reply.raise_for_status()
                self.waiting[reply.json()["event_id"]] = dep
                if self.reader is None:
                    self.reader = threading.Thread(target=self._read, daemon=True)
                    self.reader.start()
            else:
                threading.Thread(target=self._direct, args=(dep, body), daemon=True).start()

    def _direct(self, dep: dict, body: dict) -> None:
        reply = httpx.post(self.api + "/run/predict", json=body, timeout=30)
        with self.lock:
            if reply.status_code != 200:
                self.errors.append(reply.text)
            self._finish(dep, reply.json().get("data") if reply.status_code == 200 else None)

    # 2. 응답 받기: 도착한 순서대로 화면 값에 반영한다.
    def _read(self) -> None:
        while True:
            with self.lock:
                if not self.waiting:
                    self.reader = None
                    return
            try:
                with httpx.stream("GET", self.api + "/queue/data", params={"session_hash": self.hash}, timeout=30) as r:
                    for line in r.iter_lines():
                        msg = json.loads(line[5:]) if line.startswith("data:") else {}
                        if msg.get("msg") != "process_completed":
                            continue
                        with self.lock:
                            dep = self.waiting.pop(msg["event_id"])
                            if not msg.get("success"):
                                self.errors.append(msg.get("output"))
                            self._finish(dep, (msg.get("output") or {}).get("data") if msg.get("success") else None)
            except httpx.HTTPError:
                time.sleep(0.05)

    def _finish(self, dep: dict, data: list | None) -> None:
        for comp, value in zip(dep["outputs"], data or []):
            if isinstance(value, dict) and value.get("__type__") == "update":
                if "value" in value:
                    self.values[comp] = value["value"]
                self.visible[comp] = value.get("visible", self.visible.get(comp))
                self.enabled[comp] = value.get("interactive", self.enabled.get(comp)) is not False
            elif comp not in self.states:
                self.values[comp] = value
        self.pending[dep["id"]] -= 1
        for following in self.deps.values():
            if following["trigger_after"] == dep["id"]:
                self._trigger(following)
        if dep["id"] in self.again:
            self.again.discard(dep["id"])
            self._trigger(dep)

    # 3. 확인용
    def settle(self, timeout: float = 15.0) -> None:
        """이어지는 이벤트까지 모두 끝날 때까지 기다린다."""
        end, quiet = time.monotonic() + timeout, 0
        while time.monotonic() < end:
            with self.lock:
                quiet = 0 if any(self.pending.values()) or self.again else quiet + 1
            if quiet >= 5:
                return
            time.sleep(0.05)
        raise AssertionError("이벤트가 제한 시간 안에 끝나지 않았어요")

    @property
    def panel_open(self) -> bool:
        return bool(self.visible[self.ids["sm-panel"]])

    @property
    def panel_text(self) -> str:
        return str(self.values[self.ids["sm-panel-body"]])

    def pick_day(self, day: str) -> None:
        self.values[self.ids["sm-sched-day"]] = day
        self.fire("sm-sched-day", "input")


class SlowPanelController(ui_preview.PreviewController):
    """패널 응답을 원하는 만큼 늦추는 가짜 컨트롤러. 데이터는 '읽기 시작한 시점'의 값을 돌려준다."""

    def __init__(self):
        self.rev, self.generation, self.data = 1, 1, "옛 데이터"
        self.delay: dict[Any, float] = {}
        self.press_delay = 0.0
        self.checked: dict[str, Any] = {}              # '처리 결과 확인' 응답에 덧붙일 값
        self.closed: list[str] = []                    # 닫힘을 알린 세션 (close_session 기록)

    def close_session(self, session):
        self.closed.append(session)

    def vm(self):
        return {"session_id": "s" * 32, "token": f"{self.rev:032x}", "rev": self.rev, "generation": self.generation,
                "status": {"level": "ok", "text": ""}, "messages": [], "notice": None, "card": None,
                "can_end_consultation": False, "busy": False, "input_text": None, "panel": None, "dev": None,
                "latest_evidence": None}

    def open_session(self, request=None):
        return "s" * 32, self.vm()

    def panel(self, session, kind, day=None, ref=None):
        rev, generation, data = self.rev, self.generation, self.data
        time.sleep(self.delay.get(day if kind == "schedule" else kind, 0))
        item = {"time": "", "title": data, "when": "", "items": data, "message": ""}
        return {"kind": kind, "status": "ok", "day": day, "day_label": f"{day} 화면", "items": [item],
                "docs": [{"title": data}], "rev": rev, "generation": generation}

    def press(self, session, token, action_id, decision):
        time.sleep(self.press_delay)
        self.rev, self.data = self.rev + 1, "새 데이터"
        return self.vm()

    def new_conversation(self, session, token):
        self.rev, self.generation = self.rev + 1, self.generation + 1
        return self.vm()

    def session_view(self, session):
        self.rev, self.data = self.rev + 1, "새 데이터"
        return {**self.vm(), **self.checked}


class Q_PanelRace(unittest.TestCase):
    def setUp(self):
        self.controller = SlowPanelController()
        self.demo = ui.build_ui(self.controller)
        _, self.url, _ = self.demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True, quiet=True,
                                          ssr_mode=False, inbrowser=False)
        self.addCleanup(self.demo.close)
        self.page = PanelBrowser(self.demo, self.url)
        self.page.fire(None, "load")
        self.page.settle()

    def finish(self):
        self.page.settle()
        self.assertEqual(self.page.errors, [])

    def open_schedule(self):
        self.page.values[self.page.ids["sm-sched-day"]] = "오늘"
        self.page.fire("sm-nav-schedule", "click")
        self.page.settle()
        self.assertIn("오늘 화면", self.page.panel_text)

    def test_Q01_fast_day_switch_last_click_wins(self):
        """Q-01 오늘·내일을 빠르게 바꿈(내일 응답만 느림): 선택 버튼과 일정 내용이 모두 마지막 선택과 같다"""
        self.controller.delay["내일"] = 0.8
        for days in (("내일", "오늘"), ("내일", "오늘", "내일"), ("내일", "오늘", "내일", "오늘")):
            with self.subTest(days=days):
                self.open_schedule()
                for day in days:
                    self.page.pick_day(day)
                    time.sleep(0.1)
                self.finish()
                self.assertEqual(self.page.values[self.page.ids["sm-sched-day"]], days[-1])
                self.assertIn(f"{days[-1]} 화면", self.page.panel_text)

    def test_Q01b_day_click_after_nav_click_wins(self):
        """Q-01b '내 일정'의 느린 응답이 나중에 누른 날짜 선택의 응답을 덮지 않는다"""
        self.open_schedule()
        self.controller.delay["오늘"] = 0.8
        self.page.fire("sm-nav-schedule", "click")
        time.sleep(0.2)
        self.page.pick_day("내일")
        self.finish()
        self.assertEqual(self.page.values[self.page.ids["sm-sched-day"]], "내일")
        self.assertIn("내일 화면", self.page.panel_text)

    def test_Q02_close_wins_over_late_panel(self):
        """Q-02 느린 패널을 열자마자 닫기·'대화하기': 늦은 응답이 와도 닫힌 채로 남는다"""
        for button in ("sm-panel-close", "sm-nav-chat"):
            with self.subTest(button=button):
                self.open_schedule()
                self.controller.delay["records"] = 0.8
                self.page.fire("sm-nav-records", "click")
                time.sleep(0.2)
                self.page.fire(button, "click")
                self.finish()
                self.assertFalse(self.page.panel_open)

    def test_Q02b_day_click_then_close(self):
        """Q-02b 날짜를 빠르게 두 번 바꾼 뒤 닫기: 미뤄 둔 날짜 응답이 닫힌 패널을 다시 열지 않는다"""
        self.open_schedule()
        self.controller.delay["내일"] = 0.8
        self.page.pick_day("내일")
        time.sleep(0.2)
        self.page.pick_day("오늘")
        self.page.fire("sm-panel-close", "click")
        self.finish()
        self.assertFalse(self.page.panel_open)

    def test_Q03_old_read_after_approval(self):
        """Q-03 승인 전에 시작한 느린 읽기가 승인 뒤에 도착해도 마지막 화면은 승인 뒤 데이터"""
        self.open_schedule()
        self.controller.delay["records"] = 0.8
        self.page.fire("sm-nav-records", "click")
        time.sleep(0.2)                                          # 옛 데이터를 읽기 시작
        self.controller.delay["records"] = 0
        self.page.fire("sm-approve", "click")
        self.finish()
        self.assertIn("새 데이터", self.page.panel_text)
        self.assertNotIn("옛 데이터", self.page.panel_text)

    def test_Q04_old_response_after_new_conversation(self):
        """Q-04 새 대화 전에 시작한 느린 근거 패널이 나중에 도착해도 새 대화에는 패널이 닫혀 있다"""
        self.controller.delay["evidence"] = 0.8
        self.page.fire("sm-evidence-latest", "click")
        time.sleep(0.2)
        self.page.fire("sm-nav-new", "click")
        self.finish()
        self.assertFalse(self.page.panel_open)

    def test_Q05_panel_opened_during_approval_is_refreshed(self):
        """Q-05 승인 처리 중에 연 패널도 승인이 끝나면 실제 결과로 다시 읽는다"""
        self.controller.press_delay = 0.8
        self.page.fire("sm-approve", "click")
        time.sleep(0.2)
        self.page.fire("sm-nav-records", "click")
        self.finish()
        self.assertIn("새 데이터", self.page.panel_text)

    def test_Q06_check_button_refreshes_open_panel(self):
        """Q-06 '처리 결과 확인'은 대화뿐 아니라 열려 있는 일정·기록 패널도 다시 읽는다"""
        for nav in ("sm-nav-schedule", "sm-nav-records"):
            with self.subTest(nav=nav):
                self.controller.data = "옛 데이터"
                self.page.fire(nav, "click")
                self.page.settle()
                self.assertIn("옛 데이터", self.page.panel_text)
                self.page.fire("sm-refresh", "click")
                self.finish()
                self.assertIn("새 데이터", self.page.panel_text)

    def test_Q08_busy_check_keeps_all_changes_locked(self):
        """Q-08 확인 결과가 '아직 처리 중'이면 변경 버튼이 모두 잠긴 채 확인 버튼이 남고, 끝나면 모두 풀린다"""
        buttons = ("sm-approve", "sm-reject", "sm-end", "sm-send", "sm-nav-new", "sm-reset-ask", "sm-reset-yes")
        for busy in (True, False):
            with self.subTest(busy=busy):
                self.controller.checked = {"busy": busy, "needs_refresh": busy, "token": "" if busy else "1" * 32}
                self.page.fire("sm-refresh", "click")
                self.finish()
                self.assertEqual({b: self.page.enabled[self.page.ids[b]] for b in buttons}, dict.fromkeys(buttons, not busy))
                self.assertEqual(bool(self.page.visible[self.page.ids["sm-refresh"]]), busy)
                self.assertEqual(self.page.values[self.page.ids["sm-token"]], "" if busy else "1" * 32)

    def test_Q09_reset_and_rejected_new_conversation(self):
        """Q-09 초기화가 받아들여지면 패널을 닫고, 새 대화가 거절되면(세대 그대로) 열린 패널을 닫지 않는다"""
        self.open_schedule()
        self.controller.reset_demo = self.controller.new_conversation
        self.page.fire("sm-reset-yes", "click")
        self.finish()
        self.assertFalse(self.page.panel_open)
        self.open_schedule()
        self.controller.new_conversation = lambda session, token: self.controller.vm()
        self.page.fire("sm-nav-new", "click")
        self.finish()
        self.assertTrue(self.page.panel_open)

    def test_Q10_closing_the_page_closes_the_session_soon(self):
        """Q-10 화면 연결(heartbeat)이 끊기면 1시간 뒤가 아니라 바로 그 화면의 세션만 닫힘을 알린다"""
        closed = self.controller.closed
        with httpx.stream("GET", f"{self.page.api}/heartbeat/{self.page.hash}", timeout=10) as stream:
            lines = stream.iter_lines()                              # 변수로 잡아 두어야 연결이 유지된다
            next(lines)
            time.sleep(0.5)
            self.assertEqual(closed, [])                             # 이어져 있는 동안은 닫힘이 아니다
        end = time.monotonic() + 5
        while not closed and time.monotonic() < end:
            time.sleep(0.1)
        self.assertEqual(closed, ["s" * 32])

    def test_Q07_check_is_not_blocked_by_other_change(self):
        """Q-07 다른 화면의 긴 변경 작업이 '처리 결과 확인'을 막지 않는다"""
        self.controller.press_delay = 1.5
        other = PanelBrowser(self.demo, self.url)
        other.fire("sm-approve", "click")
        time.sleep(0.2)
        started = time.monotonic()
        self.page.fire("sm-refresh", "click")
        self.page.settle()
        self.assertLess(time.monotonic() - started, 1.2)
        other.settle()


# %% X층: (8단계) 프로그램 종료
# 핵심 요약: 확인한 화면에서 일회용 확인값으로 확인했을 때만 종료를 한 번 요청한다. 주소·확인값이 하나라도 다르면 요청하지 않는다.
def stop_request(page: str = "a" * 10, host: str | None = "127.0.0.1:7860", origin: str | None = "http://127.0.0.1:7860"):
    headers = {key: value for key, value in (("host", host), ("origin", origin)) if value is not None}
    return types.SimpleNamespace(session_hash=page, headers=headers)


class X_StopGate(unittest.TestCase):
    def setUp(self):
        self.stops = []
        self.gate = ui.StopGate(lambda: self.stops.append(1), lambda: 7860)
        patcher = mock.patch.object(ui, "STOP_DELAY", 0.01)
        patcher.start()
        self.addCleanup(patcher.stop)

    def stopped(self, wait: float = 0.3) -> int:
        time.sleep(wait)
        return len(self.stops)

    def test_X01_button_only_with_launcher(self):
        """X-01 실행기가 없으면(app.py 직접 실행·미리보기) 종료 버튼과 확인 화면을 만들지 않는다"""
        names = {"sm-nav-stop", "sm-stop-box", "sm-stop-code", "sm-stop-yes", "sm-stop-no"}

        def ids(demo):
            return {getattr(b, "elem_id", None) for b in demo.blocks.values()}
        self.assertFalse(names & ids(ui.build_ui(SlowPanelController())))
        self.assertFalse(names & ids(ui.build_ui(ui_preview.PreviewController(), preview=True, preview_states=ui_preview.PREVIEW_STATES)))
        self.assertLessEqual(names, ids(ui.build_ui(SlowPanelController(), on_stop=lambda: None)))

    def test_X02_opening_or_cancelling_never_stops(self):
        """X-02 확인 화면을 열거나 취소하는 것만으로는 종료하지 않고, 취소한 확인값은 다시 쓸 수 없다"""
        code = self.gate.open(stop_request())
        self.assertRegex(code, r"^[0-9a-f]{32}$")
        self.gate.cancel("a" * 10)
        self.assertFalse(self.gate.confirm(stop_request(), code))
        self.assertNotEqual(self.gate.open(stop_request()), code)
        self.assertEqual(self.stopped(), 0)

    def test_X03_same_code_stops_only_once(self):
        """X-03 같은 확인값을 동시에 10번 써도 종료 요청은 한 번이고, 그 뒤에는 새 확인값을 주지 않는다"""
        code, other = self.gate.open(stop_request()), self.gate.open(stop_request("b" * 10))
        barrier, results = threading.Barrier(10), []

        def press():
            barrier.wait(5)
            results.append(self.gate.confirm(stop_request(), code))
        threads = [threading.Thread(target=press) for _ in range(10)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual((results.count(True), len(results), self.stopped()), (1, 10, 1))
        self.assertFalse(self.gate.confirm(stop_request("b" * 10), other))
        self.assertIsNone(self.gate.open(stop_request("c" * 10)))
        self.assertEqual(self.stopped(), 1)

    def test_X04_wrong_codes_never_stop(self):
        """X-04 틀린·빈·한글·문자열이 아닌 값, 다른 화면의 값, 만료된 값으로는 종료하지 않는다. 한 번 틀리면 그 확인값도 버린다"""
        for wrong in ("", "0" * 32, "확인", None, 1, ["x"]):
            with self.subTest(wrong=wrong):
                code = self.gate.open(stop_request())
                self.assertFalse(self.gate.confirm(stop_request(), wrong))
                if isinstance(wrong, str):
                    self.assertFalse(self.gate.confirm(stop_request(), code))
        mine, other = self.gate.open(stop_request()), self.gate.open(stop_request("b" * 10))
        self.assertFalse(self.gate.confirm(stop_request("b" * 10), mine))
        self.assertFalse(self.gate.confirm(stop_request("c" * 10), other))
        self.assertIsNone(self.gate.open(stop_request("")))
        self.assertFalse(self.gate.confirm(stop_request(""), ""))
        with mock.patch.object(ui, "STOP_CODE_SECONDS", -1.0):
            expired = self.gate.open(stop_request("d" * 10))
        self.assertFalse(self.gate.confirm(stop_request("d" * 10), expired))
        self.assertEqual(self.stopped(), 0)

    def test_X05_only_this_page_address_is_trusted(self):
        """X-05 실제로 연 포트의 127.0.0.1·localhost 화면에서 보낸 요청만 믿는다. 주소가 다르면 확인값을 주지도, 쓰지도 않는다"""
        for host in ("127.0.0.1:7860", "localhost:7860"):
            self.assertTrue(self.gate.trusted(stop_request(host=host, origin=f"http://{host}")))
        good = "127.0.0.1:7860"
        bad = [("evil.example:7860", "http://evil.example:7860"), (good, "http://evil.example"), (good, "null"), (good, None),
               (good, "https://127.0.0.1:7860"), (good, "http://localhost:7860"), (None, "http://127.0.0.1:7860"),
               ("127.0.0.1:9999", "http://127.0.0.1:9999"), ("127.0.0.1", "http://127.0.0.1"),
               ("127.0.0.1:7860.evil.example", "http://127.0.0.1:7860.evil.example"), ("192.168.0.2:7860", "http://192.168.0.2:7860")]
        for host, origin in bad:
            with self.subTest(host=host, origin=origin):
                code = self.gate.open(stop_request())
                self.assertIsNone(self.gate.open(stop_request("b" * 10, host, origin)))
                self.assertFalse(self.gate.confirm(stop_request(host=host, origin=origin), code))
        unknown = ui.StopGate(lambda: self.stops.append(1), lambda: None)
        self.assertIsNone(unknown.open(stop_request(host="127.0.0.1:None", origin="http://127.0.0.1:None")))
        self.assertEqual(self.stopped(), 0)

    def test_X06_events_are_private_and_not_queued(self):
        """X-06 종료 이벤트는 비공개이고 대기열·변경 작업 줄을 거치지 않으며, 다른 작업이 종료 버튼을 잠그지 않는다"""
        demo = ui.build_ui(SlowPanelController(), on_stop=lambda: None)
        by_id = {b._id: getattr(b, "elem_id", None) for b in demo.blocks.values()}
        stop = [fn for fn in demo.fns.values() if any(by_id.get(t[0]) in ("sm-nav-stop", "sm-stop-yes", "sm-stop-no") for t in fn.targets)]
        self.assertEqual(len([fn for fn in stop if fn.fn]), 3)
        for fn in stop:
            self.assertEqual((fn.queue, fn.trigger_mode, fn.api_visibility), (False, "once", "private"))
        self.assertTrue(all(d["api_visibility"] == "private" for d in demo.config["dependencies"]))
        for fn in demo.fns.values():
            if fn.concurrency_id in ("sm-change", "sm-check", "sm-panel"):
                self.assertFalse([o for o in fn.outputs if str(by_id.get(o._id)).startswith(("sm-nav-stop", "sm-stop"))])

    def test_X07_text_explains_all_tabs_and_never_claims_done(self):
        """X-07 확인 화면은 모든 탭·대화·저장·최대 대기 시간을 안내하고, 종료를 시작한 화면은 완료했다고 말하지 않는다"""
        for words in ("모든 SafeMate 탭", "지금 대화는 다시 볼 수 없어요", "승인하지 않은 카드는 저장되지 않아요", "최대 120초", "확인하지 못할 수"):
            self.assertIn(words, ui.STOP_ASK)
        self.assertEqual(ui_client.SHUTDOWN_WAIT, 120.0)
        for words in ("종료했", "완료", "끝났"):
            self.assertNotIn(words, ui.STOP_STARTED)
        self.assertIn("상태 창", ui.STOP_STARTED)


class X_StopServer(unittest.TestCase):
    """실제 Gradio 서버에 HTTP로 요청해 확인한다 (127.0.0.1에서만 연다)."""

    def setUp(self):
        self.stops = []
        self.controller = SlowPanelController()
        self.demo = ui.build_ui(self.controller, on_stop=lambda: self.stops.append(time.monotonic()))
        _, url, _ = self.demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True, quiet=True,
                                     ssr_mode=False, inbrowser=False)
        self.addCleanup(self.demo.close)
        self.url = url.rstrip("/")
        self.ids = {getattr(b, "elem_id", None): b._id for b in self.demo.blocks.values()}

    def index(self, elem_id: str) -> int:
        return next(d["id"] for d in self.demo.config["dependencies"]
                    if d["backend_fn"] and [list(t) for t in d["targets"]] == [[self.ids[elem_id], "click"]])

    def click(self, elem_id: str, data: list | None = None, page: str = "page-a", **headers) -> str:
        body = {"data": data or [], "event_data": None, "fn_index": self.index(elem_id), "session_hash": page, "trigger_id": None}
        sent = {"Origin": self.url, **{key.title(): value for key, value in headers.items()}}
        reply = httpx.post(self.url + "/gradio_api/run/predict", json=body, timeout=10,
                           headers={key: value for key, value in sent.items() if value is not None})
        self.assertEqual(reply.status_code, 200, reply.text)
        return json.dumps(reply.json()["data"], ensure_ascii=False)

    def ask(self, page: str = "page-a", **headers) -> str:
        found = re.findall(r'"([0-9a-f]{32})"', self.click("sm-nav-stop", page=page, **headers))
        return found[0] if found else ""

    def test_X10_message_arrives_before_one_stop(self):
        """X-10 취소·다른 탭·다른 주소로는 종료하지 않는다. 확인하면 안내를 먼저 보낸 뒤 한 번만 종료를 요청한다"""
        code = self.ask()
        self.click("sm-stop-no")
        self.assertIn("종료하지 않았어요", self.click("sm-stop-yes", [code]))
        self.assertEqual(self.ask(origin="http://evil.example"), "")
        self.assertEqual(self.ask(host="evil.example:80", origin="http://evil.example:80"), "")
        code = self.ask()
        self.assertIn("종료하지 않았어요", self.click("sm-stop-yes", [code], page="page-b"))
        self.assertIn("종료하지 않았어요", self.click("sm-stop-yes", [code], origin="http://evil.example"))
        self.assertIn("종료하지 않았어요", self.click("sm-stop-yes", [code], origin="null"))
        time.sleep(ui.STOP_DELAY + 0.3)
        self.assertEqual(self.stops, [])
        answer = self.click("sm-stop-yes", [code])
        arrived = time.monotonic()
        self.assertIn("종료하고 있어요", answer)
        for _ in range(3):
            self.assertIn("종료하고 있어요", self.click("sm-stop-yes", [code]))
        self.assertIn("종료하고 있어요", self.click("sm-nav-stop", page="page-b"))
        time.sleep(ui.STOP_DELAY + 0.5)
        self.assertEqual(len(self.stops), 1)
        self.assertGreater(self.stops[0], arrived)

    def test_X11_works_while_changes_run_and_queue_is_full(self):
        """X-11 긴 변경 작업이 실행 중이고 대기열이 가득 차도 확인 화면과 종료가 바로 동작한다"""
        self.controller.press_delay = 8.0
        press = self.index("sm-approve")
        answers = [httpx.post(self.url + "/gradio_api/queue/join", timeout=10, json={
            "data": [None, "0" * 32, "1" * 32], "event_data": None, "fn_index": press, "session_hash": f"p{n}",
            "trigger_id": None}).status_code for n in range(22)]
        self.assertIn(503, answers)
        started = time.monotonic()
        self.assertIn("종료하고 있어요", self.click("sm-stop-yes", [self.ask()]))
        self.assertLess(time.monotonic() - started, 3)
        time.sleep(ui.STOP_DELAY + 0.5)
        self.assertEqual(len(self.stops), 1)


# P20용 시작 스크립트: 실제 ui_backend를 그대로 실행하되, 세션과 색인을 저장하는 위치만 시험용 폴더로 바꾼다.
# 통신 채널을 분리한 뒤(claim_stdout)에 바꿔야 불러오는 모듈의 출력이 통신에 섞이지 않는다.
ISOLATED_BACKEND = textwrap.dedent("""
    import os, sys
    from pathlib import Path
    root, folder = Path(os.environ["SM_TEST_ROOT"]), Path(os.environ["SM_TEST_FOLDER"])
    sys.path.insert(0, str(root))
    import ui_backend
    claim = ui_backend.claim_stdout
    def claim_then_isolate():
        stream = claim()
        import living_rag, safety_rag, ui_session
        ui_session.SESSIONS_DIR = folder / "ui_sessions"
        living_rag.CACHE_DIR = folder / "living_chroma"
        safety_rag.CACHE_DIR = folder / "chroma"
        return stream
    ui_backend.claim_stdout = claim_then_isolate
    raise SystemExit(ui_backend.main())
""")


@unittest.skipUnless(WITH_BACKEND, "--with-backend 를 붙이면 실제 ui_backend(.venv-xpu)와 왕복합니다. (임베딩 장치 확인에 시간이 걸림)")
class P_RealBackend(unittest.TestCase):
    def test_P20_real_backend_session_roundtrip(self):
        """P-20 실제 백엔드: 시작 → 세션 열기 → 빈 입력 안내 → 일정 패널(오늘) → 정상 종료
        세션과 색인은 임시 폴더에 둔다(B 색인은 복사본). 실제 .safemate 폴더에는 쓰지 않는다."""
        temp = tempfile.TemporaryDirectory(prefix="SafeMate 시험 ", ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        script = folder / "isolated_backend.py"
        script.write_text(ISOLATED_BACKEND, encoding="utf-8")
        ready_index = ROOT / ".safemate" / "living_chroma"
        if ready_index.is_dir():
            shutil.copytree(ready_index, folder / "living_chroma")
        client = ui_client.BackendClient(ROOT / ".venv-xpu" / "Scripts" / "python.exe", device="cpu",
                                         env=dict(os.environ, SM_TEST_ROOT=str(ROOT), SM_TEST_FOLDER=str(folder)))
        with mock.patch.object(ui_client, "BACKEND_SCRIPT", script):
            info = client.start()
        try:
            self.assertTrue((folder / "ui_sessions" / info["run_id"]).is_dir())      # 임시 폴더를 실제로 썼는지 확인
            controller = ui_client.BackendController(client)
            sid, vm = controller.open_session()
            self.assertEqual(len(sid), 32)
            empty = list(controller.send(sid, vm["token"], "   "))[-1]
            self.assertEqual(empty["notice"], "보낼 내용을 입력해 주세요.")
            panel = controller.panel(sid, "schedule", day="오늘")
            self.assertEqual(panel["day"], "오늘")
            self.assertIn(info["status"]["level"], ("ok", "partial"))
        finally:
            client.close()
        self.assertIsNotNone(client.proc.poll())


if __name__ == "__main__":
    unittest.main()
