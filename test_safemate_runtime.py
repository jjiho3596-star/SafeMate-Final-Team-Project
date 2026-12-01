"""SafeMate 8단계 실행 관리 테스트 (표준 라이브러리만, 실제 Ollama·Qwen·GPU 추론 없음)

핵심 요약
- E층: 장치 선택과 프로세스에만 주는 환경변수, 프록시가 있는 PC의 로컬 연결, A·B와 임베딩 설정 확인
- D층: 실제 Windows 프로세스로 포트 소유자 확인·포트 충돌·다른 프로세스 보호·종료·실행기 강제 종료를 확인한다.
       Ollama 대신 가짜 서버(아래 FAKE_OLLAMA)를 실행하고, 받은 요청을 모두 기록한다.
- M층: 기존 모델 재사용, 모델 없음·다른 폴더·식별값이 다른 경우. 다운로드 요청은 항상 0건이어야 한다.
- G층: G1~G4가 각각 실패한 경우와 측정할 수 없는 경우. GPU에 모두 올라가지 않으면 생성 요청은 0건이어야 한다.
- R층: 모델이 내려감·일부만 GPU에 있음·서버 종료 뒤의 재적재와 재확인. 한 번만 하고 CPU로 바꾸지 않는다.
실행: .venv-ui\\Scripts\\python.exe test_safemate_runtime.py -v   (.venv-xpu의 python으로도 실행 가능)
"""

# %% 공통 라이브러리와 가짜 Ollama
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import safemate_runtime as rt

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"

# 실제 Ollama와 같은 주소·응답·로그 줄을 흉내 낸다. 동작은 state.json으로 바꾸고, 받은 요청은 requests.log에 남긴다.
FAKE_OLLAMA = textwrap.dedent("""
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path
    FOLDER = Path(sys.argv[1])
    loaded = {"on": False}
    def state():
        return json.loads((FOLDER / "state.json").read_text(encoding="utf-8"))
    def say(text):
        print(text, flush=True)
    def load():
        s = state()
        if not loaded["on"]:
            loaded["on"] = True
            for pair in s["layers"]:
                say(f"load_tensors: offloaded {pair} layers to GPU")
            say("load_tensors:   CPU_Mapped model buffer size =   243.43 MiB")
            for name in s["buffers"]:
                say(f"load_tensors:      {name} model buffer size =  1834.82 MiB")
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        def log_message(self, *args):
            pass
        def reply(self, data, status=200):
            raw = json.dumps(data).encode()
            self.send_response(status); self.send_header("Content-Length", str(len(raw))); self.end_headers()
            self.wfile.write(raw)
        def note(self, body):
            with (FOLDER / "requests.log").open("a", encoding="utf-8") as f:
                f.write(json.dumps([self.path, body]) + "\\n")
        def do_GET(self):
            self.note(None)
            s = state()
            if self.path == "/api/version":
                return self.reply({"version": "0.0-fake"})
            if self.path == "/api/tags":
                return self.reply({"models": s["tags"]})
            if self.path == "/api/ps":
                if s.get("evicted"):
                    loaded["on"] = False
                models = [{"name": "qwen2.5:3b", "size": 1000, "size_vram": s["vram"], "context_length": s["context"]}]
                return self.reply({"models": models if loaded["on"] else []})
            self.reply({}, 404)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.note(body)
            s = state()
            if self.path == "/api/generate" and body.get("keep_alive") == 0:
                loaded["on"] = False
                return self.reply({"done": True})
            if self.path == "/api/generate":
                if s.get("load_error"):
                    return self.reply({"error": "x"}, 500)
                load()
                return self.reply({"done": True})
            if self.path == "/api/chat":
                load()
                self.send_response(200); self.end_headers()
                for word in ("a", "b", "c"):
                    self.wfile.write((json.dumps({"message": {"content": word}, "done": False}) + "\\n").encode())
                self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\\n").encode())
                return
            self.reply({}, 404)
    host, _, port = os.environ["OLLAMA_HOST"].partition(":")
    if host != "127.0.0.1":        # 외부 주소를 열면 Windows 방화벽 규칙이 바뀔 수 있으므로 열기 전에 끝낸다
        sys.exit("local only")
    for line in state()["startup"]:
        say(line)
    ThreadingHTTPServer.allow_reuse_address = False
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    (FOLDER / "env.json").write_text(json.dumps(dict(os.environ)), encoding="utf-8")
    server.serve_forever()
""")


def compute_line(library: str, description: str) -> str:
    return f'time=x level=INFO source=types.go:32 msg="inference compute" id=0 library={library} compute=0.0 description="{description}" type=iGPU'


ARC = compute_line("Vulkan", "Intel(R) Arc(TM) 140T GPU (16GB)")
GOOD = {"startup": [ARC], "layers": ["37/37"], "buffers": ["Vulkan0"], "vram": 1000, "context": rt.NUM_CTX,
        "tags": [{"name": "qwen2.5:3b", "digest": rt.MODEL_DIGEST}]}
USED = {"ok": True, "reason": ""}


class FakeCase(unittest.TestCase):
    """가짜 Ollama를 실제 프로세스로 실행하는 공통 준비"""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SafeMate 시험 ", ignore_cleanup_errors=True)   # 한글과 공백이 있는 경로
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.script = self.folder / "fake_ollama.py"
        self.script.write_text(FAKE_OLLAMA, encoding="utf-8")
        self.set()

    def set(self, **changes):
        """가짜 서버 동작을 바꾼다. 서버가 읽는 도중의 빈 파일을 보지 않도록 한 번에 교체한다."""
        temporary = self.folder / "state.tmp"
        temporary.write_text(json.dumps({**GOOD, **changes}), encoding="utf-8")
        for _ in range(50):
            try:
                os.replace(temporary, self.folder / "state.json")
                return
            except PermissionError:
                time.sleep(0.02)
        self.fail("state.json을 바꾸지 못함")

    def server(self, profile: str = "intel_arc", **changes) -> rt.DedicatedOllama:
        self.set(**changes)
        server = rt.DedicatedOllama(sys.executable, profile, log_dir=self.folder / "logs",
                                    command=[sys.executable, str(self.script), str(self.folder)])
        self.addCleanup(server.stop)
        return server

    def started(self, profile: str = "intel_arc", **changes) -> rt.DedicatedOllama:
        server = self.server(profile, **changes)
        server.start(wait=30)
        return server

    def requests(self) -> list[list]:
        path = self.folder / "requests.log"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def count(self, path: str) -> int:
        return sum(1 for item in self.requests() if item[0] == path)

    def foreign(self) -> tuple[subprocess.Popen, int]:
        """SafeMate가 시작하지 않은 다른 서버 (이미 켜져 있는 Ollama 역할)
        시험용 Job에서 시작하고 그 Job만 닫는다. 포트나 pid로 프로세스를 찾아 끝내지 않으므로, 같은 포트를 다시 쓰는
        다른 프로그램을 끝낼 수 없다."""
        port, job = rt.free_port(), rt.Job()
        self.addCleanup(job.close)                 # 아래에서 시작하지 못해도 Job을 닫는다 (두 번 닫아도 된다)
        proc = rt.start_in_job(job, [sys.executable, str(self.script), str(self.folder)], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{port}"))

        def stop():
            left = job.close()
            proc.wait(10)
            self.assertEqual(left, set())
        self.addCleanup(stop)
        self.assertTrue(self.wait_for(lambda: self.responds(port)))
        return proc, port

    @staticmethod
    def responds(port: int) -> bool:
        try:
            return bool(rt.api(port, "/api/version", timeout=2))
        except (OSError, ValueError):
            return False

    @staticmethod
    def wait_for(test, seconds: float = 20.0) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if test():
                return True
            time.sleep(0.1)
        return bool(test())


def running(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace", check=False)
    return str(pid) in out.stdout.split()


def identify(pids) -> dict[int, int | None]:
    """{pid: 시작 시각 값}. 끝난 pid를 다른 프로그램이 다시 쓴 경우를 구분하는 데 쓴다."""
    return {int(pid): rt.process_started(int(pid)) for pid in pids}


def still_running(identity: dict[int, int | None]) -> list[str]:
    """아직 실행 중인 같은 프로세스의 'pid 이름'. 시작 시각을 읽지 못했던 프로세스는 pid만으로 엄격하게 확인한다."""
    left = [pid for pid, started in identity.items()
            if (running(pid) if started is None else rt.process_started(pid) == started)]
    rows = []
    for pid in left:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True,
                             errors="replace", check=False).stdout.strip()
        rows.append(f"{pid} {out.split(',')[0]}")
    return rows


# %% E층: 장치 선택·환경변수·설정 확인
class E_Settings(unittest.TestCase):
    def test_E01_profile_never_picks_cpu(self):
        """E-01 NVIDIA → Intel Arc 순서로 고르고, 둘 다 없으면 CPU가 아니라 None"""
        cases = [(["Intel(R) Arc(TM) 140T GPU (16GB)"], "intel_arc"), (["NVIDIA GeForce RTX 4060"], "nvidia"),
                 (["Intel(R) Arc(TM) Graphics", "NVIDIA RTX A2000"], "nvidia"), (["Intel(R) UHD Graphics"], None),
                 (["AMD Radeon RX 7800"], None), ([], None)]
        for names, wanted in cases:
            with self.subTest(names=names):
                self.assertEqual(rt.pick_profile(names), wanted)

    def test_E02_ollama_env_replaces_inherited_settings(self):
        """E-02 상속된 Ollama 설정은 모델 폴더만 남기고, GPU 배정 변수는 그대로 둔다. 원래 환경은 바꾸지 않는다"""
        base = {"OLLAMA_HOST": "0.0.0.0:11434", "OLLAMA_VULKAN": "0", "OLLAMA_LLM_LIBRARY": "cpu", "Ollama_Debug_Log_Requests": "1",
                "LLAMA_ARG_N_GPU_LAYERS": "0", "OLLAMA_MODELS": "D:\\모델 폴더", "CUDA_VISIBLE_DEVICES": "1", "PATH": "x"}
        before = dict(base)
        env = rt.ollama_env("nvidia", 5000, base=base)
        self.assertEqual(base, before)
        for gone in ("OLLAMA_VULKAN", "OLLAMA_LLM_LIBRARY", "Ollama_Debug_Log_Requests", "LLAMA_ARG_N_GPU_LAYERS", "OLLAMA_IGPU_ENABLE"):
            self.assertNotIn(gone, env)
        self.assertEqual((env["OLLAMA_HOST"], env["OLLAMA_MODELS"], env["CUDA_VISIBLE_DEVICES"], env["PATH"]),
                         ("127.0.0.1:5000", "D:\\모델 폴더", "1", "x"))
        self.assertEqual((env["OLLAMA_KEEP_ALIVE"], env["OLLAMA_NOPRUNE"], env["OLLAMA_NO_CLOUD"]), ("-1", "1", "1"))
        self.assertEqual(rt.ollama_env("nvidia", 5000, "E:\\고른 폴더", base)["OLLAMA_MODELS"], "E:\\고른 폴더")

    def test_E03_gpu_options_depend_on_profile(self):
        """E-03 내장 GPU 설정은 Intel Arc에만, GPU 끄기는 직접 고른 CPU에만 적용하고 모르는 프로필은 거부한다"""
        arc, cpu = rt.ollama_env("intel_arc", 1, base={}), rt.ollama_env("cpu", 1, base={})
        self.assertEqual(arc["OLLAMA_IGPU_ENABLE"], "1")
        self.assertNotIn("OLLAMA_VULKAN", arc)
        self.assertEqual((cpu["CUDA_VISIBLE_DEVICES"], cpu["OLLAMA_VULKAN"]), ("-1", "0"))
        self.assertNotIn("OLLAMA_IGPU_ENABLE", cpu)
        for bad in ("auto", "", "xpu"):
            with self.assertRaises(ValueError):
                rt.ollama_env(bad, 1, base={})

    def test_E04_backend_env_gives_a_and_b_the_same_target(self):
        """E-04 B만 다른 모델을 쓰게 하는 변수를 빼고 같은 주소·모델·문맥 길이를 준다. 프록시가 없으면 관련 변수를 만들지 않는다"""
        server = mock.Mock(url="http://127.0.0.1:5001", port=5001)
        base = {"B_OLLAMA_MODEL": "other:1b", "ollama_model": "x", "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "KEEP": "1"}
        env = rt.backend_env(server, base, proxies={}, bypassed=False)
        self.assertEqual({key: env.get(key) for key in ("OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "KEEP", "HF_HUB_OFFLINE")},
                         {"OLLAMA_BASE_URL": "http://127.0.0.1:5001", "OLLAMA_MODEL": "qwen2.5:3b", "OLLAMA_NUM_CTX": "8192",
                          "KEEP": "1", "HF_HUB_OFFLINE": "1"})
        self.assertFalse({"B_OLLAMA_MODEL", "ollama_model", "NO_PROXY", "HTTP_PROXY", "HTTPS_PROXY"} & set(env))
        self.assertEqual(base["B_OLLAMA_MODEL"], "other:1b")

    def test_E05_proxy_is_kept_for_weather_and_skipped_for_local(self):
        """E-05 로컬 요청이 프록시를 거칠 때만 127.0.0.1을 빼고, 날씨용 프록시 주소와 기존 예외는 유지한다"""
        server = mock.Mock(url="http://127.0.0.1:5001", port=5001)
        found = {"http": "http://proxy.test:80", "https": "http://proxy.test:81", "no": "intra.test"}
        env = rt.backend_env(server, {"no_proxy": "intra.test"}, proxies=found, bypassed=False)
        self.assertEqual((env["HTTP_PROXY"], env["HTTPS_PROXY"], env["NO_PROXY"]),
                         ("http://proxy.test:80", "http://proxy.test:81", "intra.test,127.0.0.1,localhost"))
        self.assertNotIn("no_proxy", env)
        already = rt.backend_env(server, {}, proxies=found, bypassed=True)
        self.assertNotIn("NO_PROXY", already)

    def test_E06_embedding_must_be_really_computed_on_gpu(self):
        """E-06 G5: 요청·선택·실제 계산 장치가 모두 같고 384차원일 때만 통과. CPU로 바뀌었거나 값이 없으면 실패"""
        details = {key: "xpu:0" for key in ("weights", "token_input", "token_output", "embedding")} | {"dimensions": 384}
        good = {"requested": "xpu", "selected": "xpu", "details": details}
        self.assertTrue(rt.judge_embedding(good, "intel_arc")["ok"])
        for bad in (None, {}, {**good, "requested": "auto"}, {**good, "selected": "cpu"},
                    {**good, "details": {**details, "embedding": "cpu"}}, {**good, "details": {**details, "dimensions": 768}},
                    {**good, "details": None}):
            with self.subTest(bad=bad):
                self.assertFalse(rt.judge_embedding(bad, "intel_arc")["ok"])
        self.assertFalse(rt.judge_embedding(good, "nvidia")["ok"])

    def test_E07_targets_must_match_for_a_and_b(self):
        """E-07 A와 B의 주소·모델·문맥 길이 중 하나라도 다르거나 없으면 실패"""
        server = mock.Mock(url="http://127.0.0.1:5001")
        good = {"url": "http://127.0.0.1:5001", "model": rt.MODEL, "num_ctx": rt.NUM_CTX}
        self.assertTrue(rt.judge_targets({"a": good, "b": dict(good)}, server)["ok"])
        for key, value in (("url", "http://127.0.0.1:11434"), ("model", "other:1b"), ("num_ctx", 4096)):
            with self.subTest(key=key):
                self.assertFalse(rt.judge_targets({"a": good, "b": {**good, key: value}}, server)["ok"])
                self.assertFalse(rt.judge_targets({"a": {**good, key: value}, "b": good}, server)["ok"])
        for bad in (None, {}, {"a": good, "b": None}):
            self.assertFalse(rt.judge_targets(bad, server)["ok"])

    def test_E08_settings_file_is_optional_and_checked(self):
        """E-08 실행 설정 파일이 없거나 깨졌거나 형식이 다르면 기본값을 쓴다"""
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "settings.json"
            self.assertEqual(rt.load_settings(path), {})
            for text in ("{깨짐", "[]", '{"models_dir": 3, "other": "x"}'):
                path.write_text(text, encoding="utf-8")
                self.assertEqual(rt.load_settings(path), {})
            path.write_text(json.dumps({"models_dir": "D:\\모델 폴더"}), encoding="utf-8")
            self.assertEqual(rt.load_settings(path), {"models_dir": "D:\\모델 폴더"})

    def test_E09_existing_ollama_is_used_first(self):
        """E-09 저장한 위치 → PATH → 기본 설치 위치 → SafeMate가 받은 위치 순서로 이미 설치된 Ollama를 쓴다"""
        with tempfile.TemporaryDirectory(prefix="SafeMate 시험 ") as name:
            folder = Path(name)
            paths = {key: folder / key / "ollama.exe" for key in ("saved", "path")}
            paths["default"] = folder / "local" / "Programs" / "Ollama" / "ollama.exe"
            paths["own"] = folder / "runtime" / "ollama" / "ollama.exe"
            for path in paths.values():
                path.parent.mkdir(parents=True)
                path.write_bytes(b"")
            env = {"LOCALAPPDATA": str(folder / "local"), "PATH": "x"}
            with mock.patch.object(rt, "RUNTIME_DIR", folder / "runtime"), \
                    mock.patch.object(rt.shutil, "which", side_effect=lambda *a, **k: str(paths["path"])
                                      if paths["path"].exists() else None):
                for key in ("saved", "path", "default", "own"):
                    self.assertEqual(rt.find_ollama({"ollama_exe": str(paths["saved"])}, env), paths[key])
                    paths[key].unlink()
                self.assertIsNone(rt.find_ollama({"ollama_exe": str(paths["saved"])}, env))

    def test_E10_import_has_no_side_effect(self):
        """E-10 import만으로 파일·프로세스·환경변수가 바뀌지 않는다"""
        code = ("import os, subprocess, sys\nbefore = dict(os.environ)\n"
                "def stop(*a, **k): raise AssertionError('process')\nsubprocess.Popen = stop\n"
                "import safemate_runtime as rt\nassert dict(os.environ) == before\nprint(rt.ROOT.name)")
        with tempfile.TemporaryDirectory() as name:
            copy = Path(name) / "한글 폴더"
            copy.mkdir()
            (copy / "safemate_runtime.py").write_bytes((ROOT / "safemate_runtime.py").read_bytes())
            done = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], cwd=copy, capture_output=True, text=True,
                                  encoding="utf-8", env=dict(os.environ, PYTHONPATH=str(copy)), check=False)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, "한글 폴더"), done.stderr)
            self.assertEqual([path.name for path in copy.iterdir()], ["safemate_runtime.py"])


# %% D층: 전용 서버 프로세스
@unittest.skipUnless(WINDOWS, "Windows 전용")
class D_Dedicated(FakeCase):
    def test_D01_start_owns_local_port_and_stops_cleanly(self):
        """D-01 127.0.0.1에서만 열리고, 포트 주인이 직접 시작한 프로세스이며, 종료하면 프로세스와 포트가 남지 않는다"""
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "0.0.0.0:1", "OLLAMA_VULKAN": "0"}):
            outside = dict(os.environ)
            server = self.started()
            self.assertEqual(dict(os.environ), outside)
        pids = server.pids()
        self.assertIn(server.proc.pid, pids)
        self.assertEqual({host for host, port, _ in rt.listeners() if port == server.port}, {"127.0.0.1"})
        self.assertTrue(server.owns_port())
        self.assertEqual(server.version, "0.0-fake")
        self.assertTrue(self.wait_for((self.folder / "env.json").exists))
        child = json.loads((self.folder / "env.json").read_text(encoding="utf-8"))
        self.assertEqual((child["OLLAMA_HOST"], child["OLLAMA_IGPU_ENABLE"]), (f"127.0.0.1:{server.port}", "1"))
        self.assertNotIn("OLLAMA_VULKAN", child)
        port = server.port
        server.stop()
        self.assertFalse([pid for pid in pids if running(pid)])
        self.assertNotIn(port, {used for _, used, _ in rt.listeners()})
        server.stop()                                   # 두 번 불러도 문제없음

    def test_D02_other_server_is_only_read_and_survives(self):
        """D-02 이미 켜져 있는 다른 서버는 조회만 하고, 전용 서버를 시작·종료해도 그대로 남는다"""
        _, port = self.foreign()
        owners = {pid for _, used, pid in rt.listeners() if used == port}
        seen = rt.inspect_existing(port)
        self.assertEqual((seen["running"], seen["version"], seen["has_model"]), (True, "0.0-fake", True))
        self.assertFalse([item for item in self.requests() if item[1] is not None])      # POST 요청 0건
        server = self.started()
        self.assertFalse(owners & server.pids())
        self.assertNotEqual(server.port, port)
        server.stop()
        self.assertEqual({pid for _, used, pid in rt.listeners() if used == port}, owners)
        self.assertTrue(self.responds(port))
        self.assertFalse(rt.inspect_existing(rt.free_port())["running"])

    def test_D03_used_port_is_skipped(self):
        """D-03 고른 포트를 다른 프로그램이 쓰고 있으면 건드리지 않고 다음 포트로 시작한다"""
        _, taken = self.foreign()
        fresh = rt.free_port()
        server = self.server()
        with mock.patch.object(rt, "free_port", side_effect=[taken, fresh]):
            server.start(wait=30)
        self.assertEqual(server.port, fresh)
        self.assertTrue(self.responds(taken))

    def test_D04_foreign_answer_is_not_trusted(self):
        """D-04 시작하는 사이 다른 프로그램이 포트를 차지하고 응답해도 사용하지 않는다(최대 3번, 다른 서버는 그대로)"""
        _, taken = self.foreign()
        server = self.server()
        server.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        real, calls = rt.listeners, []

        def late():                                    # 시작하기 직전 확인에서만 빈 포트로 보이게 한다
            calls.append(1)
            rows = real()
            return [row for row in rows if row[1] != taken] if len(calls) % 2 else rows
        with mock.patch.object(rt, "free_port", return_value=taken), mock.patch.object(rt, "listeners", side_effect=late), \
                self.assertRaises(rt.RuntimeProblem) as caught:
            server.start(wait=10)
        self.assertEqual((caught.exception.code, len(calls)), ("SM-11", rt.START_TRIES * 2))
        self.assertEqual((server.pids(), server.alive), (set(), False))
        self.assertTrue(self.responds(taken))

    def test_D05_public_address_is_rejected(self):
        """D-05 127.0.0.1이 아닌 주소로 열렸다고 확인되면 사용하지 않고 종료한다
        (외부 주소를 실제로 열면 방화벽 규칙이 바뀔 수 있어, 포트 조회 결과만 흉내 낸다)"""
        server = self.server()
        real, pids = rt.listeners, set()
        for address in ("0.0.0.0", "::", "192.168.0.10"):
            def exposed(address=address):
                pids.update(server.pids())
                return [(address if port == server.port else host, port, pid) for host, port, pid in real()]
            with self.subTest(address=address), mock.patch.object(rt, "listeners", side_effect=exposed), \
                    mock.patch.object(server, "_spawn", wraps=server._spawn) as spawn, \
                    self.assertRaises(rt.RuntimeProblem) as caught:
                server.start(wait=20)
            self.assertEqual((caught.exception.code, spawn.call_count, server.alive), ("SM-11", rt.START_TRIES, False))
        self.assertTrue(pids)
        self.assertTrue(self.wait_for(lambda: not any(running(pid) for pid in pids)))

    def test_D13_stop_waits_for_every_process(self):
        """D-13 종료할 때 맨 위 프로세스뿐 아니라 Job 안의 모든 프로세스가 끝나기를 기다린다.
        끝나지 않은 것이 있으면 알리고, 그때는 새 서버를 시작하지 않는다"""
        # 1. 실제 종료: Job 안의 모든 pid를 기다리고, 돌아온 순간 남은 프로세스가 없다.
        server = self.started()
        pids, waited = server.pids(), []
        real = rt._wait_ended

        def spy(opened, wait):
            waited.append((set(opened), wait))
            return real(opened, wait)
        with mock.patch.object(rt, "_wait_ended", side_effect=spy):
            self.assertEqual(server.stop(), set())
        self.assertEqual(waited, [(pids, rt.STOP_WAIT)])
        self.assertGreater(len(pids), 1)
        self.assertFalse([pid for pid in pids if running(pid)])
        # 2. 늦게 끝나는 프로세스: 끝날 때까지 기다린다. 제한 시간을 넘으면 그 pid를 알린다.
        kernel, _ = rt._win()
        for seconds, wait, ended in ((1.0, 15.0, True), (30.0, 0.2, False)):
            with self.subTest(seconds=seconds):
                proc = subprocess.Popen([sys._base_executable, "-c", f"import time; time.sleep({seconds})"],
                                        creationflags=rt.hidden_window())
                handle = kernel.OpenProcess(rt.SYNCHRONIZE, False, proc.pid)
                try:
                    self.assertEqual(rt._wait_ended({proc.pid: handle}, wait), set() if ended else {proc.pid})
                    self.assertEqual(proc.poll() is not None, ended)
                finally:
                    kernel.CloseHandle(handle)
                    proc.kill()
                    proc.wait(10)
        # 3. 앞 서버가 끝나지 않았으면 새로 시작하지 않는다.
        with mock.patch.object(server, "stop", return_value={1}), mock.patch.object(server, "_spawn") as spawn, \
                self.assertRaises(rt.RuntimeProblem) as caught:
            server.start(wait=5)
        self.assertEqual((caught.exception.code, spawn.call_count), ("SM-14", 0))

    def test_D12_fake_server_never_opens_public_address(self):
        """D-12 시험용 서버는 127.0.0.1이 아닌 주소를 받으면 포트를 열기 전에 끝난다(방화벽 규칙 보호)"""
        self.assertNotIn("0.0.0.0", FAKE_OLLAMA)
        self.assertEqual(FAKE_OLLAMA.count("ThreadingHTTPServer(("), 1)
        self.assertLess(FAKE_OLLAMA.index('sys.exit("local only")'), FAKE_OLLAMA.index("ThreadingHTTPServer(("))
        # 포트를 여는 줄을 뺀 사본으로 실행해, 위 검사에서 실제로 끝나는지 확인한다(외부 주소는 열지 않음).
        guard = FAKE_OLLAMA[:FAKE_OLLAMA.index("server = ThreadingHTTPServer((")]
        for host in ("0.0.0.0", "", "localhost"):
            done = subprocess.run([sys.executable, "-c", guard, str(self.folder)], capture_output=True, text=True, check=False,
                                  env=dict(os.environ, OLLAMA_HOST=f"{host}:1"))
            self.assertIn("local only", done.stderr)

    def test_D06_early_exit_and_missing_program(self):
        """D-06 바로 끝나는 서버는 3번만 시도하고, 실행 파일이 없으면 오류 안내를 낸다. 남은 프로세스는 없다"""
        server = self.server()
        server.command = [sys.executable, "-c", "raise SystemExit(1)"]
        with mock.patch.object(server, "_spawn", wraps=server._spawn) as spawn, self.assertRaises(rt.RuntimeProblem):
            server.start(wait=20)
        self.assertEqual((spawn.call_count, server.pids()), (rt.START_TRIES, set()))
        server.command = [str(self.folder / "없는 파일.exe"), "serve"]
        with self.assertRaises(rt.RuntimeProblem) as caught:
            server.start(wait=5)
        self.assertEqual((caught.exception.code, server.job), ("SM-11", None))

    def test_D07_timeout_is_not_repeated(self):
        """D-07 응답하지 않는 서버는 제한 시간까지만 기다리고 종료한다"""
        server = self.server()
        server.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        with mock.patch.object(server, "_spawn", wraps=server._spawn) as spawn, self.assertRaises(rt.RuntimeProblem):
            server.start(wait=1)
        self.assertEqual((spawn.call_count, server.alive), (1, False))

    def test_D08_children_end_when_launcher_crashes(self):
        """D-08 실행기가 정리 없이 끝나면 전용 서버와 자식은 함께 끝나고, 다른 서버는 남는다"""
        _, other = self.foreign()
        code = textwrap.dedent("""
            import json, os, sys
            from pathlib import Path
            import safemate_runtime as rt
            folder = Path(sys.argv[1])
            server = rt.DedicatedOllama(sys.executable, "intel_arc", log_dir=folder / "logs",
                                        command=[sys.executable, str(folder / "fake_ollama.py"), str(folder)])
            server.start(wait=30)
            (folder / "child.json").write_text(json.dumps([server.port, sorted(server.pids())]))
            os._exit(5)
        """)
        done = subprocess.run([sys.executable, "-c", code, str(self.folder)], cwd=ROOT, check=False, timeout=60)
        self.assertEqual(done.returncode, 5)
        port, pids = json.loads((self.folder / "child.json").read_text())
        self.assertTrue(self.wait_for(lambda: not any(running(pid) for pid in pids)))
        self.assertNotIn(port, {used for _, used, _ in rt.listeners()})
        self.assertTrue(self.responds(other))

    def test_D09_registry_environment_is_unchanged(self):
        """D-09 전용 서버를 시작하고 종료해도 사용자·시스템 환경변수는 그대로다"""
        import winreg

        def snapshot():
            rows = {}
            for root, path in ((winreg.HKEY_CURRENT_USER, "Environment"),
                               (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
                with winreg.OpenKey(root, path) as key:
                    for index in range(winreg.QueryInfoKey(key)[1]):
                        name, value, kind = winreg.EnumValue(key, index)
                        rows[(path, name)] = (value, kind)
            return rows
        before = snapshot()
        self.started().stop()
        self.assertTrue(before)
        self.assertEqual(snapshot(), before)

    def test_D10_logs_keep_latest_five_only(self):
        """D-10 전용 서버 로그만 최근 5개를 남기고, 다른 파일은 지우지 않는다"""
        logs = self.folder / "logs"
        logs.mkdir()
        for day in range(1, 8):
            (logs / f"ollama_2020010{day}_000000_aaaaaa.log").write_text("old")
        for name in ("backend.log", "ollama_메모.log", "gpu_checks.jsonl"):
            (logs / name).write_text("keep")
        server = self.started()
        names = {path.name for path in logs.iterdir()}
        self.assertEqual(len([name for name in names if name.startswith("ollama_20")]), rt.KEEP_LOGS)
        self.assertIn(server.log_path.name, names)
        self.assertLessEqual({"backend.log", "ollama_메모.log", "gpu_checks.jsonl"}, names)

    def test_D11_local_request_does_not_use_proxy(self):
        """D-11 프록시가 설정된 PC에서 B와 같은 urlopen 요청이 전용 서버에 바로 연결된다(고치기 전 환경에서는 실패)"""
        server = self.started()
        dead = f"http://127.0.0.1:{rt.free_port()}"
        base = {key: value for key, value in os.environ.items() if not key.upper().endswith("_PROXY")}
        base.update(HTTP_PROXY=dead, HTTPS_PROXY=dead)
        code = "import sys, urllib.request as u; print(u.urlopen(sys.argv[1], timeout=5).status, u.getproxies().get('https'))"

        def ask(env):
            return subprocess.run([sys.executable, "-c", code, server.url + "/api/version"], env=env, capture_output=True,
                                  text=True, check=False, timeout=30)
        self.assertNotEqual(ask(base).returncode, 0)
        fixed = rt.backend_env(server, base, proxies={"http": dead, "https": dead}, bypassed=False)
        self.assertEqual(ask(fixed).stdout.split(), ["200", dead])


    def test_D14_process_tree_includes_real_python(self):
        """D-14 (8-2) 가상환경 python의 실제 자식까지 찾아 끝나기를 기다리기만 한다. 시작 시각으로 같은 프로세스인지 구분한다"""
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"], creationflags=rt.hidden_window())
        try:
            if sys.executable != sys._base_executable:
                self.assertTrue(self.wait_for(lambda: rt.descendants(proc.pid)))
            # Windows가 conhost.exe를 조금 늦게 시작할 수 있으므로, 자식 목록이 0.5초 동안 그대로일 때 비교한다.
            children, same_since = rt.descendants(proc.pid), time.monotonic()
            while time.monotonic() - same_since < 0.5:
                time.sleep(0.05)
                now = rt.descendants(proc.pid)
                if now != children:
                    children, same_since = now, time.monotonic()
            self.assertNotIn(proc.pid, children)
            started = rt.process_started(proc.pid)
            self.assertEqual(started, rt.process_started(proc.pid))
            self.assertNotEqual(started, rt.process_started(os.getpid()))
            self.assertEqual(rt.ProcessTree(proc.pid).wait(0), {proc.pid, *children})      # 기다리기만 하고 끝내지 않는다
            self.assertIsNone(proc.poll())
            self.assertEqual(rt.ProcessTree(proc.pid).wait(20), set())
            self.assertFalse([pid for pid in {proc.pid, *children} if running(pid)])
        finally:
            proc.kill()
            proc.wait(10)
        self.assertIsNone(rt.process_started(proc.pid))
        self.assertIsNone(rt.process_started(0xFFFFFFF0))

    def test_D15_abort_from_another_thread(self):
        """D-15 (8-2) 다른 스레드에서 취소하면 시작 대기가 바로 끝난다. 이미 정리한 서버를 취소해도 문제없고 다른 서버는 그대로다"""
        _, other = self.foreign()
        server = self.server()
        server.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        stopping = threading.Event()

        def cancel():
            while not stopping.is_set():
                server.abort()
                time.sleep(0.05)
        worker = threading.Thread(target=cancel)
        worker.start()
        begun = time.monotonic()
        try:
            with self.assertRaises(rt.RuntimeProblem):
                server.start(wait=30)
        finally:
            stopping.set()
            worker.join()
        self.assertLess(time.monotonic() - begun, 15)
        self.assertEqual((server.stop(), server.pids()), (set(), set()))
        server.abort()
        job = rt.Job()
        job.close()
        job.terminate()
        self.assertEqual((job.close(), job.pids()), (set(), set()))
        self.assertTrue(self.responds(other))

    def test_D16_each_log_kind_is_pruned_separately(self):
        """D-16 (8-2) 실행 로그는 종류별로 최근 5개만 남기고, 다른 종류의 로그는 지우지 않는다"""
        logs = self.folder / "logs"
        made = {kind: [rt.new_log(logs, kind) for _ in range(7)] for kind in ("ollama", "backend", "launcher")}
        for path in sum(made.values(), []):
            path.write_text("x", encoding="utf-8")
        rt.prune_logs(logs, "backend", keep=made["backend"][0])
        left = {kind: len(list(logs.glob(f"{kind}_*.log"))) for kind in made}
        self.assertEqual((left["ollama"], left["launcher"]), (7, 7))
        self.assertIn(left["backend"], (5, 6))
        self.assertTrue(made["backend"][0].exists())


# %% M층: 모델 확인 (다운로드 0건)
@unittest.skipUnless(WINDOWS, "Windows 전용")
class M_Model(FakeCase):
    def test_M01_existing_model_is_reused(self):
        """M-01 기존 모델의 이름과 식별값이 맞으면 그대로 쓴다"""
        server = self.started(tags=[{"name": "other:1b", "digest": "x"},
                                    {"name": "qwen2.5:3b", "digest": "sha256:" + rt.MODEL_DIGEST}])
        self.assertEqual(rt.check_model(server.port), {"name": "qwen2.5:3b", "digest": rt.MODEL_DIGEST})

    def test_M02_problems_never_download(self):
        """M-02 모델 없음·다른 폴더·다른 식별값을 구분하고, 어떤 경우에도 다운로드 요청을 보내지 않는다"""
        server = self.started()
        cases = [([], None, "SM-21"), ([], {"has_model": False}, "SM-21"), ([], {"has_model": True}, "SM-22"),
                 ([{"name": "qwen2.5:3b", "digest": "0" * 64}], None, "SM-23"),
                 ([{"name": "qwen2.5:3b"}], None, "SM-23"), ([{"name": "qwen2.5:3b-other", "digest": rt.MODEL_DIGEST}], None, "SM-21")]
        for tags, existing, code in cases:
            with self.subTest(tags=tags, existing=existing):
                self.set(tags=tags)
                with self.assertRaises(rt.RuntimeProblem) as caught:
                    rt.check_model(server.port, existing)
                self.assertEqual(caught.exception.code, code)
        self.assertEqual({item[0] for item in self.requests()}, {"/api/version", "/api/tags"})
        with self.assertRaises(rt.RuntimeProblem) as caught:
            rt.check_model(rt.free_port())
        self.assertEqual(caught.exception.code, "SM-20")


# %% G층: GPU 추론 확인
class G_Judge(unittest.TestCase):
    @staticmethod
    def rows(before, inside, found=1, engine="Compute"):
        made = [{"at": 10 + i, "engines": {engine: v} if v else {}, "memory": 5 * 1048576, "found": found} for i, v in enumerate(before)]
        return made + [{"at": 200 + i, "engines": {engine: v} if v else {}, "memory": 5 * 1048576, "found": found}
                       for i, v in enumerate(inside)]

    def test_G01_measurement_has_three_results(self):
        """G-01 사용 확인(True)·쟀지만 늘지 않음(False)·잴 수 없음(None)을 구분한다"""
        cases = [("정상", self.rows([0, 0], [90, 95, 99]), True), ("한 번도 안 씀", self.rows([0, 0], [0, 0, 0, 0]), False),
                 ("한 번만 튐", self.rows([0, 0], [0, 0, 0, 99]), False),
                 ("생성 전과 같음", self.rows([80, 80], [80, 80, 80]), False),
                 ("생성 중 표본 부족", self.rows([0, 0], [90, 90]), None), ("생성 전 표본 부족", self.rows([0], [90, 90, 90]), None),
                 ("프로세스가 안 보임", self.rows([0, 0], [0, 0, 0], found=0), None), ("표본 없음", [], None)]
        for name, rows, wanted in cases:
            with self.subTest(name):
                result = rt.judge_gpu(rows, 100, 300)
                self.assertIs(result["ok"], wanted)
                self.assertEqual(bool(result["reason"]), wanted is not True)
        outside = self.rows([0, 0], [0, 0, 0]) + [{"at": 999, "engines": {"Compute": 99}, "memory": 1, "found": 1}] * 5
        self.assertIs(rt.judge_gpu(outside, 100, 300)["ok"], False)          # 생성이 끝난 뒤의 값은 쓰지 않는다

    def test_G02_only_g4_may_be_unmeasured(self):
        """G-02 G4만 잴 수 없을 때 '미확인'. 하나라도 실패하거나 확인한 결과가 빠지면 '실패'"""
        ok, no, unknown = {"ok": True}, {"ok": False}, {"ok": None}
        self.assertEqual(rt.overall({"G1": ok, "G2": ok, "G3": ok, "G4": ok}), rt.VERIFIED)
        self.assertEqual(rt.overall({"G1": ok, "G2": ok, "G3": ok, "G4": unknown}), rt.UNCONFIRMED)
        for checks in ({}, {"G1": ok, "G2": ok, "G3": ok}, {"G1": ok, "G2": ok, "G3": ok, "G4": no},
                       {"G1": unknown, "G2": ok, "G3": ok, "G4": ok}, {"G1": ok, "G2": no, "G3": ok, "G4": unknown},
                       {"G1": ok, "G2": ok, "G3": unknown, "G4": unknown}):
            self.assertEqual(rt.overall(checks), rt.FAILED)
        self.assertEqual(len(set(rt.STATUS_TEXT.values())), 3)
        self.assertIn("미확인", rt.STATUS_TEXT[rt.UNCONFIRMED])

    def test_G03_log_facts_follow_real_log_lines(self):
        """G-03 시작할 때 고른 장치와 이번에 올린 장치를 따로 읽는다. CPU·다른 장치·기록 없음은 실패"""
        load = ("load_tensors: offloaded 37/37 layers to GPU\nload_tensors:   CPU_Mapped model buffer size =   243.43 MiB\n"
                "load_tensors:        {} model buffer size =  1834.83 MiB\n")
        cuda = compute_line("CUDA", "Tesla T4")
        cases = [(ARC, load.format("Vulkan0"), "intel_arc", True), (cuda, load.format("CUDA0"), "nvidia", True),
                 (cuda, load.format("Vulkan0"), "nvidia", False), (ARC, load.format("CPU"), "intel_arc", False),
                 (ARC, "", "intel_arc", False), ("", load.format("Vulkan0"), "intel_arc", False),
                 (compute_line("cpu", "cpu"), load.format("Vulkan0"), "intel_arc", False),
                 (compute_line("Vulkan", "AMD Radeon"), load.format("Vulkan0"), "intel_arc", False),
                 (cuda + "\n" + compute_line("Vulkan", "Intel(R) Arc(TM)"), load.format("CUDA0") + load.format("Vulkan1"), "nvidia", False)]
        for startup, loaded, profile, wanted in cases:
            with self.subTest(startup=startup[-40:], profile=profile, loaded=loaded[-45:]):
                self.assertIs(rt.judge_device(rt.log_facts(startup, loaded), profile)["ok"], wanted)

    def test_G04_memory_needs_all_bytes_and_same_context(self):
        """G-04 size_vram == size이고 문맥 길이가 같을 때만 통과. 잘못된 값은 GPU로 보지 않는다"""
        def ps(**changes):
            return {"models": [{"name": rt.MODEL, "size": 100, "size_vram": 100, "context_length": rt.NUM_CTX, **changes}]}
        self.assertTrue(rt.judge_memory(rt.placement(ps()))["ok"])
        for data, state in ((ps(size_vram=99), "partial"), (ps(size_vram=0), "cpu"), (ps(size_vram=True), "unknown"),
                            (ps(size_vram=101), "unknown"), (ps(size=None), "unknown"), ({"models": []}, "none"),
                            (ps(name="other:1b"), "none"), ({"models": ["x"]}, "unknown"), ([], "unknown")):
            with self.subTest(data=data):
                self.assertEqual(rt.placement(data)["state"], state)
                self.assertFalse(rt.judge_memory(rt.placement(data))["ok"])
        self.assertFalse(rt.judge_memory(rt.placement(ps(context_length=4096)))["ok"])

    def test_G05_pmon_without_numbers_is_unmeasured(self):
        """G-05 nvidia-smi에서 전용 서버의 sm 값만 읽고, 숫자가 한 번도 없으면 잴 수 없는 것으로 본다"""
        head = ["# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command", "# Idx           #    C/G      %      %"]
        used = head + ["    0       7777     C      -      -      -      -      -      -    ollama",
                       "    0       7777     C     93     40      -      -      -      -    ollama",
                       "    0       8888     C     99     40      -      -      -      -    other"]
        rows = rt.parse_pmon(enumerate(used), {7777})
        self.assertEqual([row["engines"]["sm"] for row in rows], [0, 93])
        self.assertEqual(rt.parse_pmon(enumerate(used[:3]), {7777}), [])
        self.assertEqual(rt.parse_pmon(enumerate(["not supported"]), {7777}), [])

    def test_G06_generation_result_uses_measured_sampler(self):
        """G-06 측정기가 없으면 None, 앞 측정기가 못 재면 다음 결과를 쓰고, 생성에 실패하면 False. 측정기는 항상 끝낸다"""
        class Sampler:
            def __init__(self, name, busy):
                self.name, self.error, self.stopped, self.busy = name, None, 0, busy

            @property
            def rows(self):
                now = time.time() * 1000
                if self.busy is None:
                    return []
                return ([{"at": now - 60000 + i, "engines": {}, "memory": 1, "found": 1} for i in range(2)]
                        + [{"at": mark, "engines": {"C": self.busy}, "memory": 1, "found": 1} for mark in self.marks])
            marks: list = []

            def finished(self):
                return False

            def stop(self):
                self.stopped += 1

        def generate(port):
            for _ in range(4):
                Sampler.marks.append(time.time() * 1000)
                time.sleep(0.01)
            return {"chunks": 3, "finished": True}

        def broken(port):
            raise ValueError("x")
        server = mock.Mock(port=1)
        for parts, wanted, source in (([], None, None), ([("a", 90)], True, "a"), ([("a", 0)], False, "a"),
                                      ([("a", None), ("b", 90)], True, "b"), ([("a", None)], None, "a")):
            with self.subTest(parts=parts):
                Sampler.marks = []
                made = [Sampler(*part) for part in parts]
                result = rt.measure_generation(server, samplers=lambda s: made, generate=generate, warmup=0.2)
                self.assertIs(result["ok"], wanted)
                self.assertEqual(result.get("source"), source)
                self.assertEqual([s.stopped for s in made], [1] * len(made))
        made = [Sampler("a", 90)]
        self.assertIs(rt.measure_generation(server, samplers=lambda s: made, generate=broken, warmup=0.2)["ok"], False)
        self.assertEqual(made[0].stopped, 1)


@unittest.skipUnless(WINDOWS, "Windows 전용")
class G_Verify(FakeCase):
    def verify(self, server, measured=USED):
        self.measured = 0

        def measure(target):
            self.measured += 1
            rt.generate_briefly(target.port, 0.1)
            return dict(measured)
        return rt.verify_llm(server, measure=measure)

    def test_G10_all_four_checks_are_verified(self):
        """G-10 G1~G4를 모두 만족하면 확인. 모델을 올릴 때와 생성할 때 같은 문맥 길이를 쓰고 생성은 한 번만 한다"""
        server = self.started()
        result = self.verify(server)
        self.assertEqual((result["status"], result["reason"]), (rt.VERIFIED, ""))
        self.assertEqual({name: check["ok"] for name, check in result["checks"].items()}, dict.fromkeys(("G1", "G2", "G3", "G4"), True))
        posts = [body for _, body in self.requests() if body]
        self.assertEqual([body["options"]["num_ctx"] for body in posts], [rt.NUM_CTX] * 2)
        self.assertEqual(self.count("/api/chat"), 1)

    def test_G11_no_generation_unless_fully_on_gpu(self):
        """G-11 장치·계층·메모리 중 하나라도 맞지 않으면 실패하고, 생성 요청은 0건이다(CPU 추론 방지)"""
        cases = {"CPU 선택": {"startup": [compute_line("cpu", "cpu")]}, "장치 기록 없음": {"startup": []},
                 "다른 장치에 올림": {"buffers": ["CUDA0"]}, "CPU에만 올림": {"buffers": [], "layers": ["0/37"], "vram": 0},
                 "일부 계층": {"layers": ["20/37"]}, "계층 기록 없음": {"layers": []}, "일부 메모리": {"vram": 600},
                 "CPU 메모리": {"vram": 0}, "다른 문맥 길이": {"context": 4096}, "모델 올리기 오류": {"load_error": True}}
        for name, changes in cases.items():
            with self.subTest(name):
                server = self.started(**changes)
                result = self.verify(server)
                server.stop()
                self.assertEqual((result["status"], self.measured), (rt.FAILED, 0))
                self.assertTrue(result["reason"])
        self.assertEqual(self.count("/api/chat"), 0)

    def test_G12_unmeasured_is_not_verified(self):
        """G-12 G4를 잴 수 없으면 미확인, 쟀지만 늘지 않았거나 오류가 나면 실패"""
        server = self.started()
        self.assertEqual(self.verify(server, {"ok": None, "reason": "잴 수 없음"})["status"], rt.UNCONFIRMED)
        self.assertEqual(self.verify(server, {"ok": False, "reason": "늘지 않음"})["status"], rt.FAILED)
        for error in (ValueError("x"), OSError("x"), rt.RuntimeProblem("SM-13", "x")):
            result = rt.verify_llm(server, measure=mock.Mock(side_effect=error))
            self.assertEqual(result["status"], rt.FAILED)

    def test_G13_model_leaving_gpu_after_generation_fails(self):
        """G-13 생성한 뒤 모델이 GPU를 벗어났으면 실패"""
        server = self.started()

        def measure(target):
            self.set(vram=300)
            return dict(USED)
        result = rt.verify_llm(server, measure=measure)
        self.assertEqual((result["status"], result["checks"]["G3"]["ok"]), (rt.FAILED, False))

    def test_G14_old_success_log_is_not_reused(self):
        """G-14 앞에서 성공한 기록이 남아 있어도, 다시 확인할 때는 모델을 새로 올린 뒤의 기록만 본다"""
        server = self.started()
        self.assertEqual(self.verify(server)["status"], rt.VERIFIED)
        self.assertIn("37/37", server.log_text())
        # 성공 기록만 남아 있고 새 기록이 없는 경우를 먼저 확인한다(예전 기록을 쓰면 통과해 버리는 상황).
        for changes in ({"layers": [], "buffers": []}, {"layers": ["10/37"]}):
            with self.subTest(changes=changes):
                self.set(**changes)
                self.assertEqual((self.verify(server)["status"], self.measured), (rt.FAILED, 0))

    def test_G15_cpu_profile_and_stopped_server(self):
        """G-15 CPU 프로필은 GPU 확인 대상이 아니고, 꺼진 서버는 실패다"""
        with self.assertRaises(ValueError):
            rt.verify_llm(self.server("cpu"))
        server = self.started()
        server.stop()
        self.assertEqual(self.verify(server)["status"], rt.FAILED)
        self.assertEqual(self.count("/api/generate"), 0)

    def test_G16_real_counter_sampler_starts_and_stops(self):
        """G-16 실제 Windows 카운터 측정기가 시작·종료된다. GPU를 쓰지 않는 가짜 서버는 '사용 확인'이 되지 않는다"""
        server = self.started()
        sampler = rt.CounterSampler(server)
        try:
            ready = self.wait_for(lambda: len(sampler.rows) >= 3 or sampler.finished(), 30)
        finally:
            sampler.stop()
        self.assertIsNotNone(sampler.proc.poll())
        self.assertFalse(Path(sampler.folder.name).exists())
        if not ready or not sampler.rows:
            self.skipTest(f"이 PC에서는 GPU 카운터를 읽을 수 없음: {sampler.error}")
        self.assertIsNone(sampler.error)
        self.assertIsNot(rt.judge_gpu(sampler.rows, sampler.rows[2]["at"], sampler.rows[-1]["at"])["ok"], True)


# %% R층: 재적재와 재확인
@unittest.skipUnless(WINDOWS, "Windows 전용")
class R_Recover(FakeCase):
    def recover(self, server):
        self.calls = 0

        def verify(target):
            self.calls += 1
            return rt.verify_llm(target, measure=lambda s: rt.generate_briefly(s.port, 0.1) and dict(USED))
        return rt.recover_llm(server, verify=verify)

    def test_R01_evicted_model_is_loaded_again(self):
        """R-01 모델이 내려갔으면 다시 올리고 G1~G4를 확인한다. 생성은 한 번만 하고 서버는 다시 시작하지 않는다"""
        server = self.started()
        pid = server.proc.pid
        result = self.recover(server)
        self.assertEqual((result["status"], result["restarted"], self.calls, server.proc.pid), (rt.VERIFIED, False, 1, pid))
        self.assertEqual((self.count("/api/generate"), self.count("/api/chat")), (1, 1))

    def test_R02_partial_model_is_unloaded_first(self):
        """R-02 일부만 GPU에 있으면 전용 서버의 모델을 먼저 내린 뒤 다시 올린다. 다른 서버에는 요청하지 않는다"""
        _, other = self.foreign()
        server = self.started(vram=500)
        rt.api(server.port, "/api/generate", {"model": rt.MODEL})
        self.set()
        hosts = []
        real = http.client.HTTPConnection

        def spy(host, port=None, **options):
            hosts.append(port)
            return real(host, port, **options)
        with mock.patch.object(rt.http.client, "HTTPConnection", side_effect=spy):
            self.assertEqual(self.recover(server)["status"], rt.VERIFIED)
        self.assertEqual(set(hosts), {server.port})
        posts = [body for path, body in self.requests() if path == "/api/generate"]
        self.assertEqual([body.get("keep_alive") for body in posts], [None, 0, None])
        self.assertTrue(self.responds(other))

    def test_R03_stopped_server_restarts_on_same_port(self):
        """R-03 전용 서버가 끝났으면 같은 포트에서 다시 시작하고, 모델 식별값과 G1~G4를 다시 확인한다"""
        server = self.started()
        port, old = server.port, server.pids()
        server.job.close()
        self.assertTrue(self.wait_for(lambda: not server.alive))
        result = self.recover(server)
        self.assertEqual((result["status"], result["restarted"], server.port), (rt.VERIFIED, True, port))
        self.assertFalse(old & server.pids())
        self.assertGreaterEqual(self.count("/api/tags"), 1)

    def test_R04_taken_port_is_not_changed_or_killed(self):
        """R-04 같은 포트를 다른 프로그램이 쓰고 있으면 다른 포트로 바꾸거나 종료하지 않고 안내한다"""
        server = self.started()
        server.stop()
        _, taken = self.foreign()
        server.port = taken
        with mock.patch.object(server, "_spawn") as spawn, self.assertRaises(rt.RuntimeProblem) as caught:
            self.recover(server)
        self.assertEqual((caught.exception.code, self.calls, spawn.call_count), ("SM-12", 0, 0))
        self.assertTrue(self.responds(taken))

    def test_R05_failed_recovery_is_once_and_never_cpu(self):
        """R-05 다시 올려도 GPU가 아니면 실패로 끝낸다. 다시 시도하거나 CPU로 바꾸지 않고 생성 요청은 0건이다"""
        server = self.started()
        self.set(vram=0, buffers=[], layers=["0/37"])
        result = self.recover(server)
        self.assertEqual((result["status"], self.calls, server.profile), (rt.FAILED, 1, "intel_arc"))
        self.assertEqual(self.count("/api/chat"), 0)
        self.assertEqual(json.loads((self.folder / "env.json").read_text(encoding="utf-8")).get("OLLAMA_VULKAN"), None)

    def test_R06_wrong_model_after_restart_is_not_used(self):
        """R-06 다시 시작한 뒤 모델 식별값이 다르면 모델을 올리지 않고 멈춘다"""
        server = self.started()
        server.job.close()
        self.assertTrue(self.wait_for(lambda: not server.alive))
        self.set(tags=[{"name": "qwen2.5:3b", "digest": "0" * 64}])
        with self.assertRaises(rt.RuntimeProblem) as caught:
            self.recover(server)
        self.assertEqual((caught.exception.code, self.calls, self.count("/api/generate")), ("SM-23", 0, 0))

    def test_R07_check_record_is_kept_without_conversation(self):
        """R-07 확인한 시각·원인·결과를 최근 200건만 남기고, '미확인'을 '확인'으로 바꾸지 않는다"""
        path = self.folder / "기록" / "gpu_checks.jsonl"
        with mock.patch.object(rt, "KEEP_CHECKS", 3):
            for number in range(5):
                rt.record_check({"status": rt.UNCONFIRMED, "checks": {"G4": {"ok": None}}}, f"원인 {number}", path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["cause"] for row in rows], ["원인 2", "원인 3", "원인 4"])
        self.assertEqual({row["status"] for row in rows}, {rt.UNCONFIRMED})
        self.assertEqual(set(rows[0]), {"at", "cause", "status", "checks"})


if __name__ == "__main__":
    unittest.main()
