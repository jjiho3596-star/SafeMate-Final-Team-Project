"""SafeMate 8단계 설치·바로가기·배포 테스트 (화면 환경 .venv-ui에서 실행, 실제 다운로드·설치·Qwen 없음)

핵심 요약
- F층: 다운로드(크기·SHA-256·이어받기·https), 안전한 압축 풀기, 설치 중 실행한 프로그램의 취소와 정리
- M층: 설치 목록과 잠금 파일이 실행 코드·requirements와 맞는지, 장치 전용 패키지가 섞이지 않았는지
- I층: 동의 전에는 바꾸지 않음, 정상 환경 재사용, 기존 환경 보관, 중단·재시도, 장치별 설치, Ollama·모델·RAG·GPU 확인
- W층: 바탕화면 바로가기(임시 폴더, 한글·공백, 덮어쓰지 않음, 저장된 값 확인)
- S층: install_safemate.ps1의 Python 찾기·동의·서명 확인, .cmd 형식 (PowerShell 함수를 가짜로 바꿔 실행)
- B층: 배포 zip의 포함·제외, 경로, 개인정보, 파일 형식, 압축을 푼 뒤 확인 (임시 Git 저장소)
실제 바탕화면, 환경변수, 기존 가상환경, 모델은 바꾸지 않는다.
실행: .venv-ui\\Scripts\\python.exe test_safemate_install.py -v
"""

# %% 공통 라이브러리
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import build_release as br
import safemate_install as si
import safemate_runtime as rt

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
MANIFEST = si.load_manifest()
OK = {"status": rt.VERIFIED, "checks": {}, "reason": ""}


def temp_folder(case: unittest.TestCase) -> Path:
    made = tempfile.TemporaryDirectory(prefix="SafeMate 시험 ", ignore_cleanup_errors=True)     # 한글과 공백이 있는 경로
    case.addCleanup(made.cleanup)
    return Path(made.name)


# %% F층: 다운로드·압축·프로그램 실행
class FakeResponse(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status, self.headers, self.reads = status, headers or {}, 0

    def read(self, *args):
        self.reads += 1
        return super().read(*args)


class FakeOpener:
    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []

    def open(self, request, timeout=None):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class F_Files(unittest.TestCase):
    def setUp(self):
        self.folder = temp_folder(self)
        self.data = os.urandom(3000)
        self.sha = hashlib.sha256(self.data).hexdigest()
        self.target = self.folder / "받은 파일" / "a.zip"
        self.partial = self.target.with_name("a.zip.partial")

    def get(self, *answers, url="https://example.test/a.zip"):
        self.opener = FakeOpener(*answers)
        return si.download(url, self.target, len(self.data), self.sha, opener=self.opener)

    def test_F01_verified_file_is_saved_and_reused(self):
        """F-01 크기와 SHA-256이 맞을 때만 저장하고, 이미 맞는 파일이 있으면 다시 받지 않는다"""
        self.assertEqual(self.get(FakeResponse(self.data)).read_bytes(), self.data)
        self.assertFalse(self.partial.exists())
        self.get()
        self.assertEqual(self.opener.requests, [])

    def test_F02_wrong_content_is_never_used(self):
        """F-02 내용이나 크기가 다르면 쓰지 않고 지운다. 이미 있던 파일은 바꾸지 않는다"""
        self.target.parent.mkdir()
        self.target.write_bytes(b"old")
        for bad in (b"x" * len(self.data), self.data + b"more"):
            with self.subTest(size=len(bad)), self.assertRaises(si.StepFailed):
                self.get(FakeResponse(bad))
            self.assertEqual((self.target.read_bytes(), self.partial.exists()), (b"old", False))

    def test_F03_interrupted_download_resumes(self):
        """F-03 중단되면 받은 만큼 남기고 이어받는다. 서버가 이어받기를 지원하지 않으면 처음부터 받는다"""
        for resumed in (True, False):
            with self.subTest(resumed=resumed):
                with self.assertRaises(si.StepFailed):
                    self.get(FakeResponse(self.data[:1000]))
                self.assertEqual((self.partial.stat().st_size, self.target.exists()), (1000, False))
                answer = (FakeResponse(self.data[1000:], 206, {"Content-Range": "bytes 1000-2999/3000"}) if resumed else FakeResponse(self.data))
                self.assertEqual(self.get(answer).read_bytes(), self.data)
                self.assertEqual(self.opener.requests[0].get_header("Range"), "bytes=1000-")
                self.target.unlink()
        self.partial.write_bytes(self.data[:1000])           # 엉뚱한 위치부터 보낸 응답을 이어 붙이지 않는다
        for headers in ({"Content-Range": "bytes 500-2999/3000"}, {}):
            self.partial.write_bytes(self.data[:1000])
            answer = FakeResponse(self.data[500:], 206, headers)
            with self.assertRaises(si.StepFailed) as caught:
                self.get(answer)
            self.assertIn("이어받을 위치", caught.exception.message)
            self.assertEqual((answer.reads, self.target.exists(), self.partial.exists()), (0, False, False))     # 읽기 전에 거부
        self.assertEqual(self.get(FakeResponse(self.data)).read_bytes(), self.data)
        self.assertIsNone(self.opener.requests[0].get_header("Range"))

    def test_F04_network_error_and_unsafe_address(self):
        """F-04 연결 오류를 알기 쉽게 알리고, https가 아닌 주소와 이동은 거부한다"""
        with self.assertRaises(si.StepFailed) as caught:
            self.get(OSError("비공개 경로"))
        self.assertNotIn("비공개", caught.exception.hint)
        with self.assertRaises(si.StepFailed):
            self.get(url="http://example.test/a.zip")
        self.assertEqual(self.opener.requests, [])
        request = si.urllib.request.Request("https://example.test/a")
        with self.assertRaises(si.urllib.error.URLError):
            si._HttpsOnly().redirect_request(request, None, 302, "x", {}, "http://example.test/b")
        self.assertIsNotNone(si._HttpsOnly().redirect_request(request, None, 302, "x", {}, "https://other.test/b"))

    def make_zip(self, names, link=None):
        path = self.folder / "b.zip"
        with zipfile.ZipFile(path, "w") as bundle:
            for name in names:
                bundle.writestr(zipfile.ZipInfo(name), "x")
            if link:
                info = zipfile.ZipInfo(link)
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                bundle.writestr(info, "../../x")
        return path

    def test_F05_unsafe_archive_is_not_extracted(self):
        """F-05 폴더 밖 경로·드라이브·예약 이름·겹치는 이름·링크가 있으면 하나도 풀지 않는다"""
        bad = (["../a"], ["ok", "a/../../b"], ["/abs"], ["C:/x"], ["a\\..\\b"], ["con.txt"], ["dir/NUL"], ["A/x", "a/X"], ["end. "], ["a:b"])
        for names in bad:
            with self.subTest(names=names):
                self.assertIsNotNone(si.safe_names(names))
        self.assertIsNone(si.safe_names(["SafeMate/", "SafeMate/한글 파일.md", "SafeMate/.gitattributes", "lib/ollama/vulkan/a.dll"]))
        out = self.folder / "풀린 폴더"
        for archive in (lambda: self.make_zip(["ok.txt", "../evil.txt"]), lambda: self.make_zip(["ok.txt"], link="link")):
            with self.assertRaises(si.StepFailed):
                si.unpack(archive(), out)
            self.assertEqual((out.exists(), (self.folder / "evil.txt").exists()), (False, False))

    def test_F06_extract_is_all_or_nothing(self):
        """F-06 모두 풀렸을 때만 최종 폴더가 생기고, 이미 있는 폴더는 덮어쓰지 않는다. 앞의 미완성 폴더는 새로 푼다"""
        archive, out = self.make_zip(["bin/ollama.exe", "한글 파일.txt"]), self.folder / "풀린 폴더"
        partial = out.with_name(out.name + ".partial")
        partial.mkdir()
        (partial / "old.txt").write_text("x")
        si.unpack(archive, out)
        self.assertEqual(sorted(p.name for p in out.rglob("*")), ["bin", "ollama.exe", "한글 파일.txt"])
        (out / "keep.txt").write_text("keep")
        with self.assertRaises(si.StepFailed):
            si.unpack(archive, out)
        self.assertTrue((out / "keep.txt").exists())
        broken = self.folder / "broken.zip"
        broken.write_bytes(b"not zip")
        with self.assertRaises(si.StepFailed):
            si.unpack(broken, self.folder / "다른 폴더")
        self.assertFalse((self.folder / "다른 폴더").exists())

    @unittest.skipUnless(WINDOWS, "Windows 전용")
    def test_F07_program_output_and_cancel(self):
        """F-07 한글 출력과 종료 코드를 그대로 받고, 취소하면 자식 프로세스까지 끝낸다. 상속된 Python 설정은 쓰지 않는다"""
        with mock.patch.dict(os.environ, {"PYTHONPATH": "C:\\x", "PYTHONHOME": "C:\\y"}):
            env = si.clean_env()
        self.assertFalse({"PYTHONPATH", "PYTHONHOME"} & set(env))
        code, lines = si.run_program([sys.executable, "-c", "import sys; print('한글 출력'); sys.exit(5)"])
        self.assertEqual((code, lines), (5, ["한글 출력"]))
        mark = self.folder / "pid.txt"
        child = ("import subprocess, sys, os; from pathlib import Path\n"
                 "p = subprocess.Popen([sys._base_executable, '-c', 'import time; time.sleep(60)'])\n"
                 "Path(sys.argv[1]).write_text(f'{os.getpid()} {p.pid}')\nprint('ready', flush=True)\np.wait()")

        def cancel(line):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            si.run_program([sys.executable, "-c", child, str(mark)], on_line=cancel)
        self.assertEqual([rt.process_started(int(pid)) for pid in mark.read_text().split()], [None, None])

    @unittest.skipUnless(WINDOWS, "Windows 전용")
    def test_F08_import_changes_nothing(self):
        """F-08 import만으로 파일·프로세스·환경변수가 바뀌지 않는다"""
        for name in ("safemate_install.py", "safemate_runtime.py", "install_manifest.json"):
            (self.folder / name).write_bytes((ROOT / name).read_bytes())
        before = sorted(path.name for path in self.folder.iterdir())
        code = ("import os, subprocess, sys\nbefore = dict(os.environ)\ndef stop(*a, **k): raise AssertionError\nsubprocess.Popen = stop\n"
                "sys.path.insert(0, sys.argv[1])\nimport safemate_install\nassert dict(os.environ) == before")
        done = subprocess.run([sys.executable, "-B", "-c", code, str(self.folder)], capture_output=True, text=True, check=False)
        self.assertEqual((done.returncode, sorted(path.name for path in self.folder.iterdir())), (0, before), done.stderr)


# %% M층: 설치 목록과 잠금 파일
class M_Manifest(unittest.TestCase):
    def test_M01_manifest_matches_running_code(self):
        """M-01 Qwen 이름·식별값과 MiniLM 저장소·리비전이 실행 코드와 같다"""
        self.assertEqual((MANIFEST["qwen"]["name"], MANIFEST["qwen"]["digest"]), (rt.MODEL, rt.MODEL_DIGEST))
        source = (ROOT / "safety_rag.py").read_text(encoding="utf-8")
        for name, key in (("MODEL", "repo"), ("REVISION", "revision")):
            self.assertEqual(re.search(rf'^{name} = "([^"]+)"', source, re.M)[1], MANIFEST["minilm"][key])
        self.assertIn("model.safetensors", MANIFEST["minilm"]["files"])

    def test_M02_sources_are_official_and_hashes_are_complete(self):
        """M-02 모든 주소는 공식 https 주소이고, 직접 받는 파일에는 크기와 확인 방법이 있다"""
        hosts = {"python": "www.python.org", "ollama": "github.com"}
        for key, host in hosts.items():
            self.assertTrue(MANIFEST[key]["url"].startswith(f"https://{host}/"))
            self.assertGreater(MANIFEST[key]["download_bytes"], 10 ** 7)
        for value in (MANIFEST["ollama"]["sha256"], MANIFEST["minilm"]["model_sha256"], MANIFEST["qwen"]["digest"]):
            self.assertRegex(value, r"^[0-9a-f]{64}$")
        self.assertEqual(MANIFEST["python"]["signer"], "Python Software Foundation")
        for entry in MANIFEST["torch"].values():
            self.assertEqual(entry["index"], "https://download.pytorch.org/whl/" + entry["version"].split("+")[1])
        self.assertEqual((MANIFEST["ui"]["source"], MANIFEST["backend"]["source"]), ("https://pypi.org/simple",) * 2)

    def test_M03_unverified_candidates_are_not_marked_verified(self):
        """M-03 실제로 확인하지 않은 NVIDIA·CPU용 PyTorch와 Python 설치는 확인한 조합으로 적지 않는다.
        Ollama zip은 실제로 확인한 Intel Arc만 적는다(2026-12-01 SHA-256·Vulkan·G1~G4 확인)"""
        self.assertEqual([MANIFEST["torch"][key]["verified_on"] for key in ("nvidia", "cpu")], [[], []])
        self.assertEqual((MANIFEST["python"]["verified_on"], MANIFEST["ollama"]["verified_on"]),
                         ([], {"intel_arc": ["Windows 11 · Intel Arc 140T(Vulkan)"], "nvidia": [], "cpu": []}))
        self.assertEqual(len(MANIFEST["torch"]["intel_arc"]["verified_on"]), 1)
        self.assertNotIn("NVIDIA", json.dumps([e["verified_on"] for e in MANIFEST["torch"].values()]))

    def test_M04_backend_lock_has_no_device_package(self):
        """M-04 백엔드 잠금 파일에는 torch와 장치 전용 패키지가 없고, requirements.txt의 고정 버전과 추가 옵션 패키지가 들어 있다"""
        pins = {re.sub(r"[-_.]+", "-", name).lower(): version for name, version in si.read_pins(ROOT / MANIFEST["backend"]["lock"]).items()}
        self.assertFalse([name for name in pins if re.match(r"(torch|triton|intel|onemkl|mkl|dpcpp|tbb|tcmlib|umf|nvidia|cuda)", name)])
        for name in ("httptools", "watchfiles", "uvicorn", "filelock", "setuptools", "jinja2"):
            self.assertIn(name, pins)
        self.assertFalse({"pyright", "nodeenv", "pip"} & set(pins))
        checked = 0
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            match = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([^\s;#]+)", line)
            if match:
                checked += 1
                self.assertEqual(pins[re.sub(r"[-_.]+", "-", match[1]).lower()], match[2])
        self.assertGreater(checked, 5)
        self.assertTrue(si.read_pins(ROOT / MANIFEST["ui"]["lock"])["gradio"])

    def test_M05_bad_files_are_rejected(self):
        """M-05 설치 목록이 없거나 형식이 다르면 멈추고, 잠금 파일에는 정확한 버전만 허용한다"""
        folder = temp_folder(self)
        path = folder / "x.json"
        with self.assertRaises(si.StepFailed):
            si.load_manifest(path)
        for text in ("{깨짐", "[]", '{"schema": 2}'):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(si.StepFailed):
                si.load_manifest(path)
        for text in ("a>=1", "a", "git+https://x", "-r other.txt", "a==1; python_version>'3'"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                si.read_pins(path)


# %% I층: 설치 순서 (가짜 부품)
class FakeServer:
    def __init__(self, case, exe, profile, models_dir):
        self.case, self.exe, self.profile, self.models_dir = case, exe, profile, models_dir
        self.port, self.version, self.alive, self.left = 5001, "0.40.19", False, set()

    def start(self):
        self.case.events.append(f"server.start({self.exe.parent.name})")
        if self.exe in self.case.bad_ollama:
            raise rt.RuntimeProblem("SM-11", "시작 실패", "해결 방법")
        self.alive = True

    def log_text(self, start=0):
        library = self.case.library or rt.LOG_LIBRARY.get(self.profile, "cpu")
        return f'msg="inference compute" id=0 library={library} description="x"'

    def stop(self):
        self.case.events.append("server.stop")
        self.alive = False
        return self.left


class InstallCase(unittest.TestCase):
    """임시 폴더에 가짜 SafeMate를 만들고, 프로그램 실행과 다운로드를 모두 가짜로 바꾼다."""

    def setUp(self):
        self.root = temp_folder(self) / "세이프 메이트"
        self.root.mkdir()
        for name in ("safemate_launcher.py", "safemate_install.py"):
            (self.root / name).write_text("", encoding="utf-8")
        self.desktop = temp_folder(self) / "바탕 화면"
        self.desktop.mkdir()
        self.events, self.commands, self.downloads, self.said, self.answers = [], [], [], [], []
        self.names, self.library, self.bad_ollama, self.ollama = ["Intel(R) Arc(TM) 140T"], None, set(), self.root.parent / "Ollama" / "ollama.exe"
        self.env_state = {si.UI_ENV: "ok", si.BACKEND_ENV: "ok"}
        self.failing, self.torch_ok, self.interrupt = "", True, ""
        self.minilm = {"missing": [], "hash_ok": True}
        self.rag_device, self.verify_results, self.model_errors = None, [OK], []
        self.environments = [{("사용자", "Path"): "a"}]
        self.instance = mock.Mock(first=True)
        self.pulled = []

    def make_env(self, name, text="기존 환경"):
        python = self.root / name / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text(text, encoding="utf-8")
        python.with_name("pythonw.exe").write_text(text, encoding="utf-8")

    def run_fake(self, command, *, env=None, on_line=None, on_wait=None):
        self.commands.append((command, dict(env or {})))
        text = " ".join(command)
        name = next((n for n in (si.UI_ENV, si.BACKEND_ENV) if str(self.root / n) in text), None)
        if self.interrupt and self.interrupt in text:
            raise KeyboardInterrupt
        if self.failing and self.failing in text:
            return 1, ["ERROR: 실패"]
        if "-m venv" in text:
            self.make_env(name, "새 환경")
        if " install " in text:
            self.assertTrue((self.root / name / rt.INSTALLING_MARK).exists())       # 설치하는 동안에는 미완료 표시가 있어야 한다
            if "-r " in text:
                self.env_state[name] = "ok"
        if "--probe" not in command:
            return 0, []
        kind = command[command.index("--probe") + 1]
        profile = self.installer.profile or "intel_arc"
        if kind == "packages":
            state = self.env_state[name]
            if state == "broken":
                return 1, ["오류"]
            torch = MANIFEST["torch"][profile]["version"] if name == si.BACKEND_ENV else None
            result = {"python": "3.14.6", "missing": [], "different": ["a 1 (필요 2)"] if state == "different" else [],
                      "torch": "2.15.0+other" if state == "torch" else torch}
        elif kind == "torch":
            result = {"ok": self.torch_ok, "device": command[-1] + ":0"}
        elif kind == "minilm":
            result = dict(self.minilm)
        elif kind == "minilm-download":
            self.minilm = {"missing": [], "hash_ok": self.minilm.get("after", True)}
            result = dict(self.minilm)
        else:
            wanted = command[-1]
            used = self.rag_device or wanted
            place = used if used == "cpu" else used + ":0"
            result = {"embedding": {"requested": wanted, "selected": used, "details": {
                **{k: place for k in ("weights", "token_input", "token_output", "embedding")}, "dimensions": 384}}, "a": place, "b": place}
        return 0, ["다른 출력", si.PROBE_MARK + json.dumps({"done": True, **result})]

    def download_fake(self, url, target, size, sha256, progress=None):
        self.downloads.append(url)
        if isinstance(self.download_result, Exception):
            raise self.download_result
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"zip")
        return target
    download_result: object = None

    def unpack_fake(self, archive, target):
        (target / "lib" / "ollama" / ("vulkan" if self.has_vulkan else "cuda_v13")).mkdir(parents=True)
        (target / "ollama.exe").write_text("new")
    has_vulkan = True

    def check_model(self, port, existing=None):
        if self.model_errors:
            error = self.model_errors.pop(0)
            if error:
                raise rt.RuntimeProblem(error, "모델 문제", "")
        return {"name": rt.MODEL}

    def find_ollama(self, settings):
        saved = settings.get("ollama_exe")
        return Path(saved) if saved else self.ollama

    def read(self, prompt):
        self.assertTrue(self.answers, f"예상하지 못한 질문: {self.said[-6:]}")
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return answer()
        return str(answer)

    def install(self, *answers, existing=None) -> int:
        self.answers = list(answers)
        tools = si.Tools(run=self.run_fake, download=self.download_fake, unpack=self.unpack_fake,
                         pull=lambda port, model, progress: (self.pulled.append(model), progress(5, 10), progress(10, 10)),
                         gpu_names=lambda: self.names, drivers=lambda: ["장치 (1.0)"], free_bytes=lambda path: self.free,
                         long_paths=lambda: False, environment=lambda: self.environments.pop(0) if len(self.environments) > 1 else self.environments[0],
                         inspect_existing=lambda: existing or {"running": False}, find_ollama=self.find_ollama,
                         make_server=lambda exe, profile, models_dir=None: self.servers.append(FakeServer(self, exe, profile, models_dir)) or self.servers[-1],
                         check_model=self.check_model, verify=lambda server: self.verify_results.pop(0) if len(self.verify_results) > 1 else self.verify_results[0],
                         record=lambda result, cause: self.events.append(f"record({result['status']})"), desktop=lambda: self.desktop,
                         instance=lambda: self.instance)
        self.servers = []
        self.installer = si.Installer(si.Console(self.read, self.said.append), MANIFEST, root=self.root, tools=tools)
        with mock.patch.object(si.sys, "prefix", sys.base_prefix), \
                mock.patch.object(si.Installer, "model_seems_present", return_value=True), \
                mock.patch.dict(os.environ, {"OneDrive": "", "HF_TOKEN": "x", "HF_HUB_OFFLINE": "1"}):
            code = self.installer.run()
        self.assertEqual(self.answers, [], "쓰지 않은 대답이 남음")
        return code
    free = 100 * 1024 ** 3

    def ready(self):
        """두 환경이 모두 정상이고 바로가기도 이미 있는 상태"""
        for name in (si.UI_ENV, si.BACKEND_ENV):
            self.make_env(name)
        si.place_shortcut(self.desktop, si.SHORTCUT, si.shortcut_values(self.root))

    def installs(self):
        return [command for command, _ in self.commands if "install" in command or "venv" in command]

    def files(self):
        return {path.relative_to(self.root).as_posix(): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

    def text(self):
        return "\n".join(self.said)


@unittest.skipUnless(WINDOWS, "Windows 전용")
class I_Install(InstallCase):
    def test_I01_healthy_setup_changes_nothing(self):
        """I-01 모두 정상이면 설치·다운로드·질문 없이 그대로 쓰고 파일도 바꾸지 않는다(재설치·중복 설치)"""
        self.ready()
        before, links = self.files(), sorted(self.desktop.iterdir())
        for _ in range(2):
            self.assertEqual(self.install(), 0)
            self.assertEqual((self.installs(), self.downloads, self.pulled, self.files(), sorted(self.desktop.iterdir())),
                             ([], [], [], before, links))
        self.assertEqual(self.servers[-1].alive, False)
        self.assertIn("GPU 추론 상태: GPU 추론 확인", self.text())
        self.assertIn("바뀐 것 없음", self.text())

    def test_I02_no_consent_means_no_change(self):
        """I-02 동의하지 않으면 그 항목을 설치하지 않고 멈춘다(환경·Ollama·모델·임베딩 모두)"""
        cases = {"화면 환경": (lambda: None, [2]), "백엔드 환경": (lambda: self.make_env(si.UI_ENV), [2]),
                 "Ollama": (self.no_ollama, [2]), "모델": (lambda: (self.ready(), self.model_errors.append("SM-21")), [2, 2]),
                 "임베딩": (lambda: (self.ready(), self.minilm.update(missing=["model.safetensors"])), [2])}
        for name, (prepare, answers) in cases.items():
            with self.subTest(name):
                self.setUp()
                prepare()
                before = self.files()
                self.assertEqual(self.install(*answers), 1)
                self.assertEqual((self.installs(), self.downloads, self.pulled, self.files()), ([], [], [], before))
                self.assertFalse([c for c, _ in self.commands if "minilm-download" in c])
                self.assertIn("진행하지 않았어요", self.text())
                self.assertFalse([server for server in self.servers if server.alive])

    def no_ollama(self):
        self.ready()
        self.ollama = None

    def test_I03_fresh_install_uses_separate_official_sources(self):
        """I-03 새로 설치: 두 환경을 따로 만들고, 장치에 맞는 torch를 먼저 설치하며 출처를 섞지 않는다. 바로가기는 동의 뒤 만든다"""
        for names, profile, device in ((["Intel(R) Arc(TM)"], "intel_arc", "xpu"), (["NVIDIA RTX 4060"], "nvidia", "cuda")):
            with self.subTest(profile=profile):
                self.setUp()
                self.names = names
                self.assertEqual(self.install(1, 1, 1), 0)
                made = [" ".join(command) for command in self.installs()]
                self.assertEqual([("-m venv" in text, str(self.root / si.UI_ENV) in text) for text in made],
                                 [(True, True), (False, True), (True, False), (False, False), (False, False)])
                torch = MANIFEST["torch"][profile]
                self.assertIn(f"--index-url https://pypi.org/simple -r {self.root / 'requirements-ui.lock.txt'}", made[1])
                self.assertTrue(made[3].endswith(f"--index-url {torch['index']} torch=={torch['version']}"))
                self.assertTrue(made[4].endswith(f"-r {self.root / 'requirements.txt'} -c {self.root / 'requirements-backend.lock.txt'}"))
                for command in self.installs():
                    self.assertFalse({"--extra-index-url", "--no-deps", "--user", "--upgrade", "-U", "--pre"} & set(command))
                    self.assertTrue("venv" in command or "--isolated" in command)
                self.assertEqual([c[-1] for c, _ in self.commands if "torch" in c and "--probe" in c], [device])
                self.assertFalse([p for p in self.root.rglob(rt.INSTALLING_MARK)])
                self.assertEqual(si.read_shortcut(self.desktop / "SafeMate.lnk"), si.shortcut_values(self.root))
                wanted = "확인한 조합" if profile == "intel_arc" else "아직 실제로 확인되지 않은 후보 조합"
                self.assertIn(wanted, self.text())
                for word in ("이유:", "버전:", "출처:", "크기(예상): 약 72MB를 받고",
                             f"크기(예상): 약 {'1.6' if profile == 'intel_arc' else '2.1'}GB를 받고"):
                    self.assertIn(word, self.text())

    def test_I04_no_gpu_never_installs_cpu_without_choice(self):
        """I-04 GPU를 찾지 못하면 CPU를 자동으로 고르지 않는다. 직접 고른 경우에만 CPU용 torch를 설치하고 GPU 확인은 하지 않는다"""
        self.names = ["AMD Radeon"]
        self.assertEqual((self.install(1), self.installs()), (1, []))
        self.assertEqual(self.install(2, 1, 1, 1), 0)
        self.assertIn("torch==" + MANIFEST["torch"]["cpu"]["version"], " ".join(self.installs()[3]))
        self.assertEqual(self.servers[-1].profile, "cpu")
        self.assertNotIn("record", " ".join(self.events))
        self.assertIn("CPU 실행을 직접 선택함", self.text())

    def test_I05_interrupted_install_is_marked_and_resumed(self):
        """I-05 설치에 실패하면 미완료 표시가 남아 실행기가 쓰지 않고, 다시 시도하면 기존 폴더를 옮기지 않고 이어서 설치한다"""
        self.make_env(si.UI_ENV)
        self.failing = "torch=="
        self.assertEqual(self.install(1, 2), 1)
        mark = self.root / si.BACKEND_ENV / rt.INSTALLING_MARK
        self.assertTrue(mark.exists())
        self.assertNotIn("requirements-backend", " ".join(self.installs()[-1]))       # torch가 실패하면 다음 설치로 넘어가지 않는다
        self.assertEqual(len([c for c in self.installs() if "install" in c]), 1)      # 자동으로 다시 시도하지 않는다
        self.commands.clear()
        self.failing = ""
        self.assertEqual(self.install(1, 1), 0)
        self.assertFalse([c for c in self.installs() if "venv" in c])
        self.assertEqual((mark.exists(), (self.root / ".safemate" / "old_envs").exists()), (False, False))
        self.assertIn("이어서 진행", self.text())

    def test_I06_cancel_keeps_mark_and_cleans_up(self):
        """I-06 설치 중 취소하면 미완료 표시를 남기고, 잠금과 전용 서버를 정리한다"""
        self.make_env(si.UI_ENV)
        self.interrupt = "torch=="
        self.assertEqual(self.install(1), 1)
        self.assertTrue((self.root / si.BACKEND_ENV / rt.INSTALLING_MARK).exists())
        self.assertEqual(self.instance.release.call_count, 1)
        self.setUp()
        self.ready()
        self.interrupt = "rag"
        self.assertEqual(self.install(), 1)
        self.assertEqual((self.servers[0].alive, self.events[-1]), (False, "server.stop"))

    def test_I07_broken_environment_is_kept_not_deleted(self):
        """I-07 고장 나거나 버전이 다른 환경은 동의한 뒤 보관하고 새로 만든다. 내용을 지우지 않으며, 옮기지 못하면 바꾸지 않는다"""
        for state in ("broken", "different", "torch"):
            with self.subTest(state=state):
                self.setUp()
                self.ready()
                (self.root / si.BACKEND_ENV / "내 파일.txt").write_text("중요", encoding="utf-8")
                self.env_state[si.BACKEND_ENV] = state
                self.assertEqual(self.install(2), 1)
                self.assertEqual(self.env_state[si.BACKEND_ENV], state)
                with mock.patch.object(si.os, "rename", side_effect=PermissionError):
                    self.assertEqual(self.install(1, 2), 1)
                self.assertTrue((self.root / si.BACKEND_ENV / "내 파일.txt").exists())
                self.assertEqual(self.installs(), [])
                self.assertEqual(self.install(1), 0)
                kept = list((self.root / ".safemate" / "old_envs").glob("*/내 파일.txt"))
                self.assertEqual([path.read_text(encoding="utf-8") for path in kept], ["중요"])
                self.assertEqual((self.root / si.BACKEND_ENV / "Scripts" / "python.exe").read_text(encoding="utf-8"), "새 환경")
                self.assertEqual((self.root / si.UI_ENV / "Scripts" / "python.exe").read_text(encoding="utf-8"), "기존 환경")

    def test_I08_torch_failure_has_no_fallback(self):
        """I-08 GPU에서 실제 계산에 실패하면 다른 버전이나 CPU로 바꾸지 않고 멈춘다"""
        self.ready()
        self.torch_ok = False
        self.assertEqual(self.install(2), 1)
        self.assertEqual((self.installs(), self.servers), ([], []))
        self.assertIn("CPU로 바꾸지 않았어요", self.text())

    def test_I09_install_check_must_pass_after_install(self):
        """I-09 설치 명령이 성공해도 확인을 통과하지 못하면 미완료로 남긴다"""
        self.make_env(si.UI_ENV)
        real = self.run_fake

        def unstable(command, **options):
            result = real(command, **options)
            if "requirements.txt" in " ".join(command):
                self.env_state[si.BACKEND_ENV] = "different"
            return result
        self.run_fake = unstable
        self.assertEqual(self.install(1, 2), 1)
        self.assertTrue((self.root / si.BACKEND_ENV / rt.INSTALLING_MARK).exists())

    def test_I10_existing_ollama_is_tested_first(self):
        """I-10 기존 Ollama를 먼저 시험한다. 실패해도 자동으로 받지 않고, 동의하면 SafeMate 폴더에만 받아 그 위치를 저장한다"""
        self.ready()
        self.assertEqual((self.install(), self.downloads), (0, []))
        self.bad_ollama = {self.ollama}
        self.assertEqual((self.install(3), self.downloads), (1, []))
        self.assertEqual(self.install(1, 3), 1)                           # 다시 시도해도 받지 않는다
        self.assertEqual((self.downloads, (self.root / ".safemate").exists()), ([], False))
        self.assertEqual(self.install(2, 1), 0)
        own = self.root / ".safemate" / "runtime" / "ollama" / "ollama.exe"
        self.assertEqual((self.downloads, self.servers[-1].exe), ([MANIFEST["ollama"]["url"]], own))
        self.assertEqual(json.loads((self.root / ".safemate/runtime/settings.json").read_text(encoding="utf-8")), {"ollama_exe": str(own)})
        self.assertFalse(list((self.root / ".safemate/runtime/downloads").iterdir()))     # 다 푼 압축 파일은 남기지 않는다
        self.assertIn("확인 상태: Windows 11 · Intel Arc 140T(Vulkan)에서 확인한 조합", self.text())
        self.assertEqual((self.install(), len(self.downloads)), (0, 1))   # 다음 설치에서는 다시 받지 않는다

    def test_I23_ollama_status_is_shown_per_device(self):
        """I-23 Intel Arc에서 확인한 Ollama zip을 NVIDIA·CPU에서도 확인된 것처럼 보여 주지 않는다"""
        for names, answers in ((["NVIDIA RTX 4060"], [2]), ([], [2, 2])):
            with self.subTest(names=names):
                self.setUp()
                self.names = names
                self.no_ollama()
                self.assertEqual((self.install(*answers), self.downloads), (1, []))
                shown = self.text()[self.text().index("[동의 필요] SafeMate 전용 Ollama 받기"):]
                self.assertIn("아직 실제로 확인되지 않은 후보 조합", shown)
                self.assertNotIn("Arc", shown)

    def test_I11_ollama_needs_intended_device_and_vulkan(self):
        """I-11 Ollama가 CPU만 찾거나 받은 파일에 Arc용 Vulkan이 없으면 쓰지 않고, 설정을 바꾸지 않는다"""
        self.ready()
        self.library = "cpu"
        with mock.patch.object(si.time, "monotonic", side_effect=iter(range(0, 10 ** 6, 30))), mock.patch.object(si.time, "sleep"):
            self.assertEqual(self.install(3), 1)
        self.assertIn("장치를 찾지 못했어요", self.text())
        self.assertFalse([server for server in self.servers if server.alive])
        self.setUp()
        self.ready()
        self.ollama, self.has_vulkan = None, False
        self.assertEqual(self.install(1, 2), 1)
        self.assertEqual(((self.root / ".safemate/runtime/settings.json").exists(), self.servers), (False, []))
        self.assertIn("Vulkan이 없어요", self.text())
        self.setUp()
        self.no_ollama()
        self.download_result = si.StepFailed("다른 파일", "")
        self.assertEqual(self.install(1, 2), 1)
        self.assertFalse((self.root / ".safemate/runtime/ollama").exists())

    def test_I12_existing_model_folder_is_used_before_download(self):
        """I-12 모델을 받기 전에 기존 폴더를 먼저 묻는다. 맞는 폴더만 저장하고 파일은 옮기지 않으며, 틀린 폴더는 원래대로 되돌린다"""
        self.ready()
        models = temp_folder(self) / "내 모델"
        for part in ("manifests", "blobs"):
            (models / part).mkdir(parents=True)
        self.model_errors = ["SM-21", "SM-21", None]
        self.assertEqual(self.install(1, "C:\\없는 폴더", 1, f'"{models}"'), 0)
        self.assertEqual((self.pulled, self.servers[-1].models_dir), ([], str(models)))
        self.assertEqual(sorted(p.name for p in models.iterdir()), ["blobs", "manifests"])
        self.setUp()
        self.ready()
        wrong = temp_folder(self)
        for part in ("manifests", "blobs"):
            (wrong / part).mkdir()
        self.model_errors = ["SM-21", "SM-21", "SM-21", None]
        self.assertEqual(self.install(1, str(wrong), 2, 1), 0)
        self.assertEqual((self.installer.settings().get("models_dir"), self.servers[-1].models_dir, self.pulled), (None, None, [rt.MODEL]))

    def test_I13_wrong_model_is_never_replaced(self):
        """I-13 식별값이 다른 모델은 다시 받거나 바꾸지 않는다. 새로 받은 모델도 식별값이 다르면 통과시키지 않는다"""
        self.ready()
        self.model_errors = ["SM-23"]
        self.assertEqual((self.install(2), self.pulled), (1, []))
        self.model_errors = ["SM-21", "SM-23"]
        self.assertEqual(self.install(2, 1, 2), 1)
        self.assertEqual(self.pulled, [rt.MODEL])

    def test_I14_minilm_is_checked_and_fetched_without_login(self):
        """I-14 MiniLM이 있으면 받지 않고, 해시가 다르면 쓰지 않는다. 동의해서 받을 때만 온라인이며 로그인 정보를 넘기지 않는다"""
        self.ready()
        self.minilm = {"missing": [], "hash_ok": False}
        self.assertEqual(self.install(2), 1)
        self.assertFalse([c for c, _ in self.commands if "minilm-download" in c])
        self.commands.clear()
        self.minilm = {"missing": ["model.safetensors"], "hash_ok": False}
        self.assertEqual(self.install(1), 0)
        for command, env in self.commands:
            if "--probe" in command:
                online = "minilm-download" in command
                self.assertEqual(env.get("HF_HUB_OFFLINE"), None if online else "1")
                self.assertTrue(not online or "HF_TOKEN" not in env)
        self.minilm = {"missing": ["model.safetensors"], "hash_ok": False, "after": False}
        self.assertEqual(self.install(1, 2), 1)

    def test_I15_rag_on_cpu_stops_installation(self):
        """I-15 임베딩이나 색인이 의도한 GPU가 아니면 통과시키지 않고 CPU로 바꾸지 않는다"""
        self.ready()
        self.rag_device = "cpu"
        self.assertEqual(self.install(2), 1)
        self.assertNotIn("record", " ".join(self.events))
        self.assertIn("CPU로 바꾸지 않았어요", self.text())

    def test_I16_install_result_and_gpu_result_are_separate(self):
        """I-16 GPU 실패·미확인이면 자동으로 CPU로 바꾸지 않고, 설치를 마쳐도 통과로 표시하지 않는다"""
        for status in (rt.FAILED, rt.UNCONFIRMED):
            with self.subTest(status=status):
                self.setUp()
                self.ready()
                self.verify_results = [{"status": status, "reason": "원인"}]
                self.assertEqual(self.install(1, 2, existing={"running": True, "models": {"a": "full"}}), 0)
                self.assertIn(f"GPU 추론 상태: {rt.STATUS_TEXT[status]}", self.text())
                self.assertNotIn("GPU 추론 상태: GPU 추론 확인\n", self.text() + "\n")
                self.assertIn("통과로 세지 않음", self.text())
                self.assertIn("직접 종료", self.text())
                self.assertEqual((self.events.count(f"record({status})"), {s.profile for s in self.servers}), (2, {"intel_arc"}))
        self.setUp()
        self.ready()
        self.assertEqual(self.install(), 0)
        self.installer.embedding = {"ok": False}                          # LLM만 확인돼도 전체는 실패
        self.answers = [2]
        self.assertIn(rt.STATUS_TEXT[rt.FAILED], self.installer.check_gpu())

    def test_I17_running_safemate_blocks_install(self):
        """I-17 SafeMate나 다른 설치가 실행 중이면 확인도 설치도 하지 않는다"""
        self.instance.first = False
        self.assertEqual((self.install(), self.commands, self.servers), (1, [], []))

    def test_I18_place_space_and_environment_are_checked(self):
        """I-18 공간 부족·긴 경로·관리자 폴더를 막고, OneDrive는 물어보고, 저장된 환경변수가 바뀌면 알린다"""
        self.free = 5 * 1024 ** 3
        self.assertEqual((self.install(2), self.installs()), (1, []))
        self.assertIn("공간이 부족", self.text())
        self.ready()
        self.free, self.environments = 100 * 1024 ** 3, [{("사용자", "Path"): "a"}, {("사용자", "Path"): "b", ("시스템", "X"): "1"}]
        self.assertEqual(self.install(), 0)
        self.assertIn("바뀜 → 사용자 Path, 시스템 X", self.text())
        self.assertNotIn("b,", self.text())
        with mock.patch.object(si, "LONGEST_INSIDE", 250):
            self.assertEqual(self.install(2), 1)
        self.assertIn("경로가 너무 길어요", self.text())
        self.installer.tools.long_paths = lambda: True
        with mock.patch.object(si, "LONGEST_INSIDE", 250):
            self.assertIn("문제 없음", self.installer.check_computer())
        with mock.patch.dict(os.environ, {"ProgramFiles": str(self.root.parent)}), self.assertRaises(si.StepFailed):
            self.installer.check_computer()
        with mock.patch.dict(os.environ, {"OneDrive": str(self.root.parent)}):
            self.answers = [1]
            with self.assertRaises(si.Quit):
                self.installer.check_computer()
            self.answers = [2]
            self.assertIn("문제 없음", self.installer.check_computer())
            self.installer.root = self.root.parent.with_name(self.root.parent.name + "x")       # 이름만 비슷한 옆 폴더
            self.installer.root.mkdir()
            self.addCleanup(self.installer.root.rmdir)
            self.assertIn("문제 없음", self.installer.check_computer())

    def test_I19_leftover_server_is_reported(self):
        """I-19 설치가 끝난 뒤 전용 서버가 남으면 성공으로 끝내지 않는다"""
        self.ready()
        with mock.patch.object(FakeServer, "stop", lambda server: {77}):
            self.assertEqual(self.install(), 1)
        self.assertIn("아직 끝나지 않았어요", self.text())

    def test_I20_closed_window_means_no_consent(self):
        """I-20 입력이 끝나거나 잘못된 값을 넣어도 동의로 보지 않는다"""
        self.assertEqual((self.install("y", "", "0", "3", "１", EOFError()), self.installs()), (1, []))

    def test_I21_check_only_never_changes(self):
        """I-21 상태 확인은 실행 환경이 없어도 설치·질문·파일 만들기를 하지 않는다"""
        self.ready()
        self.assertEqual(self.install(), 0)
        before = self.files()
        self.commands.clear()
        self.assertEqual(self.installer.check_only(), 0)
        self.env_state[si.UI_ENV] = "broken"
        self.assertEqual(self.installer.check_only(), 1)
        self.assertEqual((self.installs(), self.files()), ([], before))

    def test_I22_real_probe_reads_current_environment(self):
        """I-22 실제 .venv-ui로 잠금 파일을 비교하고, 빠지거나 다른 버전을 찾아낸다(아무것도 설치하지 않음)"""
        tools = si.Tools()
        installer = si.Installer(si.Console(self.read, self.said.append), MANIFEST, tools=tools)
        if not installer.env_python(si.UI_ENV).is_file():
            self.skipTest(".venv-ui가 없음")
        good = installer.probe(si.UI_ENV, "packages", str(ROOT / MANIFEST["ui"]["lock"]))
        self.assertEqual((good["done"], good["missing"], good["different"]), (True, [], []))
        lock = self.root / "잠금 파일.txt"
        lock.write_text("gradio==0.0.1\nsafemate-없는패키지==1\n".replace("없는패키지", "missing"), encoding="utf-8")
        bad = installer.probe(si.UI_ENV, "packages", str(lock))
        self.assertEqual((bad["missing"], len(bad["different"])), (["safemate-missing"], 1))
        lock.write_text("gradio>=1", encoding="utf-8")
        self.assertFalse(installer.probe(si.UI_ENV, "packages", str(lock))["done"])


class I_Pull(unittest.TestCase):
    def test_I30_pull_needs_success_line(self):
        """I-30 모델 받기는 127.0.0.1의 전용 서버에만 요청하고, 성공 응답이 있을 때만 끝난 것으로 본다"""
        def answer(*rows, status=200):
            response = mock.Mock(status=status)
            response.readline.side_effect = [json.dumps(row).encode() for row in rows] + [b""]
            return response
        good = [{"status": "a", "completed": 1, "total": 2}, {"status": "success"}]
        seen = []
        with mock.patch.object(si.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = answer(*good)
            si.pull_model(5001, rt.MODEL, lambda *values: seen.append(values))
            self.assertEqual((connection.call_args.args, seen), (("127.0.0.1", 5001), [(1, 2)]))
            self.assertEqual(json.loads(connection.return_value.request.call_args.kwargs["body"]), {"model": rt.MODEL, "stream": True})
            for bad in (answer(good[0]), answer({"error": "x"}), answer(*good, status=500), answer(good[1], good[0])):
                connection.return_value.getresponse.return_value = bad
                with self.assertRaises(ValueError):
                    si.pull_model(5001, rt.MODEL, lambda *values: None)


# %% W층: 바탕화면 바로가기
@unittest.skipUnless(WINDOWS, "Windows 전용")
class W_Shortcut(InstallCase):
    def test_W01_shortcut_starts_launcher_without_console(self):
        """W-01 콘솔 없는 python으로 실행기를 시작하고, 한글·공백·다른 언어 글자가 있는 경로도 그대로 저장한다"""
        for name in ("세이프 메이트 폴더", "café 日本 폴더"):
            root = self.root / name
            wanted = si.shortcut_values(root)
            path = si.place_shortcut(self.desktop, name, wanted)
            self.assertEqual(si.read_shortcut(path), wanted)
            self.assertTrue(wanted["target"].endswith(r"\.venv-ui\Scripts\pythonw.exe"))
            self.assertEqual((wanted["arguments"], wanted["folder"]), (f'"{root}\\safemate_launcher.py"', str(root)))
        self.assertEqual(len(list(self.desktop.iterdir())), 2)            # 임시 파일이 남지 않는다

    def test_W02_different_shortcut_is_never_overwritten(self):
        """W-02 같은 이름의 다른 바로가기나 깨진 파일은 덮어쓰지 않고 다른 이름으로 만든다. 다시 설치해도 늘어나지 않는다"""
        self.ready()
        for broken in (False, True):
            with self.subTest(broken=broken):
                for path in self.desktop.iterdir():
                    path.unlink()
                first = self.desktop / "SafeMate.lnk"
                if broken:
                    first.write_bytes(b"not a link")
                else:
                    si.place_shortcut(self.desktop, "SafeMate", si.shortcut_values(Path("C:/다른 폴더")))
                old = first.read_bytes()
                self.assertEqual(self.install(1), 0)
                for _ in range(2):
                    self.assertEqual(self.install(), 0)
                self.assertEqual(first.read_bytes(), old)
                self.assertEqual(sorted(p.name for p in self.desktop.iterdir()), ["SafeMate (2).lnk", "SafeMate.lnk"])

    def test_W03_shortcut_needs_consent_and_files(self):
        """W-03 동의하지 않으면 만들지 않고 설치는 마친다. 그사이 같은 이름이 생기면 덮어쓰지 않는다. 실행 파일이 없으면 만들지 않는다"""
        self.ready()
        (self.desktop / "SafeMate.lnk").unlink()
        self.assertEqual((self.install(2), list(self.desktop.iterdir())), (0, []))
        self.assertIn("만들지 않음", self.text())
        first = self.desktop / "SafeMate.lnk"

        def race():
            first.write_bytes(b"other")
            return "1"
        self.assertEqual(self.install(race, 2), 1)
        self.assertEqual((first.read_bytes(), [p.name for p in self.desktop.iterdir()]), (b"other", ["SafeMate.lnk"]))
        first.unlink()
        (self.root / si.UI_ENV / "Scripts" / "pythonw.exe").unlink()
        self.assertEqual((self.install(2), list(self.desktop.iterdir())), (1, []))

    def test_W04_saved_values_are_checked_before_placing(self):
        """W-04 저장된 값이 설치 위치와 다르면 바탕화면에 두지 않는다"""
        wanted = si.shortcut_values(self.root)
        with mock.patch.object(si, "read_shortcut", return_value={**wanted, "target": "C:\\other.exe"}), self.assertRaises(si.StepFailed):
            si.place_shortcut(self.desktop, "SafeMate", wanted)
        self.assertEqual(list(self.desktop.iterdir()), [])

    def test_W05_desktop_comes_from_windows(self):
        """W-05 바탕화면 위치는 Windows에서 읽고, 코드에 사용자 폴더 경로가 없다"""
        with mock.patch.dict(os.environ, {"USERPROFILE": "C:\\없는 곳"}):
            self.assertTrue(si.desktop_folder().is_dir())
        for name in ("safemate_install.py", "install_safemate.ps1", "install_safemate.cmd", "safemate_launcher.py", "build_release.py"):
            text = (ROOT / name).read_text(encoding="utf-8-sig")
            self.assertNotRegex(text, r"(?i)[A-Z]:\\+Users\\+[A-Za-z0-9가-힣]")
            self.assertNotIn("SafeMate-GitHub", text)


# %% S층: PowerShell·cmd 설치 시작 파일
@unittest.skipUnless(WINDOWS, "Windows 전용")
class S_Script(unittest.TestCase):
    def run_script(self, body: str, root: Path | None = None) -> subprocess.CompletedProcess:
        """ps1의 함수만 불러온 뒤 일부를 가짜로 바꿔 실행한다. 다운로드·설치 명령은 모두 가짜다."""
        folder = root or temp_folder(self)
        for name in ("install_safemate.ps1", "install_manifest.json"):
            (folder / name).write_bytes((ROOT / name).read_bytes())
        script = folder / "시험.ps1"
        fakes = ("function Invoke-WebRequest { param($Uri, $OutFile, [switch]$UseBasicParsing) 'DOWNLOAD'; $global:got = $Uri; "
                 "[IO.File]::WriteAllBytes($OutFile, (New-Object byte[] $global:size)) }\n"
                 "function Start-Process { param($FilePath, $ArgumentList, [switch]$Wait, [switch]$PassThru, [switch]$NoNewWindow) "
                 "Write-Host ('RUN ' + ($ArgumentList -join ' ')); [pscustomobject]@{ ExitCode = $global:code } }\n"
                 "function Read-Host { param($Prompt) $global:answer }\n"
                 "function Get-AuthenticodeSignature { param($LiteralPath) [pscustomobject]@{ Status = $global:sign; "
                 "SignerCertificate = [pscustomobject]@{ Subject = $global:subject } } }\n"
                 "$global:size = 20; $global:code = 0; $global:answer = 'Y'; $global:sign = 'Valid'; "
                 "$global:subject = 'CN=Python Software Foundation, O=Python Software Foundation, C=US'\n"
                 "$info = [pscustomobject]@{ version = '3.14.6'; url = 'https://example.test/p.exe'; download_bytes = 20; "
                 "installed_bytes = 100; signer = 'Python Software Foundation'; verified_on = @() }\n")
        script.write_bytes(b"\xef\xbb\xbf" + (". (Join-Path $PSScriptRoot 'install_safemate.ps1') -LoadOnly\n" + fakes + body).encode("utf-8"))
        return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=90, check=False)

    def test_S01_files_have_required_format(self):
        """S-01 .cmd는 ASCII와 CRLF, .ps1은 UTF-8 BOM과 CRLF이고 Git에서도 CRLF를 유지한다. 관리자 권한이나 영구 설정을 쓰지 않는다"""
        cmd, ps1 = (ROOT / "install_safemate.cmd").read_bytes(), (ROOT / "install_safemate.ps1").read_bytes()
        self.assertTrue(cmd.isascii())
        self.assertTrue(ps1.startswith(b"\xef\xbb\xbf") and not ps1.startswith(b"\xef\xbb\xbf" * 2))
        for raw in (cmd, ps1):
            self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))
        self.assertEqual((ROOT / ".gitattributes").read_bytes().replace(b"\r\n", b"\n"), b"*.cmd text eol=crlf\n*.ps1 text eol=crlf\n")
        for text in (cmd.decode(), ps1.decode("utf-8-sig"), (ROOT / "safemate_install.py").read_text(encoding="utf-8")):
            self.assertNotRegex(text, r"(?i)\bsetx\b|RunAs|Set-ExecutionPolicy|SetEnvironmentVariable|netsh|New-NetFirewallRule|winget|Set-ItemProperty|SetValueEx")
        self.assertNotRegex(ps1.decode("utf-8-sig"), r"(?im)^\s*&?\s*py(\.exe)?\s+-")

    def test_S02_no_consent_means_no_download(self):
        """S-02 Y가 아닌 대답이면 Python을 받거나 실행하지 않고, 내용(이유·버전·출처·크기·확인 방법)을 먼저 보여 준다"""
        for answer in ("", "N", "yes", "네"):
            with self.subTest(answer=answer):
                done = self.run_script(f"$global:answer = '{answer}'\n$r = Install-Python $info; \"RESULT $($r[-1])\"")
                self.assertIn("RESULT False", done.stdout, done.stderr)
                self.assertNotIn("DOWNLOAD", done.stdout)
                self.assertNotIn("RUN", done.stdout)
                for word in ("이유:", "버전:", "출처:", "크기:", "확인 방법:", "바뀌는 것:", "아직 실제로 확인되지 않은"):
                    self.assertIn(word, done.stdout)

    def test_S03_install_is_per_user_without_path_or_launcher(self):
        """S-03 동의하면 크기와 서명을 확인한 뒤 현재 사용자용으로만 설치한다. PATH와 관리자 권한이 필요한 launcher는 쓰지 않는다"""
        root = temp_folder(self)
        done = self.run_script("$r = @(Install-Python $info); \"RESULT $($r[-1]) $global:got\"", root)
        self.assertIn("RESULT True https://example.test/p.exe", done.stdout, done.stderr)
        line = next(line for line in done.stdout.splitlines() if line.startswith("RUN "))
        for option in ("/passive", "InstallAllUsers=0", "PrependPath=0", "AppendPath=0", "Include_launcher=0", "InstallLauncherAllUsers=0",
                       "AssociateFiles=0", "Shortcuts=0", "Include_tcltk=1", "Include_pip=1"):
            self.assertIn(option, line)
        self.assertNotIn("환경변수가 바뀌었어요", done.stdout)
        self.assertFalse(list(root.rglob("*.partial")))

    def test_S04_wrong_file_or_signer_is_deleted_and_not_run(self):
        """S-04 크기·서명 상태·서명자가 다르면 실행하지 않고 그 파일만 지운다"""
        cases = {"크기": "$global:size = 21", "서명 상태": "$global:sign = 'HashMismatch'",
                 "다른 서명자": "$global:subject = 'CN=Other, O=Python Software Foundation'",
                 "비슷한 이름": "$global:subject = 'CN=Python Software Foundation Fake, C=US'", "서명 없음": "$global:sign = 'NotSigned'"}
        for name, change in cases.items():
            with self.subTest(name):
                root = temp_folder(self)
                done = self.run_script(change + "\ntry { Install-Python $info | Out-Null; 'INSTALLED' } catch { \"STOP $($_.Exception.Message)\" }", root)
                self.assertIn("STOP", done.stdout, done.stderr)
                self.assertNotIn("RUN", done.stdout)
                self.assertFalse(list(root.rglob("*.exe")) + list(root.rglob("*.partial")))

    def test_S05_failure_and_changed_environment_are_reported(self):
        """S-05 설치 프로그램이 실패하면 성공으로 보지 않고, 저장된 환경변수가 바뀌면 값을 보여 주지 않고 알린다"""
        body = ("$global:code = 1602; $global:n = 0\nfunction Get-SavedEnvironment { $global:n++; \"secret$global:n\" }\n"
                "try { Install-Python $info | Out-Null; 'INSTALLED' } catch { \"STOP $($_.Exception.Message)\" }")
        done = self.run_script(body)
        self.assertIn("1602", done.stdout, done.stderr)
        self.assertIn("환경변수가 바뀌었어요", done.stdout)
        self.assertNotIn("INSTALLED", done.stdout)
        self.assertNotIn("secret", done.stdout)

    def test_S06_python_choice(self):
        """S-06 확인한 버전을 먼저 쓰고, 없으면 다른 3.14를 쓴다. 맞는 것이 없으면 고르지 않는다. 가상환경과 WindowsApps는 쓰지 않는다"""
        body = ("function Get-PythonCandidates { $global:list }\n"
                "function Test-Python([string]$Exe) { $global:map[$Exe] }\n"
                "$global:map = @{ a = '3.14.2'; b = '3.14.6'; c = $null }\n"
                "foreach ($case in @(@('a','b'), @('c','a'), @('c'), @())) { $global:list = $case; \"PICK[$(Find-Python '3.14.6')]\" }")
        done = self.run_script(body)
        self.assertEqual(re.findall(r"PICK\[(.*?)\]", done.stdout), ["b", "a", "", ""], done.stderr)
        venv, base = sys.executable, sys._base_executable
        done = self.run_script(f"\"VENV[$(Test-Python '{venv}')] BASE[$(Test-Python '{base}')] NONE[$(Test-Python 'C:\\없는 파일.exe')]\"\n"
                               "\"APPS[$(@(Get-PythonCandidates | Where-Object { $_ -match 'WindowsApps' }).Count)]\"")
        self.assertIn("NONE[]", done.stdout, done.stderr)
        self.assertIn("APPS[0]", done.stdout)
        if sys.prefix != sys.base_prefix:
            self.assertIn("VENV[]", done.stdout)
        if sys.version_info[:2] == (3, 14):
            self.assertIn("BASE[3.14.", done.stdout)

    def test_S07_status_check_without_python_never_installs(self):
        """S-07 Python이 없어도 상태 확인에서는 설치를 묻지 않는다. 찾으면 공백이 있는 경로를 하나의 인자로 넘긴다"""
        done = self.run_script("function Find-Python { }\n$script:Check = $true\n$r = @(Invoke-SafeMateInstall); \"RESULT $($r[-1])\"")
        self.assertIn("RESULT 1", done.stdout, done.stderr)
        self.assertNotIn("DOWNLOAD", done.stdout)
        root = temp_folder(self)
        done = self.run_script("function Find-Python { 'python.exe' }\n$r = @(Invoke-SafeMateInstall); \"RESULT $($r[-1])\"", root)
        self.assertIn(f'RUN "-X" "utf8" "{root}\\safemate_install.py"', done.stdout, done.stderr)

    def test_S08_cmd_reports_missing_files(self):
        """S-08 압축을 풀지 않고 .cmd만 실행하면 먼저 압축을 풀라고 안내하고 아무것도 실행하지 않는다"""
        folder = temp_folder(self)
        (folder / "install_safemate.cmd").write_bytes((ROOT / "install_safemate.cmd").read_bytes())
        done = subprocess.run([str(folder / "install_safemate.cmd")], cwd=ROOT, env=dict(os.environ, SAFEMATE_NO_PAUSE="1"),
                              capture_output=True, text=True, errors="replace", timeout=30, check=False)
        self.assertEqual(done.returncode, 1)
        self.assertIn("Extract the whole ZIP first", done.stdout)
        self.assertEqual(len(list(folder.iterdir())), 1)


# %% B층: 배포 zip
class B_Release(unittest.TestCase):
    def files(self) -> dict[str, bytes]:
        """검사를 통과하는 가장 작은 구성"""
        made = {name: b"x = 1\n" if name.endswith(".py") else b"text\n" for name in br.REQUIRED}
        made["install_safemate.cmd"] = b"@echo off\r\n"
        made["install_safemate.ps1"] = b"\xef\xbb\xbf# \xed\x95\x9c\xea\xb8\x80\r\n"
        for folder, least in br.REQUIRED_DATA.items():
            made.update({f"{folder}{number}.pdf": b"%PDF\0" for number in range(least)})
        return made

    def problems(self, changes: dict[str, bytes | None] | None = None, accounts=frozenset(), prefix="SafeMate/", edit=None) -> list[str]:
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as bundle:
            for name, data in {**self.files(), **(changes or {})}.items():
                if data is not None:
                    info = zipfile.ZipInfo(prefix + name)
                    if edit:
                        edit(info)
                    bundle.writestr(info, data)
        with zipfile.ZipFile(raw) as bundle:
            return br.check_entries(bundle, set(accounts))

    def test_B01_private_and_large_files_are_rejected(self):
        """B-01 가상환경·모델·캐시·개인 설정·원본 로그·실행 파일이 하나라도 있으면 거부한다. 공개한 시험 기록은 허용한다"""
        self.assertEqual(self.problems(), [])
        for name in (".venv-ui/pyvenv.cfg", ".venv-xpu/x.py", ".safemate/logs/a.txt", "__pycache__/a.py", ".vscode/settings.json",
                     ".claude/x.md", "CLAUDE.md", ".env", "sub/.env.local", "model.safetensors", "a.gguf", "x.exe", "lib/a.dll", "a.log",
                     "chroma.sqlite3", "secret.pem", "credentials.json", "runtime/instance.json", "docs/other/run.log", "a.zip",
                     ".git/config", "docs/test_results/key.pem"):
            with self.subTest(name=name):
                self.assertTrue([p for p in self.problems({name: b"x"}) if "넣으면 안 되는" in p])
        self.assertEqual(self.problems({"docs/test_results/8/run.log": b"x", ".gitattributes": b"x", "docs/한글 보고서.md": b"x"}), [])
        with mock.patch.object(br, "MAX_FILE", 10):
            self.assertTrue([p for p in self.problems({"big.txt": b"x" * 11}) if "너무 큰" in p])

    def test_B02_missing_files_and_unsafe_paths(self):
        """B-02 필수 파일·자료가 빠지거나 경로가 위험하면 거부한다"""
        for name in ("install_safemate.cmd", "a_outing.py", "requirements-backend.lock.txt", "assets/style.css"):
            self.assertIn(f"필수 파일 없음: {name}", self.problems({name: None}))
        self.assertTrue([p for p in self.problems({"data/safety/0.pdf": None}) if "필수 자료 부족" in p])
        for name in ("../evil.py", "a/../../b", "C:/x", "nul.txt", "README.MD"):
            self.assertTrue([p for p in self.problems({name: b"x"}) if "안전하지 않거나" in p], name)
        self.assertTrue([p for p in self.problems({"d/" * 70 + "a.md": b"x"}) if "너무 긴 경로" in p])
        self.assertTrue([p for p in self.problems(prefix="Other/") if "맨 위 폴더" in p])

        def link(info):
            if info.filename.endswith("README.md"):
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.assertIn("링크 파일: README.md", self.problems(edit=link))

    def test_B03_personal_paths_and_names_are_rejected_without_showing_values(self):
        """B-03 사용자 폴더와 이 컴퓨터의 계정 이름을 찾되 값은 보여 주지 않는다. 가짜 예시와 다른 단어의 일부는 문제로 보지 않는다"""
        slash = "\\"
        for text in (f"C:{slash}Users{slash}realname{slash}x", f"c:{slash * 2}users{slash * 2}realname", "D:/" + "Users/realname/x",
                     f"C:{slash * 4}Users{slash * 4}realname"):
            found = self.problems({"docs/a.md": text.encode()})
            self.assertEqual(len(found), 1, text)
            self.assertNotIn("realname", found[0])
        self.assertEqual(self.problems({"docs/a.md": f"C:{slash}Users{slash}someone{slash}x".encode()}), [])
        found = self.problems({"docs/a.md": b"made by RealName."}, {"realname"})
        self.assertEqual((len(found), "realname" in found[0].lower()), (1, False))
        self.assertEqual(self.problems({"docs/a.md": b"realname2 my-realname realname-x"}, {"realname"}), [])
        with mock.patch.dict(os.environ, {"USERNAME": "ab", "COMPUTERNAME": "DESKTOP-TEST"}):
            names = br.account_names()
        self.assertEqual(("ab" in names, "DESKTOP-TEST" in names), (False, True))

    def test_B04_installer_files_keep_their_format(self):
        """B-04 설치 파일이 LF로 바뀌거나 BOM·ASCII 형식이 다르면 거부한다"""
        bad = {"install_safemate.cmd": (b"@echo off\n", b"@echo off\r\necho \xed\x95\x9c\r\n", b"a\r\nb\n"),
               "install_safemate.ps1": (b"# x\r\n", b"\xef\xbb\xbf# x\n")}
        for name, values in bad.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    self.assertTrue([p for p in self.problems({name: value}) if name in p])

    def repo(self) -> Path:
        folder = temp_folder(self) / "시험 저장소"
        folder.mkdir()
        listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
        for name in filter(None, listed.decode("utf-8").split("\0")):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if (ROOT / name).is_file():
                target.write_bytes((ROOT / name).read_bytes())
        self.git(folder, "init", "-q")
        self.git(folder, "config", "core.autocrlf", "true")
        self.commit(folder)
        return folder

    @staticmethod
    def git(folder, *args):
        subprocess.run(["git", *args], cwd=folder, capture_output=True, check=True)

    def commit(self, folder):
        self.git(folder, "add", "--all")
        self.git(folder, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "test")

    def test_B05_real_files_build_extract_and_start(self):
        """B-05 실제 프로젝트 파일로 만든 zip을 한글·공백 폴더에 풀어 설치 파일과 실행기가 시작되는지 확인한다(설치하지 않음)"""
        repo, out = self.repo(), temp_folder(self) / "배포 폴더"
        (repo / "커밋하지 않은 파일.py").write_text("x = 1", encoding="utf-8")
        path, digest, notes = br.build(repo, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()), [path.name, path.name + ".sha256"])
        self.assertEqual((out / (path.name + ".sha256")).read_text().split(), [digest, path.name])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        with zipfile.ZipFile(path) as bundle:
            names = bundle.namelist()
        self.assertFalse([name for name in names if "커밋하지 않은" in name or ".venv" in name or ".safemate" in name])
        self.assertTrue(any("들어가지 않았습니다" in note for note in notes))
        # 같은 커밋은 다시 만들 수 있고, 같은 이름의 다른 파일은 덮어쓰지 않는다.
        self.assertEqual(br.build(repo, out, extracted=False)[1], digest)
        path.write_bytes(b"other")
        with self.assertRaises(br.ReleaseError):
            br.build(repo, out, extracted=False)
        self.assertEqual(path.read_bytes(), b"other")

    def test_B06_nothing_is_left_when_check_fails(self):
        """B-06 커밋에 문제가 있거나 압축을 푼 뒤 확인에 실패하면 zip을 남기지 않는다"""
        repo, out = self.repo(), temp_folder(self) / "배포 폴더"
        with self.assertRaises(br.ReleaseError):
            br.build(repo, out, "없는-커밋")
        good = (repo / "safemate_launcher.py").read_bytes()
        (repo / "safemate_launcher.py").write_text("def broken(:\n", encoding="utf-8")
        self.commit(repo)
        with self.assertRaises(br.ReleaseError) as caught:
            br.build(repo, out)
        self.assertIn("문법 오류", str(caught.exception))
        (repo / "safemate_launcher.py").write_bytes(good)
        (repo / ".env").write_text("X=1", encoding="utf-8")
        self.git(repo, "add", "--force", ".env")
        self.commit(repo)
        with self.assertRaises(br.ReleaseError) as caught:
            br.build(repo, out)
        self.assertIn(".env", str(caught.exception))
        self.assertEqual(list(out.iterdir()) if out.exists() else [], [])


if __name__ == "__main__":
    unittest.main()
