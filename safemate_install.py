"""SafeMate 8단계 최초 설치와 복구 (표준 라이브러리만 사용, install_safemate.cmd가 실행)

핵심 요약
- 먼저 점검하고, 없는 것만 이유·버전·출처·크기를 보여 준 뒤 항목마다 동의를 받아 설치한다. 동의하지 않으면 아무것도 바꾸지 않는다.
- 정상인 가상환경·Ollama·모델·RAG 색인은 다시 설치하거나 받지 않는다. 고장 난 가상환경은 지우지 않고 .safemate/old_envs에 보관한다.
- 두 가상환경(.venv-ui, .venv-xpu)을 따로 유지한다. PyTorch는 GPU에 맞는 것만 설치하고, 안 되더라도 다른 버전이나 CPU로 바꾸지 않는다.
- 내려받은 Ollama는 크기와 SHA-256, MiniLM은 공식 SHA-256, Qwen은 모델 식별값을 확인한 뒤에만 쓴다.
- 설치가 끝난 것과 GPU 추론이 확인된 것은 따로 표시한다. '미확인'은 통과로 세지 않는다.
- 사용자·시스템 환경변수, PATH, 시작 프로그램, 방화벽을 바꾸지 않고 관리자 권한을 요구하지 않는다.
- 바탕화면에 같은 이름의 바로가기가 있으면 덮어쓰지 않고 물어본다.
- 이 파일을 import해도 설치, 다운로드, 파일 생성은 하지 않는다.

사용 예 (보통은 install_safemate.cmd를 더블클릭)
  python safemate_install.py            # 설치·복구
  python safemate_install.py --check    # 바꾸지 않고 상태만 확인
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import http.client
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable, Mapping

import safemate_runtime as rt

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "install_manifest.json"
PYTHON_WANTED = (3, 14)
MIN_BUILD = 19045              # Windows 10 22H2 (Ollama 공식 요구 사항)
LONGEST_INSIDE = 160           # 가상환경 안의 가장 긴 상대 경로(158자)에 여유를 둔 값
MAX_PATH = 259
SPARE_BYTES = 2 * 1024 ** 3    # 압축을 풀거나 임시로 쓰는 공간
MAX_UNPACKED = 12 * 1024 ** 3
SHORTCUT = "SafeMate"
PROBE_MARK = "SAFEMATE_PROBE "
UI_ENV, BACKEND_ENV = ".venv-ui", ".venv-xpu"
ENV_WORDS = {UI_ENV: "화면 실행 환경", BACKEND_ENV: "백엔드 실행 환경"}
PROFILE_WORDS = {"nvidia": "NVIDIA (CUDA)", "intel_arc": "Intel Arc (Vulkan·XPU)", "cpu": "CPU (직접 선택, 느림)"}


class StepFailed(RuntimeError):
    """설치를 계속할 수 없는 문제. message는 무슨 문제인지, hint는 어떻게 하면 되는지"""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(f"{message} {hint}".strip())
        self.message, self.hint = message, hint


class Quit(Exception):
    """사용자가 끝내기를 골랐다. 이미 끝난 항목은 그대로 둔다."""


def size_text(number: float) -> str:
    return f"{number / 1024 ** 3:.1f}GB" if number >= 1024 ** 3 else f"{number / 1024 ** 2:.0f}MB"


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    try:
        data = json.loads((path or MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StepFailed("설치 목록 파일을 읽지 못했어요.", "GitHub에서 받은 파일의 압축을 모두 푼 뒤 다시 실행해 주세요.") from error
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise StepFailed("설치 목록 파일의 형식이 달라요.", "GitHub에서 파일을 다시 받아 주세요.")
    return data


# %% 1. 질문과 안내 (설치 창)
class Console:
    def __init__(self, read: Callable[[str], str] = input, write: Callable[[str], Any] | None = None, log_path: Path | None = None):
        self.read, self.write, self.log_path = read, write or (lambda text: print(text, flush=True)), log_path

    def note(self, text: str) -> None:
        """설치 기록에만 남긴다."""
        if self.log_path:
            with contextlib.suppress(OSError), self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(f"{time.strftime('%H:%M:%S')} {text}\n")

    def say(self, text: str = "") -> None:
        self.write(text)
        self.note(text)

    def choose(self, question: str, options: Iterable[tuple[str, str]]) -> str:
        """번호로 고른다. 잘못 입력하면 다시 묻고, 입력이 끝나면(창 닫힘 등) 동의하지 않은 것으로 보고 끝낸다."""
        rows = list(options)
        self.say("")
        self.say(question)
        for number, (_, label) in enumerate(rows, 1):
            self.say(f"  {number}. {label}")
        while True:
            try:
                answer = self.read("번호를 입력하고 Enter를 누르세요: ").strip()
            except EOFError:
                raise Quit from None
            if answer.isascii() and answer.isdigit() and 1 <= int(answer) <= len(rows):
                self.note(f"선택: {rows[int(answer) - 1][1]}")
                return rows[int(answer) - 1][0]
            self.say(f"1부터 {len(rows)} 사이의 번호를 입력해 주세요.")

    def agree(self, title: str, reason: str, details: Iterable[tuple[str, str]], verified: Iterable[str] | None = None) -> bool:
        """이유·버전·출처·크기·바뀌는 것을 보여 주고 동의를 받는다."""
        self.say("")
        self.say(f"[동의 필요] {title}")
        self.say(f"  이유: {reason}")
        for name, value in details:
            self.say(f"  {name}: {value}")
        if verified is not None:
            places = list(verified)
            self.say("  확인 상태: " + (", ".join(places) + "에서 확인한 조합" if places else "아직 실제로 확인되지 않은 후보 조합"))
        return self.choose("진행할까요?", [("yes", "예, 진행합니다"), ("no", "아니요")]) == "yes"


# %% 2. 프로그램 실행과 다운로드
# 핵심 요약: 실행한 프로그램은 Job에 넣어, 취소하거나 설치 창을 닫으면 자식까지 함께 끝낸다.
def clean_env() -> dict[str, str]:
    """설치용 프로세스에만 줄 환경변수. 다른 Python의 설정이나 사용자 폴더의 패키지가 섞이지 않게 한다."""
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"}}
    env.update({"PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
    return env


def run_program(command: list[str], *, env: Mapping[str, str] | None = None, on_line: Callable[[str], None] | None = None,
                on_wait: Callable[[int], None] | None = None) -> tuple[int, list[str]]:
    """(종료 코드, 출력 줄). 명령은 인자 목록으로만 넘긴다. 취소하면 자식까지 끝낸 뒤 예외를 다시 낸다."""
    job, lines, inbox = rt.Job(), [], queue.Queue()
    proc: subprocess.Popen | None = None
    reader: threading.Thread | None = None
    try:
        proc = rt.start_in_job(job, command, env=dict(clean_env() if env is None else env), cwd=str(ROOT), stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")

        def read() -> None:
            for line in proc.stdout or ():
                inbox.put(line.rstrip())
            inbox.put(None)
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        begun = told = time.monotonic()
        while True:
            try:
                line = inbox.get(timeout=1)
            except queue.Empty:
                if on_wait and time.monotonic() - told >= 20:      # 큰 파일을 받는 동안 멈춘 것처럼 보이지 않게 한다
                    told = time.monotonic()
                    on_wait(int(told - begun))
                continue
            if line is None:
                break
            lines.append(line)
            told = time.monotonic()
            if on_line:
                on_line(line)
        return proc.wait(), lines
    finally:
        left = job.close()
        if proc and not left:
            proc.wait(10)
        if reader:                         # 자식이 모두 끝나 출력이 닫힌 뒤 읽기를 마치고 파이프를 정리한다(취소한 경우 포함)
            reader.join(5)
        if proc and proc.stdout and not (reader and reader.is_alive()):
            proc.stdout.close()
        if left:
            raise StepFailed("설치 중 실행한 프로그램이 끝나지 않았어요.", "컴퓨터를 다시 시작한 뒤 설치를 다시 실행해 주세요.")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if not newurl.lower().startswith("https://"):
            raise urllib.error.URLError("https가 아닌 주소로 이동")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url: str, target: Path, size: int, sha256: str, progress: Callable[[int], None] | None = None,
             opener: Any = None) -> Path:
    """정한 크기와 SHA-256이 맞을 때만 target에 둔다. 중단된 파일(.partial)은 이어받고, 값이 다르면 그 파일만 지운다."""
    if not url.lower().startswith("https://"):
        raise StepFailed("안전한 주소(https)가 아니어서 내려받지 않았어요.")
    if target.is_file() and target.stat().st_size == size and file_sha256(target) == sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    done = partial.stat().st_size if partial.exists() else 0
    if done > size:
        partial.unlink()
        done = 0
    opener = opener or urllib.request.build_opener(_HttpsOnly)
    if done < size:
        request = urllib.request.Request(url, headers={"User-Agent": "SafeMate-Installer", **({"Range": f"bytes={done}-"} if done else {})})
        try:
            with opener.open(request, timeout=60) as response:
                resumed = response.status == 206
                if resumed and not (done and str(response.headers.get("Content-Range", "")).startswith(f"bytes {done}-")):
                    partial.unlink(missing_ok=True)        # 엉뚱한 위치의 내용은 저장하지 않고, 다음에는 처음부터 받는다
                    raise StepFailed("서버가 이어받을 위치와 다른 내용을 보내 사용하지 않았어요.", "다시 시도하면 처음부터 받아요.")
                if not resumed:            # 서버가 이어받기를 지원하지 않으면 처음부터 받는다
                    done = 0
                with partial.open("ab" if resumed else "wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        done += len(chunk)
                        if done > size:
                            break
                        stream.write(chunk)
                        if progress:
                            progress(done)
        except (OSError, http.client.HTTPException) as error:
            raise StepFailed("파일을 받는 중 인터넷 연결에 문제가 생겼어요.",
                             f"연결을 확인하고 다시 시도하면 이어서 받아요. ({type(error).__name__})") from error
        if done < size:
            raise StepFailed("파일을 끝까지 받지 못했어요.", "다시 시도하면 이어서 받아요.")
    if done > size or partial.stat().st_size != size or file_sha256(partial) != sha256:
        partial.unlink(missing_ok=True)
        raise StepFailed("받은 파일이 공식 파일과 달라 사용하지 않고 지웠어요.", "다시 시도해도 같으면 설치를 멈추고 진행을 돕는 분께 알려 주세요.")
    os.replace(partial, target)
    return target


def safe_names(names: Iterable[str]) -> str | None:
    """압축 파일 안의 위험한 경로(문제가 없으면 None): 절대 경로, 상위 폴더, 드라이브, 예약 이름, 대소문자만 다른 중복"""
    reserved = {"con", "prn", "aux", "nul", *(f"{kind}{n}" for kind in ("com", "lpt") for n in range(1, 10))}
    seen: set[str] = set()
    for name in names:
        parts = PurePosixPath(name).parts
        bad = (not name or name.startswith("/") or any(c in '\\:*?"<>|' or ord(c) < 32 for c in name) or ".." in name.split("/")
               or PureWindowsPath(name).drive
               or any(part.split(".")[0].rstrip().lower() in reserved or part != part.rstrip(". ") for part in parts))
        key = name.rstrip("/").lower()
        if bad or key in seen:
            return name
        seen.add(key)
    return None


def unpack(archive: Path, target: Path) -> None:
    """안전한지 확인한 뒤 임시 폴더에 모두 풀고, 성공했을 때만 target으로 옮긴다. 이미 있는 폴더는 지우지 않는다."""
    if target.exists():
        raise StepFailed("압축을 풀 폴더가 이미 있어 덮어쓰지 않았어요.")
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)             # 이 설치 프로그램이 만든 미완성 폴더만 지운다
    try:
        with zipfile.ZipFile(archive) as bundle:
            infos = bundle.infolist()
            linked = any((info.external_attr >> 16) & 0o170000 == 0o120000 for info in infos)
            if safe_names(info.filename for info in infos) or linked or sum(info.file_size for info in infos) > MAX_UNPACKED:
                raise StepFailed("압축 파일의 구성이 안전하지 않아 풀지 않았어요.", "파일을 다시 받아 주세요.")
            bundle.extractall(partial)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        if isinstance(error, StepFailed):
            raise
        raise StepFailed("압축을 풀지 못했어요.", f"남은 공간을 확인하고 다시 시도해 주세요. ({type(error).__name__})") from error
    os.replace(partial, target)


def pull_model(port: int, model: str, progress: Callable[[int, int], None]) -> None:
    """전용 서버로 모델을 받는다. 중단해도 Ollama가 받은 만큼 보관하므로 다음에 이어받을 수 있다."""
    connection = http.client.HTTPConnection(rt.LOCAL, port, timeout=300)
    try:
        connection.request("POST", "/api/pull", body=json.dumps({"model": model, "stream": True}).encode("utf-8"),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        success = False
        while line := response.readline():
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("error"):
                raise ValueError("모델 받기 오류")
            if type(row.get("total")) is int and type(row.get("completed")) is int:
                progress(row["completed"], row["total"])
            success = row.get("status") == "success"
        if not success:
            raise ValueError("끝나기 전에 연결이 끊김")
    except http.client.HTTPException as error:
        raise ValueError(type(error).__name__) from error
    finally:
        connection.close()


# %% 3. 컴퓨터 정보와 바로가기 (Windows)
def long_paths_enabled() -> bool:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def saved_environment() -> dict[tuple[str, str], Any]:
    """저장된 사용자·시스템 환경변수 (설치 전후 비교용, 읽기만 함)"""
    import winreg
    found: dict[tuple[str, str], Any] = {}
    for label, root, path in (("사용자", winreg.HKEY_CURRENT_USER, "Environment"),
                              ("시스템", winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        with contextlib.suppress(OSError), winreg.OpenKey(root, path) as key:
            for index in range(winreg.QueryInfoKey(key)[1]):
                name, value, _ = winreg.EnumValue(key, index)
                found[(label, name)] = value
    return found


def driver_rows() -> list[str]:
    """그래픽 장치 이름과 드라이버 버전 (읽기만 함)"""
    script = "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' (' + $_.DriverVersion + ')' }"
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + script],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
                              creationflags=rt.hidden_window(), check=False)
        return [line.strip() for line in done.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


class _Guid(ctypes.Structure):
    _fields_ = [("raw", ctypes.c_ubyte * 16)]

    def __init__(self, text: str):
        super().__init__()
        self.raw[:] = uuid.UUID(text).bytes_le


def desktop_folder() -> Path:
    """Windows가 알려 주는 실제 바탕화면 위치 (OneDrive 등으로 옮긴 경우 포함)"""
    shell, ole = ctypes.WinDLL("shell32"), ctypes.WinDLL("ole32")
    shell.SHGetKnownFolderPath.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    ole.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    found = ctypes.c_wchar_p()
    code = shell.SHGetKnownFolderPath(ctypes.byref(_Guid("B4BFCC3A-DB2C-424C-B029-7FE99A87C641")), 0, None, ctypes.byref(found))
    try:
        if code != 0 or not found.value:
            raise OSError(code, "바탕화면 위치를 찾지 못함")
        return Path(found.value)
    finally:
        ole.CoTaskMemFree(found)


# IShellLinkW와 IPersistFile의 함수 순서. 유니코드 함수를 직접 쓰므로 Windows 언어와 관계없이 한글 경로를 저장할 수 있다.
_RELEASE, _QUERY = 2, 0
_LINK = {"get_dir": 8, "set_dir": 9, "get_args": 10, "set_args": 11, "get_path": 3, "set_path": 20, "set_about": 7}
_FILE = {"load": 5, "save": 6}


@contextlib.contextmanager
def _shell_link() -> Any:
    ole = ctypes.WinDLL("ole32")
    ole.CoCreateInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    ole.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]

    def call(pointer: ctypes.c_void_p, index: int, kinds: list[Any], *values: Any) -> int:
        table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        code = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *kinds)(table[index])(pointer, *values)
        if index != _RELEASE and code < 0:
            raise OSError(code, "바로가기 처리 실패")
        return code
    started = ole.CoInitializeEx(None, 2) >= 0
    link, file = ctypes.c_void_p(), ctypes.c_void_p()
    try:
        code = ole.CoCreateInstance(ctypes.byref(_Guid("00021401-0000-0000-C000-000000000046")), None, 1,
                                    ctypes.byref(_Guid("000214F9-0000-0000-C000-000000000046")), ctypes.byref(link))
        if code < 0:
            raise OSError(code, "바로가기를 만들 준비를 하지 못함")
        call(link, _QUERY, [ctypes.c_void_p, ctypes.c_void_p], ctypes.byref(_Guid("0000010B-0000-0000-C000-000000000046")),
             ctypes.byref(file))
        yield call, link, file
    finally:
        for pointer in (file, link):
            if pointer:
                call(pointer, _RELEASE, [])
        if started:
            ole.CoUninitialize()


def write_shortcut(path: Path, target: Path, arguments: str, folder: Path, about: str) -> None:
    text = ctypes.c_wchar_p
    with _shell_link() as (call, link, file):
        for name, value in (("set_path", target), ("set_args", arguments), ("set_dir", folder), ("set_about", about)):
            call(link, _LINK[name], [text], str(value))
        call(file, _FILE["save"], [text, ctypes.c_int], str(path), 1)


def read_shortcut(path: Path) -> dict[str, str]:
    """바로가기의 {"target", "arguments", "folder"}. 대상을 찾아 나서거나 고치지 않고 저장된 값만 읽는다."""
    with _shell_link() as (call, link, file):
        call(file, _FILE["load"], [ctypes.c_wchar_p, ctypes.c_uint32], str(path), 0)
        target, arguments, folder = (ctypes.create_unicode_buffer(2048) for _ in range(3))
        raw_path = 4
        call(link, _LINK["get_path"], [ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32], target, 2048, None, raw_path)
        call(link, _LINK["get_args"], [ctypes.c_wchar_p, ctypes.c_int], arguments, 2048)
        call(link, _LINK["get_dir"], [ctypes.c_wchar_p, ctypes.c_int], folder, 2048)
        return {"target": target.value, "arguments": arguments.value, "folder": folder.value}


def shortcut_values(root: Path) -> dict[str, str]:
    """바탕화면에서 실행할 값: 콘솔 없는 화면 환경의 python으로 실행기를 시작한다."""
    return {"target": str(root / UI_ENV / "Scripts" / "pythonw.exe"), "arguments": f'"{root / "safemate_launcher.py"}"',
            "folder": str(root)}


def same_shortcut(found: Mapping[str, str], wanted: Mapping[str, str]) -> bool:
    return all(os.path.normcase(found[key]) == os.path.normcase(wanted[key]) for key in wanted)


def place_shortcut(desktop: Path, name: str, wanted: Mapping[str, str]) -> Path:
    """임시 이름으로 만들어 값을 다시 확인한 뒤 옮긴다. 같은 이름이 있으면 덮어쓰지 않고 FileExistsError를 낸다."""
    final, temporary = desktop / f"{name}.lnk", desktop / f".safemate_{uuid.uuid4().hex[:8]}.lnk"
    try:
        write_shortcut(temporary, Path(wanted["target"]), wanted["arguments"], Path(wanted["folder"]), "SafeMate 실행")
        if not same_shortcut(read_shortcut(temporary), wanted):
            raise StepFailed("바로가기에 저장된 값이 설치 위치와 달라요.", "설치를 다시 실행해 주세요.")
        os.rename(temporary, final)        # Windows에서는 같은 이름이 있으면 실패하므로 덮어쓰지 않는다
    finally:
        temporary.unlink(missing_ok=True)
    return final


# %% 4. 가상환경 안에서 확인하는 기능 (--probe)
# 핵심 요약: 각 가상환경의 python으로 이 파일을 다시 실행해 확인하고, 결과를 JSON 한 줄로 받는다.
def read_pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            match = re.fullmatch(r"([A-Za-z0-9._-]+)==([A-Za-z0-9._+!-]+)", line)
            if not match:
                raise ValueError(f"잠금 파일 형식 오류: {line[:60]}")
            pins[match[1]] = match[2]
    return pins


def probe_packages(lock: str) -> dict[str, Any]:
    """잠금 파일과 설치된 버전을 비교한다(아무것도 설치하지 않음)."""
    import importlib.metadata as metadata
    missing, different = [], []
    for name, wanted in read_pins(Path(lock)).items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if found != wanted:
            different.append(f"{name} {found} (필요 {wanted})")
    try:
        torch = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch = None
    return {"python": platform.python_version(), "missing": missing, "different": different, "torch": torch}


def probe_torch(device: str) -> dict[str, Any]:
    """지정한 장치로 텐서를 실제로 계산한다. 다른 장치로 바꾸지 않는다."""
    import device_utils as du
    result = du.select_torch_device(device)
    return {"ok": result.get("ok") is True and result.get("selected") == device, "selected": result.get("selected"),
            "device": result.get("device"), "error": result.get("error"), "torch": result.get("torch")}


def probe_minilm(manifest_path: str, fetch: bool = False) -> dict[str, Any]:
    """고정한 리비전의 MiniLM 파일이 캐시에 있는지 확인한다. fetch일 때만 필요한 파일을 받는다(로그인 정보를 쓰지 않음)."""
    entry = load_manifest(Path(manifest_path))["minilm"]
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    if fetch:
        snapshot_download(entry["repo"], revision=entry["revision"], allow_patterns=entry["files"], token=False)
    found = {name: try_to_load_from_cache(entry["repo"], name, revision=entry["revision"]) for name in entry["files"]}
    missing = [name for name, path in found.items() if not isinstance(path, str) or not Path(path).is_file()]
    model = found.get("model.safetensors")
    matched = "model.safetensors" not in missing and isinstance(model, str) and file_sha256(Path(model)) == entry["model_sha256"]
    return {"missing": missing, "hash_ok": matched}


def probe_rag(device: str) -> dict[str, Any]:
    """오프라인에서 임베딩(G5)을 계산하고 A·B 색인을 준비한다. 색인이 이미 맞으면 다시 만들지 않는다."""
    import device_utils as du
    import living_rag
    import safety_rag
    selection = du.select_embedding_device(device)
    details = selection.get("details") or {}
    facts = {"requested": selection.get("requested"), "selected": selection.get("selected"),
             "details": {key: details.get(key) if key == "dimensions" else str(details.get(key))
                         for key in ("weights", "token_input", "token_output", "embedding", "dimensions")}}
    if not selection.get("ok"):
        return {"embedding": facts, "a": None, "b": None, "error": selection.get("error")}
    index = safety_rag.prepare_safety_index(device)
    living = living_rag.index_summary(living_rag.prepare_living_index(device))
    return {"embedding": facts, "a": str(index.device.get("weights")), "b": str(living.get("device")), "error": None}


def run_probe(args: list[str]) -> int:
    kind, rest = args[0], args[1:]
    work = {"packages": probe_packages, "torch": probe_torch, "minilm": probe_minilm, "rag": probe_rag,
            "minilm-download": lambda path: probe_minilm(path, fetch=True)}[kind]
    try:
        result = {"done": True, **work(*rest)}
    except Exception as error:  # noqa: BLE001 - 오류 종류만 알리고, 자세한 내용은 설치 기록에 남는다
        import traceback
        traceback.print_exc()
        result = {"done": False, "error": f"{type(error).__name__}: {error}"[:300]}
    print(PROBE_MARK + json.dumps(result, ensure_ascii=True), flush=True)
    return 0


# %% 5. 설치 순서
# 핵심 요약: 테스트에서 가짜 부품으로 바꿀 수 있게 외부 작업을 한곳에 모은다.
@dataclass
class Tools:
    run: Callable[..., tuple[int, list[str]]] = run_program
    download: Callable[..., Path] = download
    unpack: Callable[[Path, Path], None] = unpack
    pull: Callable[..., None] = pull_model
    gpu_names: Callable[[], list[str]] = rt.gpu_names
    drivers: Callable[[], list[str]] = driver_rows
    free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free
    long_paths: Callable[[], bool] = long_paths_enabled
    environment: Callable[[], dict[Any, Any]] = saved_environment
    inspect_existing: Callable[[], dict[str, Any]] = rt.inspect_existing
    find_ollama: Callable[[Mapping[str, str]], Path | None] = rt.find_ollama
    make_server: Callable[..., Any] = rt.DedicatedOllama
    check_model: Callable[..., Any] = rt.check_model
    verify: Callable[[Any], dict[str, Any]] = rt.verify_llm
    record: Callable[[dict[str, Any], str], None] = rt.record_check
    desktop: Callable[[], Path] = desktop_folder
    instance: Callable[[], Any] = rt.SingleInstance


class Installer:
    def __init__(self, console: Console, manifest: Mapping[str, Any], *, root: Path = ROOT, tools: Tools | None = None):
        self.console, self.manifest, self.root, self.tools = console, manifest, root, tools or Tools()
        self.profile: str | None = None
        self.server: Any = None
        self.existing: dict[str, Any] = {}
        self.embedding: dict[str, Any] | None = None
        self.gpu = "확인하지 않음"
        self.results: list[tuple[str, str]] = []
        self.hold = root / ".safemate"
        self.settings_path = self.hold / "runtime" / "settings.json"

    # %% 5-1. 전체 흐름
    def run(self) -> int:
        steps: list[tuple[str, Callable[[], str]]] = [
            ("컴퓨터와 설치 위치", self.check_computer), ("Python", self.check_python), ("그래픽 장치", self.choose_device),
            ("필요한 항목과 남은 공간", self.survey),
            (ENV_WORDS[UI_ENV], lambda: self.ensure_env(UI_ENV)), (ENV_WORDS[BACKEND_ENV], lambda: self.ensure_env(BACKEND_ENV)),
            ("Ollama", self.ensure_ollama), ("AI 모델(Qwen)", self.ensure_qwen), ("임베딩 모델(MiniLM)", self.ensure_minilm),
            ("RAG 자료와 색인", self.prepare_rag), ("GPU 추론", self.check_gpu), ("바탕화면 바로가기", self.make_shortcut)]
        say, code = self.console.say, 1
        before = self.tools.environment()
        instance = self.tools.instance()       # 실행 중인 SafeMate나 다른 설치와 겹치지 않게 같은 잠금을 쓴다
        try:
            if not instance.first:
                say("SafeMate나 다른 설치가 실행 중이에요. 먼저 종료한 뒤 다시 실행해 주세요. 아무것도 바꾸지 않았어요.")
                return 1
            for number, (title, work) in enumerate(steps, 1):
                say("")
                say(f"[{number}/{len(steps)}] {title}")
                self.results.append((title, self._attempt(title, work)))
                say(f"  → {self.results[-1][1]}")
            code = 0
        except (Quit, KeyboardInterrupt):
            say("")
            say("설치를 멈췄어요. 끝난 항목은 그대로 두었고, 다시 실행하면 이어서 진행해요.")
        finally:
            left = self._stop_server()
            instance.release()
            if left:
                say("설치 중 시작한 AI 서버가 아직 끝나지 않았어요. 컴퓨터를 다시 시작한 뒤 확인해 주세요.")
                code = 1
            self._summary(before, code)
        return code

    def _attempt(self, title: str, work: Callable[[], str]) -> str:
        """실패하면 원인을 보여 주고 다시 시도하거나 끝낸다. 같은 작업을 자동으로 반복하지 않는다."""
        while True:
            try:
                return work()
            except (StepFailed, rt.RuntimeProblem) as error:
                problem, hint = error.message, error.hint
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.console.note(f"오류 {type(error).__name__}: {error}")
                problem, hint = f"처리하는 중 문제가 생겼어요. ({type(error).__name__})", "설치 기록을 확인한 뒤 다시 시도해 주세요."
            self.console.say(f"  문제: {problem}")
            if hint:
                self.console.say(f"  해결 방법: {hint}")
            if self.console.choose(f"'{title}' 단계를 어떻게 할까요?", [("retry", "다시 시도"), ("quit", "설치 끝내기")]) == "quit":
                raise Quit

    def _summary(self, before: Mapping[Any, Any], code: int) -> None:
        say = self.console.say
        say("")
        say("===== 설치 결과 =====")
        for title, result in self.results:
            say(f"  {title}: {result}")
        say(f"  GPU 추론 상태: {self.gpu}")
        after = self.tools.environment()
        changed = sorted({f"{key[0]} {key[1]}" for key in set(before) | set(after) if before.get(key) != after.get(key)})
        say("  저장된 환경변수: " + (f"바뀜 → {', '.join(changed)}" if changed else "바뀐 것 없음"))
        if code == 0:
            say("설치를 마쳤어요. 설치 완료와 GPU 추론 확인은 서로 다른 결과예요. 위의 GPU 추론 상태를 확인해 주세요.")

    def _need(self, agreed: bool, what: str) -> None:
        if not agreed:
            self.console.say(f"{what} 진행하지 않았어요. 이 항목은 바꾸지 않았어요.")
            raise Quit

    # %% 5-2. 컴퓨터·Python·장치·공간
    def check_computer(self) -> str:
        if os.name != "nt" or platform.machine().upper() not in ("AMD64", "X86_64"):
            raise StepFailed("이 설치 프로그램은 64비트 Windows(x64)용이에요.", "다른 환경은 README의 실행 방법을 확인해 주세요.")
        if sys.getwindowsversion().build < MIN_BUILD:
            raise StepFailed("Windows 버전이 낮아요.", "Windows 10 22H2 이상으로 업데이트해 주세요.")
        root = os.path.normcase(str(self.root))

        def inside(*names: str) -> bool:
            places = [os.path.normcase(os.environ[name]) for name in names if os.environ.get(name)]
            return any(root == place or root.startswith(place.rstrip("\\") + "\\") for place in places)
        if inside("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "SystemRoot"):
            raise StepFailed("관리자 권한이 필요한 폴더에 있어요.", "SafeMate 폴더를 문서처럼 쓰기 쉬운 위치로 옮긴 뒤 다시 실행해 주세요.")
        if len(str(self.root)) + 1 + LONGEST_INSIDE > MAX_PATH and not self.tools.long_paths():
            raise StepFailed(f"설치 폴더의 경로가 너무 길어요({len(str(self.root))}자).", "C:\\SafeMate처럼 짧은 위치로 옮긴 뒤 다시 실행해 주세요.")
        try:
            with tempfile.TemporaryFile(dir=self.root):
                pass
        except OSError as error:
            raise StepFailed("이 폴더에 파일을 쓸 수 없어요.", "쓰기 권한이 있는 위치로 옮긴 뒤 다시 실행해 주세요.") from error
        if inside("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            self._need(self.console.choose("OneDrive 폴더예요. 큰 설치 파일이 동기화되어 느려지거나 오류가 날 수 있어요.",
                                           [("no", "설치를 끝내고 다른 위치로 옮기기(추천)"), ("yes", "그대로 계속")]) == "yes", "설치를")
        return f"문제 없음 (경로 {len(str(self.root))}자)"

    def check_python(self) -> str:
        try:
            import ensurepip  # noqa: F401
            import tkinter  # noqa: F401
            import venv  # noqa: F401
        except ImportError as error:
            raise StepFailed(f"Python에 필요한 기능이 없어요. ({error.name})", "install_safemate.cmd로 다시 시작해 주세요.") from error
        if sys.version_info[:2] != PYTHON_WANTED or sys.maxsize <= 2 ** 32 or sys.prefix != sys.base_prefix:
            raise StepFailed("가상환경이 아닌 64비트 Python 3.14로 실행해야 해요.", "install_safemate.cmd로 다시 시작해 주세요.")
        version = platform.python_version()
        known = version == self.manifest["python"]["version"]
        return f"Python {version} 사용" + ("" if known else " (SafeMate에서 아직 확인하지 않은 세부 버전)")

    def choose_device(self) -> str:
        """장치 이름은 시도할 방법을 고르는 데만 쓴다. GPU가 없으면 CPU를 자동으로 고르지 않는다."""
        for row in self.tools.drivers():
            self.console.say(f"  장치: {row}")
        self.profile = rt.pick_profile(self.tools.gpu_names())
        if self.profile is None:
            choice = self.console.choose("SafeMate가 사용할 수 있는 GPU(NVIDIA, Intel Arc)를 찾지 못했어요. 드라이버는 자동으로 설치하지 않아요.",
                                         [("quit", "설치 끝내기(드라이버 확인)"), ("cpu", "CPU로 설치(느림, 확인되지 않은 환경)")])
            if choice == "quit":
                raise Quit
            self.profile = "cpu"
        return f"{PROFILE_WORDS[self.profile]} 방식으로 준비 (실제 사용 여부는 뒤에서 확인)"

    def survey(self) -> str:
        """바꾸지 않고 상태를 확인해 필요한 항목과 공간을 보여 준다."""
        needs: list[tuple[str, int]] = []
        backend = self.manifest["torch"][self.profile]
        for name, size in ((UI_ENV, self.manifest["ui"]["installed_bytes"]), (BACKEND_ENV, backend["installed_bytes"])):
            state, detail = self.inspect_env(name)
            self.console.say(f"  {ENV_WORDS[name]}: {detail}")
            if state != "ok":
                needs.append((ENV_WORDS[name], size))
        exe = self.tools.find_ollama(self.settings())
        self.console.say(f"  Ollama: {'설치되어 있음(호환성은 뒤에서 확인)' if exe else '없음'}")
        if not exe:
            entry = self.manifest["ollama"]
            needs.append(("Ollama", entry["download_bytes"] + entry["installed_bytes"]))
        if not self.model_seems_present():
            needs.append(("AI 모델(있으면 다시 받지 않음)", self.manifest["qwen"]["download_bytes"]))
        required = sum(size for _, size in needs) + SPARE_BYTES if needs else 0
        for name, size in needs:
            self.console.say(f"  필요한 공간(예상): {name} 약 {size_text(size)}")
        free = self.tools.free_bytes(self.root)
        if free < required:
            raise StepFailed(f"남은 공간이 부족해요. (예상 {size_text(required)} 필요, {size_text(free)} 남음)", "공간을 비운 뒤 다시 시도해 주세요.")
        return f"남은 공간 {size_text(free)}" + (f", 예상 필요 공간 {size_text(required)}" if needs else ", 새로 설치할 큰 항목 없음")

    def settings(self) -> dict[str, str]:
        return rt.load_settings(self.settings_path)

    def save_setting(self, key: str, value: str) -> None:
        """실행 설정은 .safemate 안의 파일에만 저장한다(환경변수를 바꾸지 않음)."""
        data = {**self.settings(), key: value}
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.settings_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, self.settings_path)

    def model_folder(self) -> Path:
        chosen = self.settings().get("models_dir") or os.environ.get("OLLAMA_MODELS")
        return Path(chosen) if chosen else Path.home() / ".ollama" / "models"

    def model_seems_present(self) -> bool:
        """공간을 어림할 때만 쓴다. 실제 모델 확인은 전용 서버와 식별값으로 한다."""
        name, _, tag = self.manifest["qwen"]["name"].partition(":")
        return (self.model_folder() / "manifests" / "registry.ollama.ai" / "library" / name / tag).is_file()

    # %% 5-3. 가상환경
    def env_python(self, name: str) -> Path:
        return self.root / name / "Scripts" / "python.exe"

    def probe(self, name: str, *args: str, offline: bool = True) -> dict[str, Any]:
        """가상환경의 python으로 확인한다. 결과 줄이 없으면 실패로 본다."""
        env = clean_env()
        if offline:
            env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        else:                              # 동의한 다운로드에서는 상속된 오프라인 설정과 로그인 정보를 쓰지 않는다
            env = {k: v for k, v in env.items() if k.upper() not in {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN",
                                                                     "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT"}}
        code, lines = self.tools.run([str(self.env_python(name)), str(self.root / "safemate_install.py"), "--probe", *args],
                                     env=env, on_line=self.console.note, on_wait=self._still_working)
        for line in reversed(lines):
            if line.startswith(PROBE_MARK):
                with contextlib.suppress(ValueError):
                    result = json.loads(line[len(PROBE_MARK):])
                    if code == 0 and isinstance(result, dict) and result.get("done") is True:
                        return result
                    return {"done": False, "error": result.get("error") if isinstance(result, dict) else None}
        return {"done": False, "error": f"종료 코드 {code}"}

    def _still_working(self, seconds: int) -> None:
        self.console.say(f"  계속 진행하고 있어요. ({seconds}초)")

    def inspect_env(self, name: str) -> tuple[str, str]:
        """(상태, 설명). 상태: ok · missing(없음) · unfinished(설치 중단) · different(버전 다름) · broken(실행 안 됨). 바꾸지 않는다."""
        folder = self.root / name
        if not folder.exists():
            return "missing", "없음"
        if (folder / rt.INSTALLING_MARK).exists():
            return "unfinished", "앞의 설치가 끝나지 않음"
        if not self.env_python(name).is_file():
            return "broken", "Python을 찾을 수 없음(폴더를 옮겼거나 파일이 없음)"
        lock = self.manifest["ui" if name == UI_ENV else "backend"]["lock"]
        found = self.probe(name, "packages", str(self.root / lock))
        if not found["done"]:
            return "broken", "실행되지 않음(Python이 바뀌었거나 폴더를 옮겼을 수 있음)"
        wrong = [f"{item} 없음" for item in found["missing"]] + found["different"]
        if not str(found["python"]).startswith("{}.{}.".format(*PYTHON_WANTED)):
            wrong.append(f"Python {found['python']}")
        if name == BACKEND_ENV:
            wanted = self.manifest["torch"][self.profile]["version"]
            if found["torch"] != wanted:
                wrong.append(f"torch {found['torch']} (필요 {wanted})")
        if wrong:
            return "different", "확인된 버전과 다름: " + ", ".join(wrong[:4]) + (f" 외 {len(wrong) - 4}개" if len(wrong) > 4 else "")
        code, _ = self.tools.run([str(self.env_python(name)), "-m", "pip", "check"], on_line=self.console.note)
        if code != 0:
            return "different", "패키지 사이의 버전이 맞지 않음(pip check)"
        return "ok", "정상(다시 설치하지 않음)"

    def ensure_env(self, name: str) -> str:
        word = ENV_WORDS[name]
        state, detail = self.inspect_env(name)
        if state == "ok":
            if name == BACKEND_ENV:
                self.check_torch()
            return "기존 환경을 그대로 사용"
        # 1. 이유와 바뀌는 것을 알리고 동의를 받는다. 기존 폴더는 지우지 않고 보관한다.
        usable = state == "unfinished" and self.env_python(name).is_file()
        details = [("현재 상태", detail), ("설치 위치", f"SafeMate 폴더 안의 {name}")]
        verified = list(self.manifest["ui" if name == UI_ENV else "backend"]["verified_on"])
        if name == UI_ENV:
            details += [("버전", "requirements-ui.lock.txt에 적힌 버전"), ("출처", "PyPI (https://pypi.org)"),
                        ("크기(예상)", f"약 {size_text(self.manifest['ui']['download_bytes'])}를 받고, 설치 후 약 "
                                      f"{size_text(self.manifest['ui']['installed_bytes'])}")]
        else:
            torch = self.manifest["torch"][self.profile]
            verified = list(torch["verified_on"])
            receive = torch["download_bytes"] + torch["extra_download_bytes"] + self.manifest["backend"]["download_bytes"]
            details += [("버전", f"PyTorch {torch['version']}, 나머지는 requirements-backend.lock.txt에 적힌 버전"),
                        ("출처", f"{torch['index']}, PyPI (https://pypi.org)"),
                        ("크기(예상)", f"약 {size_text(receive)}를 받고, 설치 후 약 {size_text(torch['installed_bytes'])}")]
        if usable:
            details.append(("기존 폴더", "중단된 설치를 이어서 진행"))
        elif state != "missing":
            details.append(("기존 폴더", ".safemate/old_envs로 옮겨 보관(지우지 않음)"))
        self._need(self.console.agree(f"{word} 설치", "SafeMate를 실행하는 데 필요해요.", details, verified), f"{word} 설치를")
        if not usable and state != "missing":
            self.keep_old(name)
        # 2. 완료 표시가 없는 동안에는 실행기가 이 환경을 쓰지 않는다.
        self.build_env(name)
        state, detail = self.inspect_env(name)
        if state != "ok":
            (self.root / name / rt.INSTALLING_MARK).write_text("", encoding="utf-8")
            raise StepFailed(f"{word}을 설치했지만 확인을 통과하지 못했어요. ({detail})", "다시 시도하거나 진행을 돕는 분께 알려 주세요.")
        if name == BACKEND_ENV:
            self.check_torch()
        return "새로 설치하고 확인함"

    def keep_old(self, name: str) -> None:
        place = self.hold / "old_envs"
        place.mkdir(parents=True, exist_ok=True)
        target = place / f"{name.lstrip('.')}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        try:
            os.rename(self.root / name, target)
        except OSError as error:
            raise StepFailed("기존 환경을 보관할 수 없어 바꾸지 않았어요.", "SafeMate와 이 폴더를 쓰는 프로그램을 닫고 다시 시도해 주세요.") from error
        self.console.say(f"  기존 환경을 보관했어요: .safemate/old_envs/{target.name}")

    def build_env(self, name: str) -> None:
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        mark = folder / rt.INSTALLING_MARK
        mark.write_text("", encoding="utf-8")
        if not self.env_python(name).is_file():
            self.command([sys.executable, "-m", "venv", str(folder)], "가상환경을 만들지 못했어요.")
        # pip의 개인 설정은 쓰지 않고, 정해 둔 공식 주소에서만 받는다(PyTorch와 PyPI를 한 번에 섞지 않음).
        pip = [str(self.env_python(name)), "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input", "install", "--prefer-binary"]
        if name == UI_ENV:
            entry = self.manifest["ui"]
            self.command([*pip, "--index-url", entry["source"], "-r", str(self.root / entry["lock"])], "화면 패키지를 설치하지 못했어요.")
        else:
            entry, torch = self.manifest["backend"], self.manifest["torch"][self.profile]
            self.command([*pip, "--index-url", torch["index"], f"torch=={torch['version']}"], "PyTorch를 설치하지 못했어요.")
            self.command([*pip, "--index-url", entry["source"], "-r", str(self.root / entry["requirements"]),
                          "-c", str(self.root / entry["lock"])], "백엔드 패키지를 설치하지 못했어요.")
        self.command([str(self.env_python(name)), "-m", "pip", "check"], "설치한 패키지의 버전이 서로 맞지 않아요.")
        mark.unlink()

    def command(self, command: list[str], failure: str) -> None:
        """진행 상황 중 큰 항목만 보여 주고, 전체 출력은 설치 기록에 남긴다."""
        def line_seen(line: str) -> None:
            self.console.note(line)
            if line.strip().startswith(("Downloading", "Installing collected", "Successfully", "ERROR")):
                self.console.write("  " + line.strip()[:110])
        code, _ = self.tools.run(command, on_line=line_seen, on_wait=self._still_working)
        if code != 0:
            raise StepFailed(failure, "인터넷 연결과 남은 공간을 확인해 주세요. 다시 시도하면 이어서 진행하고, 다른 버전으로 바꾸지 않아요.")

    def check_torch(self) -> None:
        device = rt.EMBEDDING_DEVICE[self.profile]
        found = self.probe(BACKEND_ENV, "torch", device)
        if not found["done"] or not found.get("ok"):
            raise StepFailed(f"PyTorch가 {device} 장치로 계산하지 못했어요.",
                             "그래픽 드라이버를 공식 사이트에서 업데이트한 뒤 다시 시도해 주세요. 다른 버전이나 CPU로 바꾸지 않았어요.")
        self.console.say(f"  PyTorch 실제 계산 확인: {found.get('device')}")

    # %% 5-4. Ollama와 모델
    def start_server(self, exe: Path) -> None:
        self._stop_server(strict=True)
        server = self.tools.make_server(exe, self.profile, models_dir=self.settings().get("models_dir"))
        self.server = server
        server.start()
        if self.profile == "cpu":
            return
        # 장치 이름이 로그에 나올 때까지 기다린다. 실제 GPU 추론은 뒤에서 따로 확인한다.
        wanted, end = rt.LOG_LIBRARY[self.profile], time.monotonic() + 20
        while wanted not in rt.log_facts(server.log_text(), "")["libraries"]:
            if time.monotonic() >= end or not server.alive:
                raise StepFailed(f"Ollama가 {PROFILE_WORDS[self.profile]} 장치를 찾지 못했어요.", "그래픽 드라이버를 확인해 주세요. CPU로 바꾸지 않았어요.")
            time.sleep(0.5)

    def _stop_server(self, strict: bool = False) -> set[int]:
        server, self.server = self.server, None
        left = server.stop() if server else set()
        if left and strict:
            raise StepFailed("앞에서 시작한 AI 서버가 아직 끝나지 않았어요.", "잠시 뒤 다시 시도해 주세요.")
        return left

    def ensure_ollama(self) -> str:
        """이미 설치된 Ollama를 먼저 시험한다. 없거나 호환되지 않을 때만 동의를 받아 SafeMate 폴더에 따로 받는다."""
        self.existing = self.tools.inspect_existing()
        if self.existing.get("running"):
            self.console.say("  이미 켜져 있는 Ollama는 그대로 두고 사용하지 않아요.")
        exe = self.tools.find_ollama(self.settings())
        if exe:
            try:
                self.start_server(exe)
                return f"기존 Ollama {self.server.version or '(버전 미확인)'} 사용"
            except (StepFailed, rt.RuntimeProblem) as error:
                self._stop_server(strict=True)
                self.console.say(f"  문제: {error.message} {error.hint}".rstrip())
                own = self.hold / "runtime" / "ollama"
                if exe.is_relative_to(own):
                    raise StepFailed("SafeMate가 받은 Ollama를 실행하지 못했어요.", "그래픽 드라이버를 확인한 뒤 다시 시도해 주세요.") from error
                choice = self.console.choose("기존 Ollama로 시작하지 못했어요. 기존 설치는 바꾸지 않아요.",
                                             [("retry", "드라이버 등을 확인한 뒤 다시 시도"), ("new", "SafeMate 전용 Ollama를 따로 받기"), ("quit", "설치 끝내기")])
                if choice == "quit":
                    raise Quit from None
                if choice == "retry":
                    return self.ensure_ollama()
        self.start_server(self.fetch_ollama())
        return f"SafeMate 전용 Ollama {self.server.version or ''} 설치".rstrip()

    def fetch_ollama(self) -> Path:
        entry, home = self.manifest["ollama"], self.hold / "runtime"
        folder, exe = home / "ollama", home / "ollama" / "ollama.exe"
        if not exe.is_file():
            self._need(self.console.agree("SafeMate 전용 Ollama 받기", "AI 답변 서버를 실행하는 데 필요해요.", [
                ("버전", entry["version"]), ("출처", entry["url"]),
                ("크기", f"{size_text(entry['download_bytes'])}를 받고, 압축을 풀면 약 {size_text(entry['installed_bytes'])}(예상)"),
                ("확인 방법", "공식 파일 크기와 SHA-256"),
                ("바뀌는 것", "SafeMate 폴더의 .safemate/runtime/ollama만 사용(PATH·시작 프로그램은 바꾸지 않음)")],
                entry["verified_on"][self.profile]),        # 다른 장치에서 확인한 결과를 이 장치의 결과로 보여 주지 않는다
                "Ollama 받기를")
            archive = self.tools.download(entry["url"], home / "downloads" / f"ollama-{entry['version']}.zip", entry["download_bytes"],
                                          entry["sha256"], self._progress(entry["download_bytes"]))
            if folder.exists():
                raise StepFailed("이전에 받은 Ollama 폴더가 완전하지 않아요.", ".safemate/runtime/ollama 폴더를 다른 곳으로 옮긴 뒤 다시 시도해 주세요.")
            self.tools.unpack(archive, folder)
            if not exe.is_file():
                raise StepFailed("받은 파일에서 Ollama 실행 파일을 찾지 못했어요.", "설치를 끝내고 진행을 돕는 분께 알려 주세요.")
            archive.unlink(missing_ok=True)    # 다 푼 압축 파일(1.7GB)은 남겨 두지 않는다
        if self.profile == "intel_arc" and not (folder / "lib" / "ollama" / "vulkan").is_dir():
            raise StepFailed("이 Ollama 파일에는 Intel Arc용 Vulkan이 없어요.",
                             "공식 설치 프로그램을 쓸 수 있지만 사용자 PATH와 시작 프로그램이 바뀔 수 있어요. 진행을 돕는 분과 상의해 주세요.")
        self.save_setting("ollama_exe", str(exe))
        return exe

    def _progress(self, total: int) -> Callable[[int], None]:
        shown = [-10]

        def update(done: int) -> None:
            percent = int(done * 100 / total) if total else 0
            if percent >= shown[0] + 10:
                shown[0] = percent
                self.console.say(f"  {percent}% ({size_text(done)} / {size_text(total)})")
        return update

    def ensure_qwen(self) -> str:
        """기존 모델을 먼저 쓴다. 없으면 다른 폴더를 먼저 묻고, 동의했을 때만 받는다. 식별값이 다르면 바꾸지 않고 멈춘다."""
        if not self.server or not self.server.alive:
            exe = self.tools.find_ollama(self.settings())
            if not exe:
                raise StepFailed("Ollama를 찾지 못했어요.", "설치를 다시 실행해 주세요.")
            self.start_server(exe)
        while True:
            try:
                self.tools.check_model(self.server.port, self.existing)
                return "기존 모델 사용(식별값 확인)"
            except rt.RuntimeProblem as problem:
                if problem.code not in ("SM-21", "SM-22"):
                    raise
                self.console.say(f"  {problem.message}")
            entry = self.manifest["qwen"]
            choice = self.console.choose("다른 폴더에 이미 Ollama 모델이 있나요? 있으면 다시 받지 않아도 돼요.",
                                         [("folder", "모델 폴더 위치 입력"), ("pull", "없음, 새로 받기"), ("quit", "설치 끝내기")])
            if choice == "quit":
                raise Quit
            if choice == "folder":
                self.use_model_folder()
                continue
            self._need(self.console.agree("AI 모델 받기", "질문에 답하는 로컬 AI 모델이에요. 무료이고 이 컴퓨터에서만 실행돼요.", [
                ("모델", entry["name"]), ("출처", entry["source"]), ("크기", size_text(entry["download_bytes"])),
                ("확인 방법", "SafeMate에서 확인한 모델 식별값"), ("저장 위치", str(self.model_folder()))]), "모델 받기를")
            shown: dict[int, Callable[[int], None]] = {}
            try:
                self.tools.pull(self.server.port, entry["name"],
                                lambda done, total: shown.setdefault(total, self._progress(total))(done))
            except (OSError, ValueError) as error:
                raise StepFailed("AI 모델을 받지 못했어요.", f"인터넷 연결과 남은 공간을 확인해 주세요. 다시 시도하면 이어서 받아요. ({type(error).__name__})") from error
            self.tools.check_model(self.server.port)
            return "새로 받고 식별값을 확인함"

    def use_model_folder(self) -> None:
        """사용자가 알려 준 기존 모델 폴더를 쓴다. 파일을 복사하거나 옮기지 않고, 그 폴더에 모델이 있을 때만 저장한다."""
        try:
            text = self.console.read("모델 폴더 위치(manifests 폴더가 들어 있는 곳): ").strip().strip('"')
        except EOFError:
            raise Quit from None
        folder = Path(text)
        if not text or not folder.is_absolute() or not (folder / "manifests").is_dir() or not (folder / "blobs").is_dir():
            self.console.say("  그 위치에는 Ollama 모델 폴더(manifests, blobs)가 없어요. 바꾸지 않았어요.")
            return
        exe, old = self.server.exe, self.settings()
        self._stop_server(strict=True)
        self.save_setting("models_dir", str(folder))
        self.start_server(exe)
        try:
            self.tools.check_model(self.server.port)
        except rt.RuntimeProblem as problem:
            self.console.say(f"  {problem.message} 이 폴더는 사용하지 않아요.")
            self._stop_server(strict=True)
            os.replace(self._write_settings(old), self.settings_path)
            self.start_server(exe)

    def _write_settings(self, data: Mapping[str, str]) -> Path:
        temporary = self.settings_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(data), ensure_ascii=False, indent=1), encoding="utf-8")
        return temporary

    # %% 5-5. 임베딩·RAG·GPU
    def ensure_minilm(self) -> str:
        entry = self.manifest["minilm"]
        found = self.probe(BACKEND_ENV, "minilm", str(self.root / MANIFEST.name))
        if found["done"] and not found["missing"]:
            if found["hash_ok"]:
                return "기존 모델 사용(공식 SHA-256 확인)"
            raise StepFailed("저장된 임베딩 모델이 공식 파일과 달라 사용하지 않았어요.", "모델 파일을 바꾸지 않았어요. 진행을 돕는 분께 알려 주세요.")
        if not found["done"]:
            raise StepFailed("임베딩 모델을 확인하지 못했어요.", "백엔드 실행 환경을 확인한 뒤 다시 시도해 주세요.")
        self._need(self.console.agree("임베딩 모델 받기", "안내 자료를 찾는 데 쓰는 무료 로컬 모델이에요.", [
            ("모델", entry["repo"]), ("리비전", entry["revision"]), ("출처", entry["source"]), ("크기", size_text(entry["download_bytes"])),
            ("확인 방법", "공식 SHA-256")]), "임베딩 모델 받기를")
        found = self.probe(BACKEND_ENV, "minilm-download", str(self.root / MANIFEST.name), offline=False)
        if not found["done"] or found["missing"]:
            raise StepFailed("임베딩 모델을 받지 못했어요.", "인터넷 연결을 확인하고 다시 시도해 주세요.")
        if not found["hash_ok"]:
            raise StepFailed("받은 임베딩 모델이 공식 파일과 달라 사용하지 않았어요.", "설치를 멈추고 진행을 돕는 분께 알려 주세요.")
        return "새로 받고 공식 SHA-256을 확인함"

    def prepare_rag(self) -> str:
        """A·B 색인을 따로 준비하고, 임베딩이 의도한 장치에서 계산됐는지 확인한다."""
        device = rt.EMBEDDING_DEVICE[self.profile]
        found = self.probe(BACKEND_ENV, "rag", device)
        self.embedding = rt.judge_embedding(found.get("embedding"), self.profile)
        if not found["done"] or not found.get("a") or not found.get("b"):
            raise StepFailed("안내 자료를 준비하지 못했어요.", "자료 파일이 모두 있는지 확인한 뒤 다시 시도해 주세요.")
        if not self.embedding["ok"] or any(str(found[key]).split(":")[0] != device for key in ("a", "b")):
            raise StepFailed(f"안내 자료가 {device} 장치에서 준비되지 않았어요.", "그래픽 드라이버를 확인해 주세요. CPU로 바꾸지 않았어요.")
        return f"A·B 색인 준비 완료 (임베딩 {found['a']}, {self.embedding['dimensions']}차원)"

    def check_gpu(self) -> str:
        """짧은 생성으로 실제 GPU 추론을 확인한다. 실패하거나 미확인이어도 설치 결과와 따로 표시하고, CPU로 바꾸지 않는다."""
        if self.profile == "cpu":
            self.gpu = "CPU 실행을 직접 선택함 (GPU 확인 대상 아님)"
            return self.gpu
        while True:
            result = self.tools.verify(self.server)
            status = result["status"]
            if not (self.embedding or {}).get("ok"):
                status = rt.FAILED             # LLM만 확인됐다고 전체를 통과시키지 않는다
            with contextlib.suppress(OSError):
                self.tools.record(result, "설치")
            self.gpu = rt.STATUS_TEXT[status]
            if status == rt.VERIFIED:
                return self.gpu
            self.console.say(f"  {self.gpu}: {result.get('reason') or '원인 미확인'}")
            if any(state in ("full", "partial") for state in (self.existing.get("models") or {}).values()):
                self.console.say("  이미 켜져 있는 Ollama가 GPU 메모리를 쓰고 있어요. 필요하면 직접 종료한 뒤 다시 확인해 주세요.")
            choice = self.console.choose("GPU 추론을 확인하지 못했어요. CPU로 바꾸지 않았어요.",
                                         [("retry", "다시 확인"), ("skip", f"'{self.gpu}' 상태로 두고 나머지 설치 마치기"), ("quit", "설치 끝내기")])
            if choice == "quit":
                raise Quit
            if choice == "skip":
                return self.gpu + " (통과로 세지 않음)"

    # %% 5-6. 바탕화면 바로가기
    def make_shortcut(self) -> str:
        wanted = shortcut_values(self.root)
        for path in (Path(wanted["target"]), self.root / "safemate_launcher.py"):
            if not path.is_file():
                raise StepFailed("실행기 파일을 찾지 못해 바로가기를 만들지 않았어요.", "설치를 다시 실행해 주세요.")
        desktop, name = self.tools.desktop(), SHORTCUT
        if (desktop / f"{name}.lnk").exists():
            try:
                found = read_shortcut(desktop / f"{name}.lnk")
            except OSError:
                found = None
            if found and same_shortcut(found, wanted):
                return "이미 있는 바로가기를 그대로 사용"
            self.console.say("  바탕화면에 같은 이름의 다른 바로가기가 있어요. 그 바로가기는 바꾸지 않아요.")
            number = 2
            while (desktop / f"{SHORTCUT} ({number}).lnk").exists():
                with contextlib.suppress(OSError):
                    if same_shortcut(read_shortcut(desktop / f"{SHORTCUT} ({number}).lnk"), wanted):
                        return f"이미 있는 바로가기를 그대로 사용 ({SHORTCUT} ({number}))"
                number += 1
            name = f"{SHORTCUT} ({number})"
        if not self.console.agree("바탕화면 바로가기 만들기", "터미널 없이 더블클릭으로 SafeMate를 실행할 수 있어요.", [
                ("이름", name), ("만들 위치", str(desktop)), ("실행할 파일", "SafeMate 폴더의 safemate_launcher.py")]):
            return "만들지 않음 (설치를 다시 실행하면 만들 수 있음)"
        try:
            place_shortcut(desktop, name, wanted)
        except FileExistsError as error:
            raise StepFailed("그사이 같은 이름의 바로가기가 생겨 덮어쓰지 않았어요.", "다시 시도하면 다른 이름으로 만들어요.") from error
        return f"만들고 저장된 값을 확인함 ({name})"

    # %% 5-7. 상태만 확인 (--check)
    def check_only(self) -> int:
        """아무것도 설치하거나 만들지 않고 상태만 보여 준다. 확인용 파일도 남기지 않는다."""
        say = self.console.say
        self.profile = rt.pick_profile(self.tools.gpu_names()) or "cpu"
        say(f"장치: {', '.join(self.tools.drivers()) or '확인하지 못함'}")
        say(f"설치 방식: {PROFILE_WORDS[self.profile] if self.profile != 'cpu' else '사용할 GPU를 찾지 못함'}")
        states = {name: self.inspect_env(name) for name in (UI_ENV, BACKEND_ENV)}
        for name, (_, detail) in states.items():
            say(f"{ENV_WORDS[name]}: {detail}")
        say(f"Ollama: {'있음' if self.tools.find_ollama(self.settings()) else '없음'}")
        say(f"AI 모델 파일: {'있음(식별값은 설치할 때 확인)' if self.model_seems_present() else '기본 위치에 없음'}")
        return 0 if all(state == "ok" for state, _ in states.values()) else 1


# %% 6. 시작
def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    if argv[:1] == ["--probe"]:
        return run_probe(argv[1:])
    parser = argparse.ArgumentParser(description="SafeMate 설치와 복구")
    parser.add_argument("--check", action="store_true", help="아무것도 바꾸지 않고 상태만 확인")
    args = parser.parse_args(argv)
    try:
        if args.check:
            return Installer(Console(), load_manifest()).check_only()
        log_path = rt.new_log(rt.LOG_DIR, "install")
        rt.prune_logs(rt.LOG_DIR, "install", keep=log_path)
        console = Console(log_path=log_path)
        console.say("SafeMate 설치를 시작해요. 필요한 항목은 내용을 보여 주고, 동의한 것만 설치해요.")
        return Installer(console, load_manifest()).run()
    except StepFailed as error:
        print(f"{error.message} {error.hint}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
