"""SafeMate 8단계 실행 관리 (Windows, 표준 라이브러리만 사용)

핵심 요약
- SafeMate 전용 Ollama를 127.0.0.1의 빈 포트에서 따로 시작한다. 이미 켜져 있는 Ollama는 조회만 하고 종료하거나 바꾸지 않는다.
- 전용 서버에 필요한 설정은 그 프로세스에만 준다. 사용자·시스템 환경변수는 바꾸지 않는다.
- 전용 서버는 Job Object에 넣는다. 정상 종료하거나 실행기가 갑자기 끝나도 직접 시작한 프로세스만 함께 끝난다.
- GPU 추론은 G1~G4를 모두 만족해야 확인으로 본다. 탐지나 메모리 적재만으로는 확인으로 보지 않는다.
    G1 장치 선택(서버 로그) → G2 모든 계층 적재(이번 적재 로그) → G3 size_vram == size → G4 생성 중 GPU 사용 증가
  G1~G3에 실패하면 생성을 시작하지 않는다(확인하려다 CPU로 추론하는 일 방지).
- G4를 측정할 방법이 없으면 '미확인'이다. 측정했는데 GPU 사용이 늘지 않았으면 '실패'다. 미확인은 통과로 세지 않는다.
- 이 모듈은 어떤 경우에도 스스로 CPU로 바꾸지 않는다. CPU는 호출하는 쪽이 프로필 "cpu"를 직접 고른 경우에만 쓴다.
- 이 파일을 import해도 프로세스 시작, 파일 생성, 다운로드는 하지 않는다.
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import contextlib
import ctypes
import functools
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = ROOT / ".safemate" / "runtime"
SETTINGS_PATH = RUNTIME_DIR / "settings.json"
LOG_DIR = ROOT / ".safemate" / "logs"

MODEL = "qwen2.5:3b"
# 8-1에서 이 PC의 전용 서버 /api/tags로 읽은 값. 이름이 같아도 이 값이 다르면 다른 모델이다.
MODEL_DIGEST = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"
NUM_CTX = 8192                 # A·B 기본값과 같아야 확인한 뒤 모델을 다시 올리지 않는다
LOCAL = "127.0.0.1"
DEFAULT_PORT = 11434           # 이미 켜져 있을 수 있는 일반 Ollama의 기본 포트 (조회만 함)
START_TRIES = 3
START_WAIT = 60.0
STOP_WAIT = 15.0               # 종료를 요청한 뒤 프로세스가 모두 끝나기를 기다리는 최대 시간
LOAD_WAIT = 300.0
GENERATE_SECONDS = 5.0         # GPU 사용을 재는 생성 시간 (빠른 GPU에서도 표본이 모이게 시간으로 정함)
SAMPLES_NEEDED = 3
BASELINE_NEEDED = 2
KEEP_LOGS = 5
INSTALLING_MARK = ".safemate_installing"     # 가상환경 안에 이 파일이 있으면 설치가 끝나지 않은 것이다
KEEP_CHECKS = 200

EMBEDDING_DEVICE = {"nvidia": "cuda", "intel_arc": "xpu", "cpu": "cpu"}
LOG_LIBRARY = {"nvidia": "CUDA", "intel_arc": "Vulkan"}
VERIFIED, UNCONFIRMED, FAILED = "verified", "unconfirmed", "failed"
STATUS_TEXT = {VERIFIED: "GPU 추론 확인", UNCONFIRMED: "GPU 추론 미확인", FAILED: "GPU 추론 확인 실패"}


class RuntimeProblem(RuntimeError):
    """사용자에게 보여 줄 문제. code는 오류 번호, message는 무슨 문제인지, hint는 어떻게 하면 되는지"""

    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(f"{message} {hint}".strip())
        self.code, self.message, self.hint = code, message, hint


# %% 1. 실행 설정과 장치 프로필
# 핵심 요약: 설정은 .safemate/runtime/settings.json에만 둔다(환경변수를 바꾸지 않음). 장치 이름은 시도할 방법을 고르는 데만 쓴다.
def load_settings(path: Path | None = None) -> dict[str, str]:
    """{"ollama_exe", "models_dir"} 중 문자열로 저장된 값만 돌려준다. 파일이 없거나 깨졌으면 빈 설정이다."""
    try:
        data = json.loads((path or SETTINGS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: data[key] for key in ("ollama_exe", "models_dir") if isinstance(data.get(key), str) and data[key]}


def hidden_window() -> int:
    """콘솔 창을 띄우지 않는 프로세스 시작 옵션"""
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def gpu_names() -> list[str]:
    """Windows가 알려 주는 그래픽 장치 이름. 읽지 못하면 빈 목록(CPU로 정하는 것이 아님)"""
    command = "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }"
    try:
        done = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + command],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
                              creationflags=hidden_window(), check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def pick_profile(names: Iterable[str]) -> str | None:
    """시도할 프로필: NVIDIA → Intel Arc. 둘 다 없으면 None이다. CPU는 사용자가 직접 고를 때만 쓴다."""
    lowered = [name.lower() for name in names]
    if any("nvidia" in name for name in lowered):
        return "nvidia"
    if any("intel" in name and "arc" in name for name in lowered):
        return "intel_arc"
    return None


def find_ollama(settings: Mapping[str, str] | None = None, env: Mapping[str, str] | None = None) -> Path | None:
    """이미 설치된 Ollama를 먼저 쓴다: 저장한 위치 → PATH → 기본 설치 위치 → SafeMate가 받은 위치"""
    env = os.environ if env is None else env
    found = shutil.which("ollama", path=env.get("PATH"))
    local = env.get("LOCALAPPDATA")
    candidates = [(settings or {}).get("ollama_exe"), found,
                  str(Path(local) / "Programs" / "Ollama" / "ollama.exe") if local else None,
                  str(RUNTIME_DIR / "ollama" / "ollama.exe")]
    return next((Path(item) for item in candidates if item and Path(item).is_file()), None)


# %% 2. Windows 프로세스와 포트
# 핵심 요약: 직접 시작한 프로세스는 이름이 아니라 Job Object로 구분한다. 포트를 연 프로세스가 그 안에 있는지도 확인한다.
class _BasicLimit(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32)]


class _ExtendedLimit(ctypes.Structure):
    _fields_ = [("Basic", _BasicLimit), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _JobPids(ctypes.Structure):
    _fields_ = [("Assigned", ctypes.c_uint32), ("InList", ctypes.c_uint32), ("Ids", ctypes.c_size_t * 256)]


class _ProcessEntry(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32), ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_int32),
                ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260)]


class _ThreadEntry(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32), ("th32ThreadID", ctypes.c_uint32),
                ("th32OwnerProcessID", ctypes.c_uint32), ("tpBasePri", ctypes.c_int32),
                ("tpDeltaPri", ctypes.c_int32), ("dwFlags", ctypes.c_uint32)]


JOB_LIMITS, JOB_PID_LIST, KILL_ON_CLOSE = 9, 3, 0x2000
CREATE_SUSPENDED, SNAP_PROCESS, SNAP_THREAD, THREAD_RESUME = 0x4, 0x2, 0x4, 0x2
SYNCHRONIZE, QUERY_LIMITED, WAIT_ENDED, ALREADY_EXISTS = 0x100000, 0x1000, 0, 183
INVALID_HANDLE = ctypes.c_void_p(-1).value
AF_INET, AF_INET6, LISTENERS_WITH_PID = 2, 23, 3


@functools.cache
def _win() -> tuple[Any, Any]:
    """Windows 함수 묶음 (kernel32, iphlpapi). 처음 쓸 때만 준비하므로 다른 운영체제에서도 import할 수 있다."""
    if os.name != "nt":
        raise RuntimeProblem("SM-01", "이 실행 방법은 Windows에서만 쓸 수 있어요.")
    handle, ptr, u32, flag, whole = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_int
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, args in (
            ("CreateJobObjectW", handle, [ptr, ctypes.c_wchar_p]),
            ("SetInformationJobObject", flag, [handle, whole, ptr, u32]),
            ("AssignProcessToJobObject", flag, [handle, handle]),
            ("QueryInformationJobObject", flag, [handle, whole, ptr, u32, ptr]),
            ("TerminateJobObject", flag, [handle, u32]),
            ("CloseHandle", flag, [handle]),
            ("CreateToolhelp32Snapshot", handle, [u32, u32]),
            ("CreateMutexW", handle, [ptr, flag, ctypes.c_wchar_p]),
            ("GetProcessTimes", flag, [handle, ptr, ptr, ptr, ptr]),
            ("Process32FirstW", flag, [handle, ptr]),
            ("Process32NextW", flag, [handle, ptr]),
            ("Thread32First", flag, [handle, ptr]),
            ("Thread32Next", flag, [handle, ptr]),
            ("OpenProcess", handle, [u32, flag, u32]),
            ("WaitForSingleObject", u32, [handle, u32]),
            ("OpenThread", handle, [u32, flag, u32]),
            ("ResumeThread", u32, [handle])):
        function = getattr(kernel, name)
        function.restype, function.argtypes = result, args
    ip = ctypes.WinDLL("iphlpapi")
    ip.GetExtendedTcpTable.restype = u32
    ip.GetExtendedTcpTable.argtypes = [ptr, ptr, flag, u32, whole, u32]
    return kernel, ip


def _check(ok: Any, what: str) -> Any:
    if not ok:
        raise OSError(ctypes.get_last_error(), f"{what} 실패")
    return ok


class Job:
    """직접 시작한 프로세스와 그 자식의 묶음. 핸들이 닫히면(실행기가 갑자기 끝난 경우 포함) 모두 함께 끝난다."""

    def __init__(self) -> None:
        kernel, _ = _win()
        self.lock = threading.Lock()       # 다른 스레드가 종료하는 동안 핸들이 닫히지 않게 한다
        self.handle: int | None = _check(kernel.CreateJobObjectW(None, None), "CreateJobObject")
        info = _ExtendedLimit()
        info.Basic.LimitFlags = KILL_ON_CLOSE
        try:
            _check(kernel.SetInformationJobObject(self.handle, JOB_LIMITS, ctypes.byref(info), ctypes.sizeof(info)),
                   "SetInformationJobObject")
        except OSError:
            self.close()
            raise

    def add(self, proc: subprocess.Popen) -> None:
        kernel, _ = _win()
        _check(kernel.AssignProcessToJobObject(self.handle, int(proc._handle)), "AssignProcessToJobObject")  # type: ignore[attr-defined]

    def pids(self) -> set[int]:
        return self._pids(self.handle) if self.handle else set()

    @staticmethod
    def _pids(handle: int) -> set[int]:
        kernel, _ = _win()
        data = _JobPids()
        _check(kernel.QueryInformationJobObject(handle, JOB_PID_LIST, ctypes.byref(data), ctypes.sizeof(data), None),
               "QueryInformationJobObject")
        return set(data.Ids[:data.InList])

    def terminate(self) -> None:
        """이 Job의 프로세스에 종료만 요청한다. 기다리거나 핸들을 닫지 않으므로 다른 스레드에서 불러도 된다."""
        kernel, _ = _win()
        with self.lock:
            if self.handle:
                kernel.TerminateJobObject(self.handle, 1)

    def close(self, wait: float = STOP_WAIT) -> set[int]:
        """모두 끝내고, 제한 시간이 지나도 끝나지 않은 pid를 돌려준다(정상이면 빈 집합).
        종료 명령은 프로세스가 끝나기 전에 돌아오므로, 맨 위 프로세스만 보지 않고 자식까지 모두 끝나기를 기다린다."""
        with self.lock:
            job, self.handle = self.handle, None
        if not job:
            return set()
        kernel, _ = _win()
        opened: dict[int, int] = {}
        try:
            # 1. 종료하기 전에 핸들을 열어 둔다. 그래야 pid가 다른 프로그램에 다시 쓰여도 헷갈리지 않는다.
            opened = _open_processes(self._pids(job))
            # 2. 이 Job의 프로세스만 종료한다. 기다리는 일 외에 다른 프로세스에는 아무것도 하지 않는다.
            kernel.TerminateJobObject(job, 1)
            return _wait_ended(opened, wait)
        finally:
            _close_handles(opened)
            kernel.CloseHandle(job)


def _open_processes(pids: Iterable[int]) -> dict[int, int]:
    """끝날 때까지 기다리는 데만 쓰는 {pid: 핸들}. 이미 끝난 프로세스는 빠진다."""
    kernel, _ = _win()
    found = {pid: kernel.OpenProcess(SYNCHRONIZE, False, pid) for pid in pids}
    return {pid: process for pid, process in found.items() if process}


def _close_handles(opened: Mapping[int, int]) -> None:
    kernel, _ = _win()
    for process in opened.values():
        kernel.CloseHandle(process)


def _wait_ended(opened: Mapping[int, int], wait: float) -> set[int]:
    """{pid: 핸들}의 프로세스가 모두 끝나기를 기다린다. 끝나지 않은 pid를 돌려준다."""
    kernel, _ = _win()
    end = time.monotonic() + wait
    return {pid for pid, process in opened.items()
            if kernel.WaitForSingleObject(process, max(0, int((end - time.monotonic()) * 1000))) != WAIT_ENDED}


class ProcessTree:
    """프로세스와 그 자식이 모두 끝났는지 확인한다. 기다리기만 하고 종료하지 않는다.
    가상환경의 python.exe는 실제 Python을 자식으로 실행하므로, 맨 위 프로세스만 보면 남은 프로세스를 놓칠 수 있다."""

    def __init__(self, pid: int):
        self.opened = _open_processes({pid, *descendants(pid)})

    def wait(self, seconds: float = STOP_WAIT) -> set[int]:
        """끝나지 않은 pid (정상이면 빈 집합). 한 번만 부른다."""
        try:
            return _wait_ended(self.opened, seconds)
        finally:
            _close_handles(self.opened)
            self.opened = {}


def descendants(pid: int) -> set[int]:
    """pid의 자식·손자 프로세스 번호"""
    kernel, _ = _win()
    snapshot = kernel.CreateToolhelp32Snapshot(SNAP_PROCESS, 0)
    if snapshot in (None, INVALID_HANDLE):
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot 실패")
    parents: dict[int, int] = {}
    try:
        entry = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            parents[entry.th32ProcessID] = entry.th32ParentProcessID
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    found: set[int] = set()
    grew = True
    while grew:
        more_pids = {child for child, parent in parents.items() if parent in found | {pid} and child not in found | {pid, 0}}
        grew = bool(more_pids)
        found |= more_pids
    return found


def process_started(pid: int) -> int | None:
    """실행 중인 프로세스가 시작된 시각 값. 끝났거나 확인할 수 없으면 None (pid가 다시 쓰인 경우를 구분하는 데 쓴다)"""
    kernel, _ = _win()
    process = kernel.OpenProcess(SYNCHRONIZE | QUERY_LIMITED, False, pid)
    if not process:
        return None
    try:
        times = (ctypes.c_uint64 * 4)()
        size = ctypes.sizeof(ctypes.c_uint64)
        pointers = [ctypes.byref(times, index * size) for index in range(4)]
        if kernel.WaitForSingleObject(process, 0) == WAIT_ENDED or not kernel.GetProcessTimes(process, *pointers):
            return None
        return int(times[0])
    finally:
        kernel.CloseHandle(process)


class SingleInstance:
    """로그인한 사용자마다 하나만 실행하게 한다. 프로세스가 갑자기 끝나도 Windows가 잠금을 풀어 준다."""

    def __init__(self, name: str = "Local\\SafeMate_Launcher"):
        kernel, _ = _win()
        ctypes.set_last_error(0)
        self.handle: int | None = _check(kernel.CreateMutexW(None, False, name), "CreateMutex")
        self.first = ctypes.get_last_error() != ALREADY_EXISTS
        if not self.first:
            self.release()

    def release(self) -> None:
        if self.handle:
            kernel, _ = _win()
            kernel.CloseHandle(self.handle)
            self.handle = None


def _resume(pid: int) -> int:
    """멈춘 상태로 만든 프로세스의 스레드를 실행한다. 실행한 스레드 수를 돌려준다."""
    kernel, _ = _win()
    snapshot = kernel.CreateToolhelp32Snapshot(SNAP_THREAD, 0)
    if snapshot in (None, INVALID_HANDLE):
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot 실패")
    resumed = 0
    try:
        entry = _ThreadEntry(dwSize=ctypes.sizeof(_ThreadEntry))
        more = kernel.Thread32First(snapshot, ctypes.byref(entry))
        while more:
            if entry.th32OwnerProcessID == pid:
                thread = _check(kernel.OpenThread(THREAD_RESUME, False, entry.th32ThreadID), "OpenThread")
                try:
                    resumed += kernel.ResumeThread(thread) != 0xFFFFFFFF
                finally:
                    kernel.CloseHandle(thread)
            more = kernel.Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    return resumed


def start_in_job(job: Job, command: list[str], **options: Any) -> subprocess.Popen:
    """멈춘 상태로 만들어 Job에 넣은 뒤 실행한다. 자식이 먼저 생겨 Job 밖에 남는 일이 없다."""
    _win()
    flags = CREATE_SUSPENDED | hidden_window() | subprocess.CREATE_NEW_PROCESS_GROUP
    proc = subprocess.Popen(command, creationflags=flags, **options)
    try:
        job.add(proc)
        if _resume(proc.pid) < 1:
            raise OSError("프로세스를 실행하지 못함")
    except BaseException:
        proc.kill()
        proc.wait(10)
        raise
    return proc


def listeners() -> list[tuple[str, int, int]]:
    """이 PC에서 연결을 기다리는 TCP 포트 [(주소, 포트, pid)] (IPv4·IPv6)"""
    _, ip = _win()
    rows: list[tuple[str, int, int]] = []
    for family, size in ((AF_INET, 24), (AF_INET6, 56)):
        need = ctypes.c_uint32(0)
        ip.GetExtendedTcpTable(None, ctypes.byref(need), False, family, LISTENERS_WITH_PID, 0)
        for _ in range(5):                 # 크기를 묻는 사이에 목록이 늘 수 있다
            buffer = ctypes.create_string_buffer(need.value + 1024)
            need = ctypes.c_uint32(len(buffer))
            code = ip.GetExtendedTcpTable(buffer, ctypes.byref(need), False, family, LISTENERS_WITH_PID, 0)
            if code == 0:
                break
        else:
            raise OSError(code, "GetExtendedTcpTable 실패")
        raw = buffer.raw
        for index in range(struct.unpack_from("<I", raw)[0]):
            row = raw[4 + index * size:4 + (index + 1) * size]
            if family == AF_INET:
                _, address, port, _, _, pid = struct.unpack("<I4sI4sII", row)
                host = socket.inet_ntop(socket.AF_INET, address)
            else:
                host = socket.inet_ntop(socket.AF_INET6, row[:16])
                port, pid = struct.unpack_from("<I", row, 20)[0], struct.unpack_from("<I", row, 52)[0]
            rows.append((host, socket.ntohs(port & 0xFFFF), pid))
    return rows


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((LOCAL, 0))
        return probe.getsockname()[1]


# %% 3. Ollama 통신과 상태 조회
# 핵심 요약: 프록시를 쓰지 않는 http.client로 127.0.0.1에만 연결한다.
def api(port: int, path: str, body: dict[str, Any] | None = None, timeout: float = 5.0) -> Any:
    """JSON 응답. 연결하지 못하거나 응답이 올바르지 않으면 OSError 또는 ValueError"""
    connection = http.client.HTTPConnection(LOCAL, port, timeout=timeout)
    try:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        connection.request("GET" if body is None else "POST", path, body=data,
                           headers={"Content-Type": "application/json"} if data else {})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        return json.loads(raw)
    except http.client.HTTPException as error:
        raise ValueError(type(error).__name__) from error
    finally:
        connection.close()


def _same_name(value: Any, model: str) -> bool:
    return isinstance(value, str) and value.removesuffix(":latest") == model.removesuffix(":latest")


def placement(data: Any, model: str = MODEL) -> dict[str, Any]:
    """/api/ps 응답에서 이 모델이 올라간 위치: full · partial · cpu · none · unknown (적재 위치일 뿐 추론 증명이 아님)"""
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list) or not all(isinstance(item, dict) for item in models):
        return {"state": "unknown"}
    found = [item for item in models if _same_name(item.get("name") or item.get("model"), model)]
    if not found:
        return {"state": "none"}
    size, vram = found[0].get("size"), found[0].get("size_vram")
    result = {"size": size, "size_vram": vram, "context": found[0].get("context_length")}
    if len(found) > 1 or type(size) is not int or type(vram) is not int or not 0 <= vram <= size or size == 0:
        return {"state": "unknown", **result}
    return {"state": "full" if vram == size else "cpu" if vram == 0 else "partial", **result}


def inspect_existing(port: int = DEFAULT_PORT) -> dict[str, Any]:
    """이미 켜져 있는 Ollama를 조회만 한다. {"running", "version", "models": {이름: 적재 위치}, "has_model"}"""
    try:
        version = api(port, "/api/version", timeout=2)
        loaded = api(port, "/api/ps", timeout=2)
        tags = api(port, "/api/tags", timeout=5)
    except (OSError, ValueError):
        return {"running": False, "version": None, "models": {}, "has_model": False}
    items = loaded.get("models") if isinstance(loaded, dict) else None
    names = [item.get("name") for item in items or [] if isinstance(item, dict) and isinstance(item.get("name"), str)]
    return {"running": True, "version": version.get("version") if isinstance(version, dict) else None,
            "models": {name: placement(loaded, name)["state"] for name in names},
            "has_model": model_entry(tags) is not None}


def model_entry(tags: Any, model: str = MODEL) -> dict[str, Any] | None:
    items = tags.get("models") if isinstance(tags, dict) else None
    return next((item for item in items or [] if isinstance(item, dict)
                 and _same_name(item.get("name") or item.get("model"), model)), None)


# %% 4. SafeMate 전용 Ollama
# 핵심 요약: 상속받은 Ollama 설정은 모델 폴더만 남기고 새로 정한다. 포트를 연 프로세스가 직접 시작한 것일 때만 사용한다.
def ollama_env(profile: str, port: int, models_dir: str | None = None, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """전용 서버 프로세스에만 줄 환경변수. 원래 환경은 바꾸지 않는다."""
    if profile not in EMBEDDING_DEVICE:
        raise ValueError(f"알 수 없는 장치 프로필: {profile}")
    # 1. 외부 공개 주소, CPU 강제, 요청 내용 기록처럼 상속된 설정을 빼고 모델 폴더만 남긴다. GPU 배정 변수는 그대로 둔다.
    env = {key: value for key, value in (os.environ if base is None else base).items()
           if not key.upper().startswith(("OLLAMA_", "LLAMA_ARG_")) or key.upper() == "OLLAMA_MODELS"}
    if models_dir:
        env = {key: value for key, value in env.items() if key.upper() != "OLLAMA_MODELS"}
        env["OLLAMA_MODELS"] = models_dir
    # 2. 전용 서버 설정
    env.update({"OLLAMA_HOST": f"{LOCAL}:{port}", "OLLAMA_KEEP_ALIVE": "-1", "OLLAMA_NUM_PARALLEL": "1",
                "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NOPRUNE": "1", "OLLAMA_NO_CLOUD": "1"})
    # 3. 장치별 설정: 내장 GPU 사용은 Intel Arc에서만, GPU 끄기는 사용자가 CPU를 직접 골랐을 때만
    if profile == "intel_arc":
        env["OLLAMA_IGPU_ENABLE"] = "1"
    elif profile == "cpu":
        env.update({"CUDA_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": "-1",
                    "OLLAMA_VULKAN": "0"})
    return env


class DedicatedOllama:
    def __init__(self, exe: str | Path, profile: str, *, models_dir: str | None = None, log_dir: Path | None = None,
                 command: list[str] | None = None):
        if profile not in EMBEDDING_DEVICE:
            raise ValueError(f"알 수 없는 장치 프로필: {profile}")
        self.exe, self.profile, self.models_dir = Path(exe), profile, models_dir
        self.log_dir = log_dir or LOG_DIR
        self.command = command or [str(self.exe), "serve"]
        self.port: int | None = None
        self.proc: subprocess.Popen | None = None
        self.job: Job | None = None
        self.log_path: Path | None = None
        self.version: str | None = None

    @property
    def url(self) -> str:
        return f"http://{LOCAL}:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def pids(self) -> set[int]:
        return self.job.pids() if self.job else set()

    def owns_port(self) -> bool:
        """이 포트를 연 프로세스가 모두 직접 시작한 것이고, 127.0.0.1에서만 열렸는지"""
        mine = self.pids()
        rows = [(host, pid) for host, port, pid in listeners() if port == self.port]
        return bool(rows) and all(host == LOCAL and pid in mine for host, pid in rows)

    # %% 4-1. 시작: 빈 포트에서 최대 3번. 다시 시작할 때는 백엔드가 아는 주소와 같은 포트만 쓴다.
    def start(self, port: int | None = None, wait: float = START_WAIT) -> None:
        if self.alive:
            raise RuntimeError("전용 Ollama가 이미 실행 중입니다.")
        if self.stop():                    # 앞 서버의 추론 프로세스가 GPU를 쓰는 동안 새 서버를 시작하지 않는다
            raise RuntimeProblem("SM-14", "이전 AI 답변 서버가 아직 끝나지 않았어요.",
                                 "SafeMate를 종료하고 잠시 뒤 다시 시작해 주세요.")
        problem = ""
        for _ in range(1 if port else START_TRIES):
            self.port = port or free_port()
            if any(used == self.port for _, used, _ in listeners()):
                problem = "port"
                continue
            try:
                self._spawn()
                problem = self._wait_ready(wait)
            except OSError as error:
                self.stop()
                raise RuntimeProblem("SM-11", "AI 답변 서버를 시작하지 못했어요.",
                                     f"Ollama 설치 상태를 확인해 주세요. ({type(error).__name__})") from error
            except BaseException:
                self.stop()
                raise
            if not problem:
                return
            self.stop()
            if problem == "timeout":       # 포트 문제가 아니므로 같은 대기를 반복하지 않는다
                break
        if port:
            raise RuntimeProblem("SM-12", "AI 답변 서버를 같은 주소에서 다시 시작하지 못했어요.",
                                 "SafeMate를 종료한 뒤 다시 시작해 주세요. 현재 대화는 사라져요.")
        reason = {"port": "사용할 수 있는 포트를 찾지 못했어요.", "timeout": "제한 시간 안에 응답하지 않았어요."}
        raise RuntimeProblem("SM-11", "AI 답변 서버를 시작하지 못했어요.", reason.get(problem, "서버가 바로 종료됐어요."))

    def _spawn(self) -> None:
        self.log_path = new_log(self.log_dir, "ollama")
        self.job = Job()
        with self.log_path.open("wb") as log:
            self.proc = start_in_job(self.job, self.command, env=ollama_env(self.profile, self.port or 0, self.models_dir),
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        prune_logs(self.log_dir, "ollama", keep=self.log_path)

    def _wait_ready(self, wait: float) -> str:
        """준비되면 빈 문자열. 문제가 있으면 exited · port · timeout"""
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if not self.alive:
                return "exited"
            try:
                data = api(self.port or 0, "/api/version", timeout=2)
            except (OSError, ValueError):
                time.sleep(0.2)
                continue
            if not self.owns_port():       # 다른 프로그램이 먼저 포트를 차지하고 대신 응답한 경우
                return "port"
            self.version = data.get("version") if isinstance(data, dict) else None
            return ""
        return "timeout"

    def restart(self) -> None:
        """종료된 전용 서버를 같은 포트에서 다시 시작한다. 백엔드가 처음 받은 주소를 계속 쓰기 때문이다."""
        if self.port is None:
            raise RuntimeError("아직 시작한 적이 없습니다.")
        self.start(self.port)

    # %% 4-2. 로그와 종료
    def log_size(self) -> int:
        return self.log_path.stat().st_size if self.log_path and self.log_path.exists() else 0

    def log_text(self, start: int = 0) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        with self.log_path.open("rb") as log:
            log.seek(start)
            return log.read().decode("utf-8", "replace")

    def abort(self) -> None:
        """시작하거나 모델을 올리는 중에 취소할 때 쓴다. 종료만 요청하며, 정리는 원래 스레드가 stop()으로 한다."""
        job = self.job
        if job:
            job.terminate()

    def stop(self) -> set[int]:
        """직접 시작한 프로세스(Job 안의 프로세스)만 끝낸다. 끝나지 않은 pid를 돌려준다(정상이면 빈 집합)."""
        job, proc, self.job, self.proc = self.job, self.proc, None, None
        left = job.close() if job else set()
        if proc:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(10)
        return left


def new_log(folder: Path, kind: str) -> Path:
    """이번 실행의 로그 파일 경로 (kind: ollama · backend · launcher)"""
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}.log"


def prune_logs(folder: Path, kind: str, keep: Path | None = None) -> None:
    """같은 종류의 실행 로그는 최근 5개만 남긴다. 다른 파일은 건드리지 않는다."""
    logs = sorted(folder.glob(f"{kind}_????????_??????_??????.log"), key=lambda path: path.name)
    for old in logs[:-KEEP_LOGS]:
        if old != keep:
            with contextlib.suppress(OSError):
                old.unlink()


# %% 5. 모델 확인 (다운로드하지 않음)
# 핵심 요약: 기존 모델 폴더를 그대로 쓴다. 모델이 없거나 식별값이 다르면 멈추고 알린다. 받거나 바꾸지 않는다.
def check_model(port: int, existing: Mapping[str, Any] | None = None, *, model: str = MODEL,
                digest: str = MODEL_DIGEST) -> dict[str, Any]:
    """{"name", "digest"}. 문제가 있으면 RuntimeProblem"""
    try:
        tags = api(port, "/api/tags")
    except (OSError, ValueError) as error:
        raise RuntimeProblem("SM-20", "AI 모델 목록을 확인하지 못했어요.", "잠시 뒤 다시 확인해 주세요.") from error
    entry = model_entry(tags, model)
    if entry is None:
        if existing and existing.get("has_model"):
            raise RuntimeProblem("SM-22", "AI 모델이 다른 폴더에 있는 것 같아요.",
                                 "다시 내려받지 말고 설치 프로그램에서 기존 모델 폴더를 선택해 주세요.")
        raise RuntimeProblem("SM-21", "AI 모델이 준비되지 않았어요.",
                             "다른 폴더에 모델이 있는지 확인한 뒤 설치 프로그램을 실행해 주세요. 자동으로 내려받지 않았어요.")
    found = str(entry.get("digest") or "").removeprefix("sha256:")
    if found != digest:
        raise RuntimeProblem("SM-23", "이름은 같지만 확인된 AI 모델과 다른 모델이에요.",
                             "모델을 바꾸거나 다시 받지 않았어요. 진행을 돕는 분께 알려 주세요.")
    return {"name": entry.get("name") or entry.get("model"), "digest": found}


# %% 6. GPU 사용 측정 (G4)
# 핵심 요약: 전용 서버와 그 자식 프로세스만 잰다. 생성하기 전의 값도 재서 비교한다.
# 스크립트를 파일로 실행하지 않고 명령으로 넘긴다. 큰따옴표를 쓰지 않아 공백이 있는 경로에서도 깨지지 않는다.
GPU_SAMPLER = r"""
$ErrorActionPreference = 'Stop'
$root = [int]$env:SAFEMATE_GPU_PID; $stopFile = $env:SAFEMATE_GPU_STOP; $parent = [int]$env:SAFEMATE_GPU_PARENT
while (-not (Test-Path -LiteralPath $stopFile) -and (Get-Process -Id $parent -ErrorAction SilentlyContinue)) {
    $all = Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId
    $ids = @($root); $grew = $true
    while ($grew) { $more = @($all | Where-Object { $ids -contains [int]$_.ParentProcessId -and $ids -notcontains [int]$_.ProcessId } | ForEach-Object { [int]$_.ProcessId }); $grew = $more.Count -gt 0; $ids += $more }
    $engines = @{}; $memory = 0; $found = 0
    foreach ($e in Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -Filter 'UtilizationPercentage > 0') {
        if ($e.Name -match '^pid_(\d+)_.*engtype_(.*)$' -and $ids -contains [int]$Matches[1]) { $engines[$Matches[2]] = [Math]::Max([int]$engines[$Matches[2]], [int]$e.UtilizationPercentage) }
    }
    foreach ($m in Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory) {
        if ($m.Name -match '^pid_(\d+)_' -and $ids -contains [int]$Matches[1]) { $memory += [long]$m.TotalCommitted; $found += 1 }
    }
    ConvertTo-Json -Compress @{ at = [DateTimeOffset]::Now.ToUnixTimeMilliseconds(); engines = $engines; memory = $memory; found = $found }
}
"""


class CounterSampler:
    """Windows GPU 성능 카운터. rows에 {"at", "engines", "memory", "found"}를 모은다."""
    name = "Windows GPU 카운터"

    def __init__(self, server: Any):
        self.rows: list[dict[str, Any]] = []
        self.error: str | None = None
        self.folder = tempfile.TemporaryDirectory(prefix="safemate_gpu_", ignore_cleanup_errors=True)
        self.stop_file = Path(self.folder.name) / "stop"
        env = dict(os.environ, SAFEMATE_GPU_PID=str(server.proc.pid), SAFEMATE_GPU_STOP=str(self.stop_file),
                   SAFEMATE_GPU_PARENT=str(os.getpid()))
        try:
            self.proc = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", GPU_SAMPLER], env=env,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         text=True, encoding="utf-8", errors="replace", creationflags=hidden_window())
        except OSError:
            self.folder.cleanup()
            raise
        self.errors: list[str] = []
        self.threads = [threading.Thread(target=self._read, daemon=True), threading.Thread(target=self._read_error, daemon=True)]
        for thread in self.threads:
            thread.start()

    def _read(self) -> None:
        for line in self.proc.stdout or ():
            with contextlib.suppress(ValueError):
                row = json.loads(line)
                if isinstance(row, dict) and isinstance(row.get("at"), (int, float)):
                    self.rows.append(row)

    def _read_error(self) -> None:
        for line in self.proc.stderr or ():
            if len(self.errors) < 5:
                self.errors.append(line.strip())

    def finished(self) -> bool:
        return self.proc.poll() is not None

    def stop(self) -> None:
        self.stop_file.touch()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(10)
        for thread in self.threads:
            thread.join(5)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                stream.close()
        self.error = " ".join(self.errors)[:300] or None
        self.folder.cleanup()


def parse_pmon(lines: Iterable[tuple[float, str]], pids: Iterable[int]) -> list[dict[str, Any]]:
    """nvidia-smi pmon 출력에서 전용 서버 프로세스의 sm 값을 읽는다. 숫자가 한 번도 없으면 측정할 수 없는 것으로 본다."""
    mine, columns, values = set(pids), None, []
    for at, line in lines:
        words = line.split()
        if line.startswith("#"):
            names = words[1:] if words[0] == "#" else [words[0].lstrip("#"), *words[1:]]
            if "pid" in names and "sm" in names:
                columns = (names.index("pid"), names.index("sm"))
            continue
        if columns is None or len(words) <= max(columns) or not words[columns[0]].isdigit():
            continue
        if int(words[columns[0]]) in mine:
            values.append((at, int(words[columns[1]]) if words[columns[1]].isdigit() else None))
    if not any(value is not None for _, value in values):
        return []
    return [{"at": at, "engines": {"sm": value or 0}, "memory": 0, "found": 1} for at, value in values]


class NvidiaSampler:
    """nvidia-smi 보조 측정. NVIDIA PC에서 카운터로 측정할 수 없을 때만 쓴다. (실제 NVIDIA PC에서는 아직 확인하지 않음)"""
    name = "nvidia-smi"

    def __init__(self, server: Any):
        self.server, self.lines, self.error = server, [], None
        self.pids: set[int] = set(server.pids())
        self.proc = subprocess.Popen(["nvidia-smi", "pmon", "-s", "u", "-d", "1", "-c", "60"], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                     errors="replace", creationflags=hidden_window())
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        for line in self.proc.stdout or ():
            self.lines.append((time.time() * 1000, line.strip()))

    @property
    def rows(self) -> list[dict[str, Any]]:
        return parse_pmon(list(self.lines), self.pids)

    def finished(self) -> bool:
        return self.proc.poll() is not None

    def stop(self) -> None:
        self.pids |= set(self.server.pids())
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(10)
        self.thread.join(5)
        if self.proc.stdout:
            self.proc.stdout.close()


def judge_gpu(rows: Iterable[Mapping[str, Any]], started: float, ended: float) -> dict[str, Any]:
    """{"ok": True 사용 확인 · False 쟀지만 늘지 않음 · None 잴 수 없음, "reason", 측정값}"""
    def peak(row: Mapping[str, Any]) -> int:
        engines = row.get("engines")
        values = [value for value in engines.values() if isinstance(value, (int, float))] if isinstance(engines, dict) else []
        return int(max(values, default=0))

    rows = list(rows)
    before = [row for row in rows if row["at"] < started]
    inside = [row for row in rows if started <= row["at"] <= ended]
    result: dict[str, Any] = {"baseline_samples": len(before), "samples": len(inside)}
    # 1. 표본이 부족하거나 이 프로세스가 측정 대상에 없으면 판단하지 않는다.
    if len(before) < BASELINE_NEEDED or len(inside) < SAMPLES_NEEDED:
        return {**result, "ok": None, "reason": "측정한 횟수가 부족함"}
    if not any(row.get("found") for row in inside):
        return {**result, "ok": None, "reason": "이 프로세스의 GPU 사용을 읽을 수 없음"}
    # 2. 생성 전보다 사용률이 올라갔고, 실제로 사용한 표본이 충분한지 확인한다. (한 번 튄 값은 쓰지 않도록 중앙값으로 비교)
    busy = sum(1 for row in inside if peak(row) > 0)
    base, during = statistics.median(map(peak, before)), statistics.median(map(peak, inside))
    result.update(busy_samples=busy, baseline_median=base, median=during, peak=max(map(peak, inside)),
                  memory_mb=round(max(int(row.get("memory") or 0) for row in inside) / 1048576))
    if busy >= SAMPLES_NEEDED and during > base:
        return {**result, "ok": True, "reason": ""}
    return {**result, "ok": False, "reason": "생성하는 동안 GPU 사용이 늘지 않음"}


def generate_briefly(port: int, seconds: float = GENERATE_SECONDS, *, model: str = MODEL) -> dict[str, Any]:
    """정한 시간 동안만 생성하고 연결을 끊는다. 내용은 저장하지 않고 받은 조각 수만 센다."""
    body = {"model": model, "stream": True, "options": {"temperature": 0, "num_predict": 800, "num_ctx": NUM_CTX},
            "messages": [{"role": "user", "content": "가을 공원 산책을 주제로 서른 문장 이상 길게 써 주세요."}]}
    connection = http.client.HTTPConnection(LOCAL, port, timeout=120)
    count, first, done = 0, None, False
    try:
        connection.request("POST", "/api/chat", body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        while True:
            line = response.readline()
            if not line:
                break
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("error"):
                raise ValueError("생성 응답 오류")
            if ((row.get("message") or {}).get("content")):
                count += 1
                first = first or time.monotonic()
            done = row.get("done") is True
            if done or (first is not None and time.monotonic() - first >= seconds):
                break
    except http.client.HTTPException as error:
        raise ValueError(type(error).__name__) from error
    finally:
        connection.close()
    if count < 1:
        raise ValueError("생성 결과 없음")
    return {"chunks": count, "finished": done}


def default_samplers(server: Any) -> list[Any]:
    """장치에 맞는 측정기. 시작하지 못한 측정기는 빼며, 하나도 없으면 G4는 '측정할 수 없음'이 된다."""
    made = []
    kinds = [CounterSampler] + ([NvidiaSampler] if server.profile == "nvidia" and shutil.which("nvidia-smi") else [])
    for kind in kinds:
        with contextlib.suppress(OSError):
            made.append(kind(server))
    return made


def measure_generation(server: Any, *, samplers: Callable[[Any], list[Any]] = default_samplers,
                       generate: Callable[[int], dict[str, Any]] = generate_briefly, warmup: float = 20.0) -> dict[str, Any]:
    """짧은 생성 한 번을 하면서 GPU 사용을 잰다(G4). 생성에 실패하면 ok=False"""
    active = samplers(server)
    try:
        # 1. 생성하기 전의 값을 먼저 모은다. 모으지 못해도 생성은 하고 '측정할 수 없음'으로 판단한다.
        end = time.monotonic() + warmup
        while active and time.monotonic() < end and not any(len(s.rows) >= BASELINE_NEEDED for s in active):
            if all(s.finished() for s in active):
                break
            time.sleep(0.1)
        # 2. 생성 한 번
        started = time.time() * 1000
        try:
            made = generate(server.port)
        except (OSError, ValueError) as error:
            return {"ok": False, "reason": f"짧은 생성을 끝내지 못함({type(error).__name__})"}
        finally:
            ended = time.time() * 1000
    finally:
        for sampler in active:
            sampler.stop()
    # 3. 앞의 측정기부터 판단한다. 측정할 수 있었던 결과(사용·미사용)가 나오면 그 결과를 쓴다.
    results = [{**judge_gpu(s.rows, started, ended), "source": s.name, "error": s.error} for s in active]
    chosen = next((r for r in results if r["ok"] is not None), results[0] if results else
                  {"ok": None, "reason": "사용할 수 있는 측정 방법이 없음"})
    return {**chosen, **made, "seconds": round((ended - started) / 1000, 1)}


# %% 7. GPU 추론 확인 (G1~G4)
def log_facts(startup: str, load: str) -> dict[str, Any]:
    """startup: 서버가 시작된 뒤의 로그, load: 이번에 모델을 올리기 시작한 뒤의 로그"""
    compute = [line for line in startup.splitlines() if 'msg="inference compute"' in line]
    libraries = [match[1] for line in compute if (match := re.search(r"\blibrary=(\S+)", line))]
    names = [match[1] for line in compute if (match := re.search(r'\bdescription="([^"]*)"', line))]
    layers = [(int(a), int(b)) for a, b in re.findall(r"offloaded (\d+)/(\d+) layers to GPU", load)]
    # CPU_Mapped처럼 CPU로 시작하는 버퍼는 모두 GPU에 올렸을 때도 생긴다. 그래서 계층 수는 G2에서 따로 확인한다.
    buffers = {name for name in re.findall(r"^load_tensors:\s+(\S+) model buffer size", load, re.M)
               if not name.upper().startswith("CPU")}
    return {"libraries": libraries, "devices": names, "layers": layers, "buffers": sorted(buffers)}


def judge_device(facts: Mapping[str, Any], profile: str) -> dict[str, Any]:
    """G1: 시작할 때 고른 장치와 이번에 모델을 올린 장치가 모두 의도한 장치인지"""
    wanted = LOG_LIBRARY[profile]
    libraries, buffers = list(facts["libraries"]), list(facts["buffers"])
    detail = {"libraries": libraries, "devices": list(facts["devices"]), "buffers": buffers}
    if not libraries or any(name.lower() == "cpu" for name in libraries) or wanted not in libraries:
        return {"ok": False, "reason": f"서버가 {wanted} 장치를 고른 기록이 없음", **detail}
    if profile == "intel_arc" and not any("arc" in name.lower() for name in facts["devices"]):
        return {"ok": False, "reason": "Intel Arc를 고른 기록이 없음", **detail}
    if not buffers or not all(name.startswith(wanted) for name in buffers):
        return {"ok": False, "reason": f"모델을 {wanted} 장치에 올린 기록이 없음", **detail}
    return {"ok": True, "reason": "", **detail}


def judge_layers(facts: Mapping[str, Any]) -> dict[str, Any]:
    """G2: 이번에 올린 모델의 모든 계층이 GPU에 있는지"""
    layers = [tuple(pair) for pair in facts["layers"]]
    ok = bool(layers) and all(done == total and total > 0 for done, total in layers)
    return {"ok": ok, "reason": "" if ok else "모든 계층을 GPU에 올린 기록이 없음", "layers": layers}


def judge_memory(state: Mapping[str, Any]) -> dict[str, Any]:
    """G3: 실제와 같은 문맥 길이에서 size_vram == size인지"""
    if state.get("state") != "full":
        return {**state, "ok": False, "reason": "모델 전체가 GPU 메모리에 있지 않음"}
    if state.get("context") not in (None, NUM_CTX):
        return {**state, "ok": False, "reason": "문맥 길이가 실제 설정과 다름"}
    return {**state, "ok": True, "reason": ""}


def overall(checks: Mapping[str, Mapping[str, Any]]) -> str:
    """G1~G4가 모두 True면 확인. G4만 측정할 수 없으면 미확인. 나머지는 실패(빠진 항목 포함)"""
    values = [(checks.get(name) or {}).get("ok") for name in ("G1", "G2", "G3", "G4")]
    if all(value is True for value in values):
        return VERIFIED
    return UNCONFIRMED if all(value is True for value in values[:3]) and "G4" in checks and values[3] is None else FAILED


def unload_model(server: Any, wait: float = 30.0) -> None:
    """전용 서버에 올라간 모델만 내린다. 다른 서버에는 요청하지 않는다."""
    if not server.alive or not server.owns_port():
        raise RuntimeProblem("SM-13", "SafeMate 전용 AI 서버를 확인하지 못했어요.", "다시 확인해 주세요.")
    api(server.port, "/api/generate", {"model": MODEL, "keep_alive": 0, "stream": False}, timeout=30)
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if placement(api(server.port, "/api/ps"))["state"] == "none":
            return
        time.sleep(0.3)
    raise ValueError("모델이 내려가지 않음")


def verify_llm(server: Any, *, measure: Callable[[Any], dict[str, Any]] = measure_generation) -> dict[str, Any]:
    """{"status": verified · unconfirmed · failed, "checks": {"G1"~"G4"}, "reason"}. 처리 중인 요청이 없을 때만 부른다."""
    if server.profile not in LOG_LIBRARY:
        raise ValueError("GPU 프로필에서만 확인할 수 있습니다.")
    checks: dict[str, dict[str, Any]] = {}

    def finish(reason: str = "") -> dict[str, Any]:
        status = overall(checks)
        found = next((c.get("reason") for c in checks.values() if c.get("ok") is not True and c.get("reason")), "")
        return {"status": status, "checks": checks, "reason": reason or found}

    try:
        if not server.alive or not server.owns_port():
            return finish("전용 AI 서버가 실행 중이 아님")
        # 1. 이번에 올린 기록만 확인하도록, 올라가 있는 모델을 먼저 내리고 로그 위치를 기억한다.
        if placement(api(server.port, "/api/ps"))["state"] != "none":
            unload_model(server)
        mark = server.log_size()
        # 2. 생성하지 않고 실제와 같은 문맥 길이로 모델만 올린 뒤 G1~G3을 확인한다.
        api(server.port, "/api/generate", {"model": MODEL, "stream": False, "options": {"num_ctx": NUM_CTX}}, timeout=LOAD_WAIT)
        facts = log_facts(server.log_text(), server.log_text(mark))
        checks["G1"] = judge_device(facts, server.profile)
        checks["G2"] = judge_layers(facts)
        checks["G3"] = judge_memory(placement(api(server.port, "/api/ps")))
        if not all(check["ok"] for check in checks.values()):
            return finish()                # GPU에 모두 올라가지 않았으면 생성하지 않는다
        # 3. 짧은 생성을 한 번 하면서 GPU 사용을 재고(G4), 생성한 뒤의 적재 상태와 로그도 다시 확인한다.
        checks["G4"] = measure(server)
        after = log_facts(server.log_text(), server.log_text(mark))
        checks["G1"], checks["G2"] = judge_device(after, server.profile), judge_layers(after)
        checks["G3"] = judge_memory(placement(api(server.port, "/api/ps")))
        return finish()
    except (OSError, ValueError, RuntimeProblem) as error:
        checks["G4"] = {**checks.get("G4", {}), "ok": False}      # 확인 도중 오류가 나면 미확인이 아니라 실패다
        return finish(f"확인하는 중 오류가 났음({type(error).__name__})")


def recover_llm(server: Any, *, verify: Callable[[Any], dict[str, Any]] = verify_llm) -> dict[str, Any]:
    """사용 중 모델이 내려가거나 서버가 끝났을 때 한 번만 복구하고 G1~G4를 다시 확인한다.
    처리 중인 요청이 끝난 뒤에 부른다. 실패해도 CPU로 바꾸거나 다시 시도하지 않는다."""
    restarted = not server.alive
    if restarted:
        server.restart()
        check_model(server.port)
    return {**verify(server), "restarted": restarted}


def record_check(result: Mapping[str, Any], cause: str, path: Path | None = None) -> None:
    """확인한 시각·원인·결과를 기록한다(최근 200건). 대화 내용은 기록하지 않는다."""
    path = path or LOG_DIR / "gpu_checks.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    row = json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cause": cause, **result}, ensure_ascii=False, default=str)
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join([*old[-(KEEP_CHECKS - 1):], row]) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# %% 8. 백엔드 설정과 A·B·임베딩 확인
# 핵심 요약: A와 B에 같은 주소·모델·문맥 길이를 준다. 실제로 적용됐는지는 백엔드가 알려 준 값으로 확인한다.
def backend_env(server: Any, base: Mapping[str, str] | None = None, *, proxies: Mapping[str, str] | None = None,
                bypassed: bool | None = None) -> dict[str, str]:
    """백엔드 프로세스에만 줄 환경변수. 원래 환경은 바꾸지 않는다."""
    env = dict(os.environ if base is None else base)
    # 1. B만 다른 모델을 쓰게 하는 변수를 빼고 같은 값을 준다.
    for key in [key for key in env if key.upper() in {"B_OLLAMA_MODEL", "OLLAMA_BASE_URL", "OLLAMA_MODEL",
                                                      "OLLAMA_NUM_CTX", "OLLAMA_HOST"}]:
        del env[key]
    env.update({"OLLAMA_BASE_URL": server.url, "OLLAMA_MODEL": MODEL, "OLLAMA_NUM_CTX": str(NUM_CTX),
                "OLLAMA_HOST": f"{LOCAL}:{server.port}",
                # 일반 실행에서는 Hugging Face에 접속하거나 모델을 내려받지 않는다.
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    # 2. B의 로컬 요청이 프록시를 거치는 PC에서만 127.0.0.1을 프록시에서 뺀다.
    #    NO_PROXY만 넣으면 Windows 프록시 설정이 무시되므로, 날씨 조회가 쓰던 프록시 주소도 함께 넘긴다.
    proxies = urllib.request.getproxies() if proxies is None else proxies
    if bypassed is None:
        bypassed = bool(urllib.request.proxy_bypass(f"{LOCAL}:{server.port}"))
    if proxies.get("http") and not bypassed:
        for scheme in ("http", "https"):
            if proxies.get(scheme):
                _set_env(env, f"{scheme.upper()}_PROXY", proxies[scheme])
        skipped = [item.strip() for item in (proxies.get("no") or "").split(",") if item.strip()]
        _set_env(env, "NO_PROXY", ",".join(dict.fromkeys([*skipped, LOCAL, "localhost"])))
    return env


def _set_env(env: dict[str, str], name: str, value: str) -> None:
    """대소문자만 다른 같은 이름의 변수를 지우고 하나만 남긴다(Windows는 대소문자를 구분하지 않음)."""
    for key in [key for key in env if key.upper() == name]:
        del env[key]
    env[name] = value


def judge_embedding(facts: Any, profile: str) -> dict[str, Any]:
    """G5: 의도한 장치로 MiniLM을 실제 계산했고 384차원인지 (백엔드가 시작할 때 계산한 결과)"""
    wanted = EMBEDDING_DEVICE[profile]
    facts = facts if isinstance(facts, dict) else {}
    details = facts.get("details") if isinstance(facts.get("details"), dict) else {}
    places = [details.get(key) for key in ("weights", "token_input", "token_output", "embedding")]
    ok = (facts.get("requested") == wanted and facts.get("selected") == wanted and details.get("dimensions") == 384
          and all(isinstance(place, str) and place.split(":")[0] == wanted for place in places))
    return {"ok": ok, "reason": "" if ok else f"{wanted} 장치로 임베딩을 계산한 기록이 없음",
            "selected": facts.get("selected"), "places": places, "dimensions": details.get("dimensions")}


def judge_targets(targets: Any, server: Any) -> dict[str, Any]:
    """A와 B가 모두 전용 서버, 정한 모델, 같은 문맥 길이를 쓰는지"""
    wanted = {"url": server.url, "model": MODEL, "num_ctx": NUM_CTX}
    targets = targets if isinstance(targets, dict) else {}
    wrong = [name for name in ("a", "b") if targets.get(name) != wanted]
    return {"ok": not wrong, "reason": "" if not wrong else f"{', '.join(wrong).upper()}의 AI 서버 설정이 다름",
            "a": targets.get("a"), "b": targets.get("b")}
