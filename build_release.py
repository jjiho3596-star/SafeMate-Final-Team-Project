"""SafeMate 8단계 배포 zip 만들기 (표준 라이브러리와 Git만 사용, 게시하지 않음)

핵심 요약
- git archive로 커밋된 파일만 묶는다. 작업 중인 파일, 가상환경, 모델, 캐시, .safemate, 개인 설정은 들어가지 않는다.
- 넣을 파일과 빼야 할 파일, 안전한 경로, 설치 파일의 형식, 개인정보(사용자 폴더·계정 이름)를 검사한다.
  하나라도 문제가 있으면 zip을 만들지 않는다.
- 한글과 공백이 있는 임시 폴더에 풀어, 모든 Python 파일의 문법과 설치 파일이 시작되는지도 확인한다(설치하지 않음).
- 통과하면 .safemate/release에 zip과 SHA-256 파일을 만든다. GitHub Release 게시와 태그 만들기는 하지 않는다.

사용 예
  python build_release.py                 # 현재 커밋(HEAD)으로 만들기
  python build_release.py --commit 13e67cc
"""

# %% 공통 라이브러리와 설정값
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import safemate_install as si

ROOT = Path(__file__).resolve().parent
TOP = "SafeMate"
MAX_ENTRY = 120                # 압축을 푼 위치까지 더해도 Windows 경로 제한에 걸리지 않게 하는 길이
MAX_FILE = 25 * 1024 ** 2      # 모델처럼 큰 파일이 실수로 들어가는 것을 막는다
REQUIRED = (
    "install_safemate.cmd", "install_safemate.ps1", "safemate_install.py", "install_manifest.json", "safemate_launcher.py",
    "safemate_runtime.py", "requirements.txt", "requirements-backend.lock.txt", "requirements-ui.lock.txt", "README.md",
    "app.py", "safemate_ui.py", "ui_client.py", "ui_backend.py", "ui_session.py", "safemate_app.py", "safemate_graph.py",
    "a_outing.py", "safety_rag.py", "outing_decision.py", "b_living.py", "living_rag.py", "device_utils.py",
    "schedule_store.py", "schedule_service.py", "schedule_agent.py", "assets/style.css")
REQUIRED_DATA = {"data/safety/": 3, "data/living/": 1}     # 폴더마다 필요한 PDF의 최소 개수
BLOCKED = re.compile(
    r"(^|/)(\.venv[^/]*|\.safemate|\.git|\.vscode|\.claude|\.idea|__pycache__|node_modules|ollama)(/|$)"
    r"|(^|/)(CLAUDE\.md|\.env(\..*)?|credentials[^/]*|id_rsa[^/]*|instance\.json|settings\.local\.json)$"
    r"|\.(safetensors|gguf|bin|pt|pth|onnx|sqlite3?|db|exe|dll|whl|zip|7z|pem|pfx|key|pyc|log)$", re.I)
PUBLIC_LOGS = "docs/test_results/"     # 개인정보를 확인하고 공개한 시험 기록만 .log를 허용한다
USER_PATH = re.compile(r"[A-Za-z]:(?:\\{1,4}|/)Users(?:\\{1,4}|/)([^\\/\s\"'<>:|*?`]{2,})", re.I)
EXAMPLE_USERS = {"someone", "public"}  # 테스트에 쓰는 가짜 사용자 이름


class ReleaseError(RuntimeError):
    """배포 zip을 만들면 안 되는 문제"""


def git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=repo, capture_output=True, check=False)
    if done.returncode != 0:
        raise ReleaseError(f"Git 명령 실패: {args[0]} ({done.stderr.decode('utf-8', 'replace').strip()[:120]})")
    return done.stdout


# %% 1. 묶인 내용 검사
def check_entries(bundle: zipfile.ZipFile, accounts: set[str]) -> list[str]:
    """문제 목록 (없으면 빈 목록). 개인정보를 찾아도 값은 보여 주지 않고 파일 이름만 알린다."""
    problems: list[str] = []
    infos = [info for info in bundle.infolist() if not info.is_dir()]
    unsafe = si.safe_names(info.filename for info in bundle.infolist())
    if unsafe:
        problems.append(f"안전하지 않거나 겹치는 경로: {unsafe}")
    names = {}
    for info in infos:
        if not info.filename.startswith(TOP + "/"):
            problems.append(f"맨 위 폴더 밖의 파일: {info.filename}")
            continue
        name = info.filename[len(TOP) + 1:]
        names[name] = info
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            problems.append(f"링크 파일: {name}")
        if BLOCKED.search(name) and not (name.startswith(PUBLIC_LOGS) and name.lower().endswith(".log")):
            problems.append(f"넣으면 안 되는 파일: {name}")
        if info.file_size > MAX_FILE:
            problems.append(f"너무 큰 파일: {name}")
        if len(info.filename) > MAX_ENTRY:
            problems.append(f"너무 긴 경로: {name}")
        if not name.isascii() and not info.flag_bits & 0x800:
            problems.append(f"한글 이름이 UTF-8로 저장되지 않음: {name}")
    # 1. 필수 파일
    problems += [f"필수 파일 없음: {name}" for name in REQUIRED if name not in names]
    for folder, least in REQUIRED_DATA.items():
        count = sum(1 for name in names if name.startswith(folder) and name.lower().endswith(".pdf"))
        if count < least:
            problems.append(f"필수 자료 부족: {folder} PDF {count}개 (최소 {least}개)")
    # 2. 사용자 폴더와 이 컴퓨터의 계정 이름. 다른 단어의 일부는 제외한다.
    account = re.compile("|".join(rf"(?<![A-Za-z0-9_\-]){re.escape(name)}(?![A-Za-z0-9_\-])" for name in sorted(accounts)), re.I) \
        if accounts else None
    for name, info in names.items():
        raw = bundle.read(info)
        if b"\0" in raw[:8000] or name.lower().endswith(".pdf"):
            continue
        text = raw.decode("utf-8", "replace")
        if any(match[1].lower() not in EXAMPLE_USERS for match in USER_PATH.finditer(text)):
            problems.append(f"사용자 폴더 경로가 들어 있음: {name}")
        if account and account.search(text):
            problems.append(f"이 컴퓨터의 계정 이름이 들어 있음: {name}")
    # 3. 설치 파일 형식: 형식이 다르면 더블클릭해도 실행되지 않거나 한글이 깨질 수 있다.
    for name, bom in (("install_safemate.cmd", b""), ("install_safemate.ps1", b"\xef\xbb\xbf")):
        if name in names:
            raw = bundle.read(names[name])
            if not raw.startswith(bom) or raw.count(b"\n") != raw.count(b"\r\n") or b"\r\n" not in raw:
                problems.append(f"줄바꿈이나 인코딩이 올바르지 않음: {name}")
            if name.endswith(".cmd") and not raw.isascii():
                problems.append(f"영문(ASCII)이 아닌 글자가 있음: {name}")
    return problems


# %% 2. 압축을 푼 뒤 실행 확인
def account_names() -> set[str]:
    """이 컴퓨터의 계정 이름과 컴퓨터 이름 (너무 짧아 다른 단어와 헷갈리는 이름은 제외)"""
    return {name for name in (os.environ.get("USERNAME"), Path.home().name, os.environ.get("COMPUTERNAME")) if name and len(name) >= 3}


def check_extracted(archive: Path) -> list[str]:
    """한글과 공백이 있는 새 폴더에 풀어 문법과 설치 시작 파일을 확인한다. 설치·다운로드·바로가기 만들기는 하지 않는다."""
    problems: list[str] = []
    with tempfile.TemporaryDirectory(prefix="SafeMate 배포 확인 ", ignore_cleanup_errors=True) as name:
        target = Path(name) / "압축 푼 폴더"
        si.unpack(archive, target)
        root = target / TOP
        before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
        for path in sorted(root.rglob("*.py")):
            try:
                compile(path.read_bytes(), path.name, "exec")
            except (SyntaxError, ValueError) as error:
                problems.append(f"Python 문법 오류: {path.name} ({type(error).__name__})")
        env = {**si.clean_env(), "SAFEMATE_NO_PAUSE": "1", "PYTHONDONTWRITEBYTECODE": "1"}

        def start(command: list[str], expected: str, code: int, what: str) -> None:
            done = subprocess.run(command, cwd=name, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False)
            text = (done.stdout + done.stderr).decode("utf-8", "replace")
            if done.returncode != code or expected not in text:
                problems.append(f"{what} 확인 실패 (종료 코드 {done.returncode})")
        # 설치하지 않은 폴더이므로 두 실행 환경이 '없음'으로 나오고 종료 코드는 1이어야 한다.
        start([sys.executable, str(root / "safemate_install.py"), "--check"], "백엔드 실행 환경: 없음", 1, "설치 상태 확인")
        start([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import safemate_launcher as s\n"
               "try:\n    s.check_install()\nexcept s.rt.RuntimeProblem as e:\n    print(e.code)", str(root)], "SM-30", 0, "실행기의 설치 안내")
        if os.name == "nt":
            start([str(root / "install_safemate.cmd"), "-FindOnly"], "PYTHON_FOUND", 0, "더블클릭용 설치 파일")
        after = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
        if before != after:
            problems.append("상태 확인만 했는데 파일이 바뀜")
    return problems


# %% 3. 만들기
def build(repo: Path, out: Path, commit: str = "HEAD", accounts: set[str] | None = None, extracted: bool = True) -> tuple[Path, str, list[str]]:
    """(zip 경로, SHA-256, 알림). 모든 검사를 통과했을 때만 out에 파일을 둔다."""
    full = git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    notes = []
    if git(repo, "status", "--porcelain").strip():
        notes.append("커밋하지 않은 변경은 배포 zip에 들어가지 않았습니다.")
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"SafeMate-{full[:7]}.zip"
    with tempfile.TemporaryDirectory(prefix="safemate_release_", dir=out, ignore_cleanup_errors=True) as name:
        draft = Path(name) / final.name
        git(repo, "archive", "--format=zip", f"--prefix={TOP}/", f"--output={draft}", full)
        with zipfile.ZipFile(draft) as bundle:
            broken = bundle.testzip()
            problems = [f"압축 파일 손상: {broken}"] if broken else check_entries(bundle, account_names() if accounts is None else accounts)
            count = sum(1 for info in bundle.infolist() if not info.is_dir())
        if not problems and extracted:
            problems = check_extracted(draft)
        if problems:
            raise ReleaseError("\n".join(problems))
        digest = hashlib.sha256(draft.read_bytes()).hexdigest()
        if final.exists() and hashlib.sha256(final.read_bytes()).hexdigest() != digest:
            raise ReleaseError(f"같은 이름의 다른 파일이 있어 덮어쓰지 않았습니다: {final.name}")
        os.replace(draft, final)
    final.with_suffix(".zip.sha256").write_text(f"{digest}  {final.name}\n", encoding="ascii", newline="\n")
    notes.append(f"커밋 {full}, 파일 {count}개, {final.stat().st_size / 1024 ** 2:.1f}MB")
    return final, digest, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SafeMate 배포 zip 만들기 (게시하지 않음)")
    parser.add_argument("--commit", default="HEAD", help="묶을 커밋 (기본 HEAD)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    try:
        path, digest, notes = build(ROOT, ROOT / ".safemate" / "release", args.commit)
    except (ReleaseError, si.StepFailed) as error:
        print("[중단] 검사를 통과하지 못해 배포 zip을 만들지 않았습니다.")
        print(error)
        return 1
    print(f"[완료] .safemate/release/{path.name}")
    print(f"SHA-256: {digest}")
    for note in notes:
        print(note)
    print("GitHub Release에는 게시하지 않았습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
