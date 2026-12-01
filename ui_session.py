"""SafeMate 7단계 화면 세션 관리 (백엔드 프로세스 .venv-xpu 에서만 실행)

핵심 요약
- 브라우저 화면 하나 = 시연 세션 하나. 세션마다 자기 폴더(가상 일정·모의 기록)와 자기 앱(그래프)·대화방(thread_id)을 갖는다.
- 기존 공개 함수만 부른다: safemate_app.create_app, safemate_graph.send_message·press_button·end_consultation·
  new_thread_id·waiting_action·run_config, ScheduleStore.load, schedule_service 조회 함수, SafeMateApp.read_living_records.
  저장·실행 함수를 직접 부르지 않으므로 승인 경로(그래프 execute 노드)를 건너뛸 수 없다.
- 변경 작업(보내기·승인·거절·끝내기·새 대화·초기화)은 화면 토큰을 확인한다.
  토큰은 세션마다 따로 만든 128비트 무작위 값이며, 변경 작업이 접수되는 순간 새 값으로 바뀐다(1회용).
  승인·거절은 '그 토큰을 발급할 때 보여 준 카드 action_id'와도 맞아야 하고, press_button이 그래프 대기 action_id와 한 번 더 비교한다.
- 변경 작업이 접수되면 처리 중(busy)으로 표시하고, 끝날 때까지 쓸 수 있는 토큰을 화면에 주지 않는다.
  rev는 접수·완료 때마다, generation은 새 대화·초기화 때마다 올라 늦게 온 패널을 구분하는 데 쓴다.
- 승인 처리 중 오류가 나면 저장 기록을 읽기만 해서 저장됨·없음·결과 미확인을 구분한다(다시 실행하지 않음).
- 화면에 보낼 값은 JSON으로 바꿀 수 있는 dict(화면 모델)이고, 근거·날씨·개발자 정보는 화이트리스트로 골라 담는다.
  모델의 원문 프롬프트·LLM 응답 원문·절대 경로·환경변수 값은 담지 않는다.
- (8단계) GPU 확인을 켠 경우에만, 새 질문 전후에 모델이 GPU에 있는지 본다. 질문 전에 문제가 있으면 그래프를 부르지 않고
  카드·토큰·입력을 그대로 둔다. 실행기가 GPU 추론을 다시 확인한 뒤에만 차단을 푼다.
"""

# %% 공통 라이브러리와 설정값
# 핵심 요약: 세션 상한·유휴 시간·화면에 보낼 길이 상한 등 정책 값을 한곳에 모은다.
from __future__ import annotations

import hmac
import json
import re
import secrets
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import b_living
import device_utils as du
import living_rag
import outing_decision as od
import safemate_app
import safemate_graph as sg
import schedule_service as sv
import schedule_store as ss
from a_outing import KST

ROOT = Path(__file__).resolve().parent
SESSIONS_DIR = ROOT / ".safemate" / "ui_sessions"
MAX_SESSIONS = 8
IDLE_LIMIT = timedelta(hours=2)          # 마지막 사용 뒤 이 시간이 지나면 정리 대상
CLOSED_GRACE = timedelta(minutes=10)     # 화면을 닫은 뒤 이 시간이 지나면 정리 대상
MAX_MESSAGES = 100                       # 화면으로 보내는 대화 수 상한 (서버 기록은 그대로)
MAX_EXCERPT = 1200                       # 근거 발췌 글자 수 상한
MAX_QUERY = 80                           # 개발자 정보에 보여 줄 검색 질의 글자 수 상한
WEEKDAYS = "월화수목금토일"
BUTTON_NOTICES = {sg.NO_PENDING, sg.STALE_BUTTON, sg.INVALID_BUTTON}
SAFE_TRACE_INPUTS = ("model", "city", "device", "topic", "intent")
PATH_RE = re.compile(r"([A-Za-z]:\\[^\s'\"]+|/(?:home|Users|tmp|mnt|content)/[^\s'\"]+)")

# 승인 카드 제목·버튼 문구 (내부 결정 값은 approve/reject 그대로)
CARD_TEXT = {
    "create_schedule": ("새 일정 등록 확인", "등록하기", "등록하지 않기"),
    "update_schedule": ("일정 변경 확인", "변경하기", "그대로 두기"),
    "cancel_schedule": ("일정 취소 확인", "취소하기", "유지하기"),
    "complete_schedule": ("일정 완료 확인", "완료로 표시하기", "그대로 두기"),
    "request_caregiver_help": ("도움 요청 확인", "도움 요청 기록하기", "요청하지 않기"),
    "propose_outing_time_change": ("외출 시각 변경 확인", "외출 시각 바꾸기", "그대로 두기"),
}

TEXT = {
    "session_missing": "화면 연결이 끝났어요. 브라우저에서 새로 고침(F5)을 눌러 새 시연을 시작해 주세요.",
    "stale": "화면이 바뀌어 이 요청은 처리하지 않았어요. 지금 보이는 화면에서 다시 해 주세요.",
    "busy": "앞의 요청을 처리하고 있어요. 끝나면 다시 해 주세요.",
    "empty": "보낼 내용을 입력해 주세요.",
    "too_long": "말씀이 너무 길어요. {limit}자 이내로 줄여 주세요. (지금 {count}자)",
    "card_changed": "확인 카드가 바뀌어 이 버튼은 처리하지 않았어요. 지금 보이는 카드에서 다시 골라 주세요.",
    "unavailable": "프로그램을 준비하지 못해 지금은 사용할 수 없어요.",
    "reset_done": "시연 데이터를 처음 상태로 되돌렸어요. 새 대화를 시작합니다.",
    "gpu_blocked": "AI가 GPU에서 실행되는지 다시 확인해야 해요. 이번 요청은 보내지 않았어요. "
                   "SafeMate 상태 창에서 확인이 끝나면 다시 보내 주세요.",
    "gpu_after": "답변을 처리한 뒤 AI가 GPU에 있는지 확인하지 못했어요. 확인이 끝날 때까지 새 질문을 잠시 멈춰요. "
                 "SafeMate 상태 창을 확인해 주세요.",
}


# 승인·거절 처리 중 오류가 났을 때의 안내: 저장 기록을 읽어 확인한 사실만 말한다
SAVED_TEXT = {
    True: "처리 중 오류가 났지만, 저장 기록을 확인해 보니 이 요청은 저장되어 있어요. 다시 승인하지 않아도 돼요.",
    False: "처리 중 오류가 났어요. 저장 기록을 확인해 보니 이 요청으로 저장된 기록이 없어요.",
    None: "처리 중 오류가 났고 저장 여부를 확인하지 못했어요(결과 미확인). "
          "내 일정이나 도움 요청 기록에서 실제로 바뀌었는지 확인해 주세요.",
}


def log(message: str) -> None:
    """터미널(표준 오류)에만 남긴다. 대화 원문·개인정보는 넘기지 않는다."""
    print(f"[ui_session] {message}", file=sys.stderr, flush=True)


def scrub(text: Any, limit: int = 300) -> str:
    """오류 문장 속 절대 경로를 '<경로>'로 바꾸고 길이를 자른다."""
    return PATH_RE.sub("<경로>", str(text))[:limit]


def now_kst() -> datetime:
    return datetime.now(KST)


def clock_text(moment: datetime) -> str:
    """'오후 3:05' 같은 짧은 시각"""
    hour = moment.hour % 12 or 12
    return f"{'오전' if moment.hour < 12 else '오후'} {hour}:{moment.minute:02}"


def day_text(day: date) -> str:
    return f"{day.month}월 {day.day}일 ({WEEKDAYS[day.weekday()]})"


# %% 0. (8단계) A·B 서버 설정과 GPU 차단
# 핵심 요약: 설정과 적재 위치를 읽기만 한다. 추론하지 않으며, 적재 위치만으로 GPU 추론을 확인했다고 보지 않는다.
def ollama_targets() -> dict[str, Any]:
    """A와 B가 실제로 쓸 {"url", "model", "num_ctx"}. 설정이 잘못됐으면 None"""
    try:
        a_settings = od.ollama_settings()
        a = {"url": a_settings["server"].geturl().rstrip("/"), "model": a_settings["model"], "num_ctx": a_settings["num_ctx"]}
    except od.DecisionError:
        a = None
    try:
        url, model = b_living._local_ollama_config()
        b = {"url": url, "model": model, "num_ctx": b_living._ollama_options()["num_ctx"]}
    except ValueError:
        b = None
    return {"a": a, "b": b}


def model_state() -> str:
    """모델의 적재 상태(device_utils.classify_ps의 state). 추론은 하지 않는다."""
    try:
        settings = od.ollama_settings()
        return du.classify_ps(*du._get_json(settings, "/api/ps"), settings["model"])["state"]
    except Exception as error:  # noqa: BLE001 - 확인하지 못하면 GPU에 있다고 보지 않는다
        log(f"모델 적재 상태 확인 오류: {type(error).__name__}")
        return "check_failed"


class GpuGuard:
    """새 질문을 막을지 정한다. 변경 작업 줄(스레드 1개)에서만 부르므로 확인과 처리 순서가 섞이지 않는다."""

    def __init__(self, probe: Callable[[], str] = model_state, on_lock: Callable[[str], None] | None = None):
        self.probe, self.on_lock = probe, on_lock
        self.reason: str | None = None            # None이 아니면 새 질문을 막는다

    def check(self) -> bool:
        """모델 전체가 GPU 메모리에 있으면 True. 아니면 막고 실행기에 한 번 알린다(막힌 뒤에는 다시 확인하지 않음)."""
        if self.reason is None:
            state = self.probe()
            if state != "gpu_memory_full":
                self.reason = state
                log(f"GPU 확인이 필요해 새 질문을 막았어요: {state}")
                if self.on_lock:
                    self.on_lock(state)
        return self.reason is None

    def lock_if_needed(self) -> dict[str, Any]:
        """실행기가 다시 확인하기 전에 부른다. 변경 작업 줄에서 처리되므로, 응답이 왔다면 처리 중인 질문이 없다."""
        return {"locked": not self.check(), "state": self.reason}

    def unlock(self) -> dict[str, Any]:
        """실행기가 GPU 추론을 다시 확인한 뒤에만 부른다. 풀기 직전에 적재 상태를 한 번 더 본다."""
        state = self.probe()
        self.reason = None if state == "gpu_memory_full" else state
        return {"unlocked": self.reason is None, "state": state}


# %% 1. 프로그램 전체 준비 상태
# 핵심 요약: 시작할 때 한 번 create_app으로 장치·B 색인·Ollama를 점검한다. 결과는 쉬운 상태(화면)와 상세(개발자 정보)로 나눈다.
@dataclass
class UiRuntime:
    device: str | None = None                 # 시작 점검에서 실제로 고른 임베딩 장치 (세션 앱도 같은 장치로 만든다)
    report: dict[str, Any] = field(default_factory=dict)
    error: str | None = None                  # 실행 불가 이유
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
    gpu_guard: GpuGuard | None = None         # (8단계) GPU 확인을 켠 경우에만 있다

    @classmethod
    def start(cls, requested_device: str = "auto", *, include_ollama: bool = True) -> "UiRuntime":
        runtime = cls()
        startup_dir = SESSIONS_DIR / runtime.run_id / "startup"
        try:
            app = safemate_app.create_app(requested_device, schedule_path=startup_dir / "schedule_store.json",
                                          action_log_path=startup_dir / "mock_action_log.jsonl",
                                          include_ollama=include_ollama)
        except Exception as error:  # noqa: BLE001 - 실행 불가도 화면에 쉬운 문장으로 알린다
            runtime.error = scrub(f"{type(error).__name__}: {error}")
            log(f"시작 점검 실패: {runtime.error}")
            return runtime
        runtime.report = app.report
        runtime.device = ((app.report.get("a") or {}).get("selection") or {}).get("selected")
        return runtime

    def status(self) -> dict[str, Any]:
        """일반 사용자용 상태: ok · partial · unavailable (장치·모델 이름은 넣지 않는다)"""
        if self.error or not self.device:
            return {"level": "unavailable", "text": "프로그램을 준비하지 못했어요. 진행을 돕는 분께 알려 주세요."}
        problems = []
        ollama = self.report.get("ollama") or {}
        if not (ollama.get("server_running") and ollama.get("model_installed")):
            problems.append("AI 답변 서버에 연결하지 못했어요")
        if (self.report.get("living_index") or {}).get("status") != "ready":
            problems.append("생활지원 자료를 확인할 수 없어요")
        if problems:
            return {"level": "partial", "text": " · ".join(problems) + ". 잠시 뒤 다시 시도해 주세요."}
        return {"level": "ok", "text": ""}

    def facts(self) -> dict[str, Any]:
        """(8단계) 실행기가 확인할 값: 시작할 때 실제로 계산한 임베딩 장치, A와 B의 Ollama 설정"""
        selection = (self.report.get("a") or {}).get("selection") or {}
        details = selection.get("details") or {}
        return {"embedding": {"requested": selection.get("requested"), "selected": selection.get("selected"),
                              "details": {key: details.get(key) if key == "dimensions" else str(details.get(key))
                                          for key in ("weights", "token_input", "token_output", "embedding", "dimensions")}},
                "targets": ollama_targets()}

    def runtime_rows(self) -> list[tuple[str, Any]]:
        """개발자 정보 '실행 환경' 묶음 (측정하지 않은 값은 None → 화면에서 '미확인')"""
        a = self.report.get("a") or {}
        selection = a.get("selection") or {}
        ollama = self.report.get("ollama") or {}
        before = ollama.get("before") or {}
        index = self.report.get("living_index") or {}
        return [("임베딩 장치", f"요청 {selection.get('requested') or a.get('requested')} → {selection.get('device')}"
                 if selection else None),
                ("Ollama 서버·모델", f"{'연결됨' if ollama.get('server_running') else '연결 안 됨'} · "
                                   f"{ollama.get('model') or '모델 미확인'}" if ollama else None),
                ("Ollama 추론 장치", scrub(before.get("message")) if before.get("message") else None),
                ("B 생활지원 색인", f"{index.get('status')} · 청크 {index.get('chunks')}" if index else None),
                ("시작 점검 오류", self.error)]


# %% 2. 세션 데이터
@dataclass
class DemoSession:
    session_id: str
    folder: Path
    app: Any
    thread_id: str
    token: str
    card_action_id: str | None = None
    card: dict[str, Any] | None = None
    rev: int = 0                                 # 접수할 때와 끝날 때마다 1씩 증가 (처리 도중에 읽은 패널 = 낮은 rev)
    generation: int = 1                          # 새 대화·초기화마다 1씩 증가 (이전 대화의 패널 구분)
    processing: bool = False                     # 접수한 변경 작업이 아직 끝나지 않음
    data_gen: int = 1
    messages: list[dict[str, Any]] = field(default_factory=list)
    snapshots: dict[str, dict[str, Any]] = field(default_factory=dict)
    latest_ref: str | None = None
    dev: dict[str, Any] | None = None
    active_feature: str | None = None
    previous_token: str | None = None          # 직전에 접수한 요청의 토큰 (Enter+클릭 같은 중복 제출 판별)
    previous_text: str | None = None
    last_seen: datetime = field(default_factory=now_kst)
    closed_at: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)       # 같은 세션의 변경 작업을 하나씩
    readers: int = 0                                                     # 읽는 중인 패널 요청 수 (정리 보호)

    @property
    def data_dir(self) -> Path:
        return self.folder / f"data_{self.data_gen}"


def new_token() -> str:
    return secrets.token_hex(16)


# %% 3. 세션 레지스트리
# 핵심 요약: 세션 생성·조회·정리와 변경 작업 처리. 화면 프로세스는 이 클래스의 공개 메서드만 (통신으로) 부른다.
class SessionRegistry:
    def __init__(self, runtime: UiRuntime, *, app_factory: Callable[[Path, Path], Any] | None = None,
                 base_dir: Path | None = None):
        self.runtime = runtime
        self.base = (base_dir or SESSIONS_DIR) / runtime.run_id
        self.sessions: dict[str, DemoSession] = {}
        self.guard = threading.Lock()
        self.app_factory = app_factory or self._create_app

    # %% 3-1. 세션 앱 만들기: 기존 create_app을 그대로 쓰고, 경로만 세션 폴더로 정한다.
    def _create_app(self, schedule_path: Path, action_log_path: Path) -> Any:
        return safemate_app.create_app(self.runtime.device or "auto", schedule_path=schedule_path,
                                       action_log_path=action_log_path, include_ollama=False)

    def _build_app(self, folder: Path) -> Any:
        folder.mkdir(parents=True, exist_ok=True)
        return self.app_factory(folder / "schedule_store.json", folder / "mock_action_log.jsonl")

    # %% 3-2. 세션 열기 (페이지 열림)
    def open_session(self) -> dict[str, Any]:
        if self.runtime.error or not self.runtime.device and self.app_factory == self._create_app:
            return self._unavailable_vm()
        self.cleanup()
        self.cleanup(make_room=True)      # 상한이 찼을 때만: 이미 닫힌 화면을 오래된 것부터 정리한다
        with self.guard:
            if len(self.sessions) >= MAX_SESSIONS:
                return {**self._unavailable_vm(), "status": {"level": "unavailable",
                        "text": f"동시에 열 수 있는 화면 수({MAX_SESSIONS})를 넘었어요. 다른 창을 닫고 새로 고침해 주세요."}}
        session_id = uuid.uuid4().hex
        folder = self.base / session_id
        try:
            app = self._build_app(folder / "data_1")
        except Exception as error:  # noqa: BLE001
            log(f"세션 앱 생성 실패: {scrub(error)}")
            return {**self._unavailable_vm(), "status": {"level": "unavailable",
                    "text": "시연 데이터를 준비하지 못했어요. 진행을 돕는 분께 알려 주세요."}}
        (folder / "session.json").write_text(json.dumps({"session_id": session_id, "created_at": now_kst().isoformat(
            timespec="seconds")}, ensure_ascii=False), encoding="utf-8")
        session = DemoSession(session_id, folder, app, sg.new_thread_id(), new_token())
        with self.guard:
            self.sessions[session_id] = session
        log(f"세션 시작: {self.base.name}/{session_id}")
        return self.view(session)

    def _unavailable_vm(self) -> dict[str, Any]:
        return {"session_id": "", "token": "", "rev": 0, "generation": 0, "status": self.runtime.status(), "messages": [], "notice": None,
                "card": None, "can_end_consultation": False, "busy": False, "input_text": None, "panel": None,
                "dev": {"groups": [{"title": "실행 환경", "rows": self.runtime.runtime_rows()}]}, "latest_evidence": None}

    def get(self, session_id: Any) -> DemoSession | None:
        if not isinstance(session_id, str):
            return None
        with self.guard:
            return self.sessions.get(session_id)

    def close_session(self, session_id: str) -> dict[str, Any]:
        session = self.get(session_id)
        if session:
            session.closed_at = now_kst()
        return {"ok": True}

    @staticmethod
    def _touch(session: DemoSession) -> None:
        """화면이 이 세션을 쓰고 있다: 잠깐 끊겨 '닫힘'으로 알려졌더라도 닫힘 표시를 없앤다."""
        session.last_seen, session.closed_at = now_kst(), None

    # %% 3-3. 정리: 이 실행이 만든 세션 폴더만, 처리 중·읽는 중이 아닌 세션만 지운다.
    def cleanup(self, *, make_room: bool = False) -> list[str]:
        """기본: 유예 시간이 지난 세션을 지운다.
        make_room=True: 세션 수 상한이 찼을 때만, 이미 닫힌 화면을 먼저 닫힌 순서로 자리가 하나 날 때까지 지운다.
        (새로고침을 여러 번 해도 새 화면이 열리게 하고, 열려 있는 화면은 지우지 않는다)"""
        now = now_kst()
        removed: list[str] = []
        with self.guard:
            if make_room:
                closed = sorted((s.closed_at, sid) for sid, s in self.sessions.items() if s.closed_at)
                targets = [sid for _, sid in closed]
            else:
                targets = [sid for sid, s in self.sessions.items()
                           if (s.closed_at and now - s.closed_at > CLOSED_GRACE) or now - s.last_seen > IDLE_LIMIT]
            for sid in targets:
                if make_room and len(self.sessions) < MAX_SESSIONS:
                    break
                s = self.sessions[sid]
                if s.readers == 0 and s.lock.acquire(blocking=False):
                    try:
                        del self.sessions[sid]
                        removed.append(sid)
                    finally:
                        s.lock.release()
        for sid in removed:
            folder = self.base / sid
            if folder.resolve().is_relative_to(self.base.resolve()):
                shutil.rmtree(folder, ignore_errors=True)
            log(f"세션 정리: {sid}")
        return removed

    # %% 3-4. 변경 작업 공통 검사: 세션 → 잠금 → 토큰(→ 카드 action_id)
    def _begin(self, session_id: Any, token: Any, *, text: str | None = None,
               action_id: Any = None, check_card: bool = False) -> tuple[DemoSession | None, dict[str, Any] | None]:
        session = self.get(session_id)
        if session is None:
            return None, {**self._unavailable_vm(), "status": {"level": "unavailable", "text": TEXT["session_missing"]}}
        if not session.lock.acquire(blocking=False):
            return None, self.view(session, notice=TEXT["busy"], keep_input=text)
        try:
            self._touch(session)
            if not isinstance(token, str) or not hmac.compare_digest(token, session.token):
                # 직전에 접수한 같은 문장의 두 번째 제출(Enter+클릭)은 조용히 무시한다.
                if text is not None and token == session.previous_token and text == session.previous_text:
                    session.lock.release()
                    return None, self.view(session)
                session.lock.release()
                return None, self.view(session, notice=TEXT["stale"], keep_input=text)
            if check_card and (not isinstance(action_id, str) or action_id != session.card_action_id):
                session.lock.release()
                return None, self.view(session, notice=TEXT["card_changed"])
            return session, None
        except Exception:
            session.lock.release()
            raise

    def _accept(self, session: DemoSession, text: str | None = None) -> None:
        """접수 확정: 처리 중 표시 → 이전 토큰 무효 → rev 증가.
        처리 중 표시를 토큰보다 먼저 바꿔야, 새 토큰을 읽은 화면이 처리 중임을 놓치지 않는다(view는 반대 순서로 읽음)."""
        session.processing = True
        session.previous_token, session.previous_text = session.token, text
        session.token = new_token()
        session.rev += 1

    def _done(self, session: DemoSession, **view_args: Any) -> dict[str, Any]:
        """접수한 작업의 완료 표시(rev 한 번 더 증가) 뒤에 최종 화면을 만든다."""
        self._mark_done(session)
        return self.view(session, **view_args)

    @staticmethod
    def _mark_done(session: DemoSession) -> None:
        if session.processing:
            session.rev += 1
            session.processing = False

    def _release(self, session: DemoSession) -> None:
        """예상하지 못한 예외로 끝나도 처리 중 표시가 남지 않게 한 뒤 잠금을 푼다."""
        self._mark_done(session)
        session.lock.release()

    # %% 3-5. 보내기
    def send(self, session_id: Any, token: Any, text: Any) -> dict[str, Any]:
        text = text if isinstance(text, str) else ""
        session, early = self._begin(session_id, token, text=text)
        if early is not None:
            return early
        assert session is not None
        try:
            stripped = text.strip()
            # 1. 입력 정책: 빈 입력·600자 초과는 그래프를 부르지 않는다. (send_message는 입력 검사 전에 카드를 취소하기 때문)
            if not stripped:
                return self.view(session, notice=TEXT["empty"], keep_input=text)
            if len(stripped) > sg.MAX_MESSAGE_LENGTH:
                return self.view(session, notice=TEXT["too_long"].format(limit=sg.MAX_MESSAGE_LENGTH, count=len(stripped)),
                                 keep_input=text)
            # (8단계) 모델이 GPU에 없으면 접수하지 않는다. 토큰·카드·입력은 그대로 남는다.
            guard = self.runtime.gpu_guard
            if guard and not guard.check():
                return self.view(session, notice=TEXT["gpu_blocked"], keep_input=text)
            self._accept(session, text)
            # 2. 공개 함수 1회 호출 (승인 대기 중이면 그래프가 이전 제안을 취소하고 새 질문을 처리한다)
            started = time.perf_counter()
            view = sg.send_message(session.app.graph, session.thread_id, stripped)
            elapsed = time.perf_counter() - started
            gpu_notice = self._gpu_notice()
            # 3. 턴 기록
            session.messages.append({"role": "user", "kind": "answer", "text": stripped})
            notice = view.get("notice")
            if notice and notice != sg.CANCELLED:
                session.messages.append({"role": "assistant", "kind": "error", "text": view.get("answer") or notice})
                session.dev = self._dev(session, view, elapsed, error=True)
                self._set_card(session, view)
                return self._done(session, notice=gpu_notice, keep_input=text)
            if notice == sg.CANCELLED:
                session.messages.append({"role": "assistant", "kind": "notice", "text": sg.CANCELLED})
            last = self._last_result(session)
            snapshot = self._snapshot(view, last)
            message = {"role": "assistant", "kind": "answer", "text": view.get("answer") or ""}
            if snapshot["count"]:
                ref = f"r{session.rev}"
                session.snapshots[ref] = snapshot
                session.latest_ref = ref
                message.update(ref=ref, evidence_count=snapshot["count"])
            facts = self._facts(last) if (view.get("debug") or {}).get("feature") == "A" else None
            if facts:
                message["facts"] = facts
            session.messages.append(message)
            session.dev = self._dev(session, view, elapsed, last=last)
            self._set_card(session, view)
            return self._done(session, notice=gpu_notice, keep_input="")
        except Exception as error:  # noqa: BLE001 - 예외를 성공처럼 보이지 않게 오류 답변으로 남긴다
            log(f"send 처리 오류: {type(error).__name__}: {scrub(error)}")
            session.messages.append({"role": "assistant", "kind": "error", "text": sg.SAFE_ANSWER})
            return self._done(session, notice=self._gpu_notice(), keep_input=text)
        finally:
            self._release(session)

    def _gpu_notice(self) -> str | None:
        """(8단계) 답변을 처리한 뒤 모델이 GPU에 없으면 안내 문장. 이미 끝난 요청은 되돌리거나 다시 보내지 않는다."""
        guard = self.runtime.gpu_guard
        return None if guard is None or guard.check() else TEXT["gpu_after"]

    # %% 3-6. 승인·거절
    def press(self, session_id: Any, token: Any, action_id: Any, decision: Any) -> dict[str, Any]:
        if decision not in sg.BUTTON_DECISIONS:
            session = self.get(session_id)
            return self.view(session, notice=sg.INVALID_BUTTON) if session else self._unavailable_vm()
        session, early = self._begin(session_id, token, action_id=action_id, check_card=True)
        if early is not None:
            return early
        assert session is not None
        kind_of_action = (session.card or {}).get("type")
        try:
            label = (session.card or {}).get("approve_label" if decision == "approve" else "reject_label") or decision
            self._accept(session)
            started = time.perf_counter()
            view = sg.press_button(session.app.graph, session.thread_id, decision, action_id)
            elapsed = time.perf_counter() - started
            notice = view.get("notice")
            if notice in BUTTON_NOTICES:                 # 실행 없이 안내만 (새 답변·새 근거로 기록하지 않음)
                self._set_card(session, view)
                return self._done(session, notice=notice)
            session.messages.append({"role": "user", "kind": "decision", "text": label})
            kind, text = ("error" if notice else "answer"), view.get("answer") or notice or ""
            execution = (view.get("debug") or {}).get("execution_result")
            applied = isinstance(execution, dict) and execution.get("applied") is True
            if notice:                                   # 그래프 오류: 저장 전인지 뒤인지 답변만으로는 알 수 없다
                text = self._error_text(session, kind_of_action, action_id)
            elif decision == "approve" and not applied and self._saved(session, kind_of_action, action_id):
                # 실행 함수가 저장을 마친 뒤 오류를 낸 경우: 그래프 문장('성공으로 기록하지 않았습니다')과 실제 파일이 다르다.
                kind, text = "error", SAVED_TEXT[True]
            session.messages.append({"role": "assistant", "kind": kind, "text": text})
            session.dev = self._dev(session, view, elapsed, button=decision)
            self._set_card(session, view)
            return self._done(session)
        except Exception as error:  # noqa: BLE001
            log(f"press 처리 오류: {type(error).__name__}: {scrub(error)}")
            session.messages.append({"role": "assistant", "kind": "error",
                                     "text": self._error_text(session, kind_of_action, action_id)})
            try:                                         # 카드는 그래프의 실제 대기 상태에 맞춘다
                self._set_card(session, sg.turn_view(session.app.graph, session.thread_id))
            except Exception:  # noqa: BLE001
                session.card, session.card_action_id = None, None
            return self._done(session)
        finally:
            self._release(session)

    def _saved(self, session: DemoSession, kind: Any, action_id: Any) -> bool | None:
        """저장 기록을 읽기만 해서 이 action_id가 저장됐는지 본다. True 저장됨 · False 없음 · None 확인하지 못함"""
        try:
            if kind == "request_caregiver_help":
                out = session.app.read_living_records()
                if any(r.get("action_id") == action_id for r in out.get("records") or []):
                    return True
                # 읽기 오류이거나 깨진 줄이 있으면 그 줄이 이 요청일 수 있으므로 '없음'이라고 단정하지 않는다.
                return None if out.get("status") == "error" or out.get("skipped") else False
            if kind in ("create_schedule", "update_schedule", "cancel_schedule", "complete_schedule"):
                return any(h.get("action_id") == action_id for h in session.app.store.load()["action_history"])
        except Exception as error:  # noqa: BLE001
            log(f"저장 기록 확인 실패: {type(error).__name__}")
        return None

    def _error_text(self, session: DemoSession, kind: Any, action_id: Any) -> str:
        return SAVED_TEXT[self._saved(session, kind, action_id)]

    # %% 3-7. 상담 끝내기·새 대화·시연 초기화
    def end_consultation(self, session_id: Any, token: Any) -> dict[str, Any]:
        session, early = self._begin(session_id, token)
        if early is not None:
            return early
        assert session is not None
        try:
            self._accept(session)
            view = sg.end_consultation(session.app.graph, session.thread_id)
            session.messages.append({"role": "assistant", "kind": "notice", "text": view.get("answer") or ""})
            self._set_card(session, view)
            return self._done(session)
        finally:
            self._release(session)

    def new_conversation(self, session_id: Any, token: Any) -> dict[str, Any]:
        session, early = self._begin(session_id, token)
        if early is not None:
            return early
        assert session is not None
        try:
            self._accept(session)
            self._clear_conversation(session)    # 이전 대화방은 더 이상 참조하지 않으므로 이전 카드는 실행될 수 없다
            return self._done(session, keep_input="")
        finally:
            self._release(session)

    def reset_demo(self, session_id: Any, token: Any) -> dict[str, Any]:
        session, early = self._begin(session_id, token)
        if early is not None:
            return early
        assert session is not None
        try:
            self._accept(session)
            # 새 data 폴더에 초기 일정·빈 기록으로 새 앱을 만든다. 옛 폴더는 세션 정리 때 함께 지운다(읽는 중 보호).
            session.app = self._build_app(session.folder / f"data_{session.data_gen + 1}")
            session.data_gen += 1
            self._clear_conversation(session)
            return self._done(session, notice=TEXT["reset_done"], keep_input="")
        except Exception as error:  # noqa: BLE001
            log(f"초기화 실패: {scrub(error)}")
            return self._done(session, notice="초기화하지 못했어요. 기존 시연 데이터는 그대로예요.")
        finally:
            self._release(session)

    def _clear_conversation(self, session: DemoSession) -> None:
        session.generation += 1
        session.thread_id = sg.new_thread_id()
        session.messages, session.snapshots, session.latest_ref = [], {}, None
        session.card, session.card_action_id, session.active_feature, session.dev = None, None, None, None

    # %% 3-8. 읽기 전용: 세션 화면·패널
    def session_view(self, session_id: Any) -> dict[str, Any]:
        session = self.get(session_id)
        if session is None:
            return {**self._unavailable_vm(), "status": {"level": "unavailable", "text": TEXT["session_missing"]}}
        self._touch(session)
        return self.view(session)

    def panel(self, session_id: Any, kind: Any, day: Any = None, ref: Any = None) -> dict[str, Any]:
        # 세션 찾기와 '읽는 중' 표시를 같은 잠금 안에서 한다. (그 사이에 정리되어 지워진 폴더를 읽는 일 방지)
        with self.guard:
            session = self.sessions.get(session_id) if isinstance(session_id, str) else None
            if session is not None:
                session.readers += 1
        if session is None:
            return {"panel": None, "rev": 0, "generation": 0}
        self._touch(session)
        try:
            # 번호를 데이터보다 먼저 읽는다. 읽는 도중 바뀌면 번호가 낮게 남아 화면이 다시 읽는다.
            rev, generation = session.rev, session.generation
            app = session.app
            if kind == "schedule":
                panel = self._schedule_panel(app, "내일" if day == "내일" else "오늘")
            elif kind == "records":
                panel = self._records_panel(app)
            elif kind == "evidence":
                snap = session.snapshots.get(ref if isinstance(ref, str) else (session.latest_ref or ""))
                panel = {"kind": "evidence", **(snap or {"docs": [], "weather": None, "answer_label": None})}
            else:
                panel = {"kind": "guide"}
            return {"panel": panel, "rev": rev, "generation": generation, "dev": session.dev}
        finally:
            with self.guard:
                session.readers -= 1

    def _schedule_panel(self, app: Any, day_name: str) -> dict[str, Any]:
        """요청한 날짜(오늘·내일)의 일정을 그대로 돌려준다. day 값은 요청과 항상 같다(화면 선택과 내용 일치)."""
        now = app.store.clock()
        day = now.astimezone(KST).date() + timedelta(days=1 if day_name == "내일" else 0)
        base = {"kind": "schedule", "day": day_name, "day_label": f"{day_name} · {day_text(day)}",
                "basis": f"기준: 한국 시각 {now.month}월 {now.day}일 {clock_text(now)}"}
        try:
            doc = app.store.load()
        except ss.ScheduleStoreError as error:
            return {**base, "status": "error", "items": [], "message": scrub(error)}
        items = []
        for item in sv.schedules_on(doc, day):
            start, end = sv.interval(item)
            items.append({"time": f"{sv.korean_time(start)}~{sv.korean_time(end)}", "title": item.get("title"),
                          "state": sv.STATE_WORDS.get(sv.display_state(item, now), item.get("status")),
                          "locked": item.get("reschedulable") is False, "place": item.get("city")})
        return {**base, "status": "ok", "items": items}

    def _records_panel(self, app: Any) -> dict[str, Any]:
        out = app.read_living_records()
        if out.get("status") == "error":
            return {"kind": "records", "status": "error", "items": [], "message": "기록 파일을 읽지 못했어요."}
        rows = []
        for record in reversed(out.get("records") or []):
            when = ss.parse_iso(record.get("executed_at"))
            items = ", ".join(f"{i.get('name')} {i.get('quantity')}{i.get('unit') or ''}" for i in record.get("items") or []
                              if isinstance(i, dict))
            rows.append({"when": f"{when.month}월 {when.day}일 {clock_text(when)}" if when else "시각 확인 안 됨",
                         "items": items, "message": record.get("message")})
        return {"kind": "records", "status": "ok", "items": rows, "skipped": out.get("skipped") or 0}

    # %% 4. 턴 결과를 화면 값으로 바꾸기 (화이트리스트)
    def _last_result(self, session: DemoSession) -> dict[str, Any]:
        """메시지 턴 직후 State의 last_result를 읽기만 한다. (turn_view에 없는 예보·사용량·모델명용)"""
        try:
            values = session.app.graph.get_state(sg.run_config(session.thread_id)).values
            last = values.get("last_result")
            return last if isinstance(last, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _snapshot(self, view: dict[str, Any], last: dict[str, Any]) -> dict[str, Any]:
        docs = []
        for e in view.get("evidence") or []:
            if not isinstance(e, dict):
                continue
            docs.append({"title": e.get("title"), "publisher": e.get("publisher"), "page": e.get("pdf_page"),
                         "url": e.get("url"), "excerpt": str(e.get("content") or "")[:MAX_EXCERPT],
                         "region": e.get("region"), "doc_type_text": living_rag.DOC_TYPE_WORDS.get(e.get("doc_type"))})
        weather = self._weather_panel(last) if (view.get("debug") or {}).get("feature") == "A" else None
        now = now_kst()
        answer = str(view.get("answer") or "").replace("\n", " ")
        return {"docs": docs, "weather": weather, "count": len(docs) + (1 if weather else 0),
                "answer_label": f"{clock_text(now)} 답변 · “{answer[:30]}{'…' if len(answer) > 30 else ''}”"}

    def _weather_panel(self, last: dict[str, Any]) -> dict[str, Any] | None:
        weather = last.get("weather")
        if not isinstance(weather, dict) or not weather.get("slots"):
            return None
        slots = [s for s in weather["slots"] if isinstance(s, dict)]
        times = []
        for s in slots:
            start = ss.parse_iso(s.get("hour_start"))
            times.append(f"{start.hour:02}:00" if start else "?")
        fields = []
        for key, (label, unit) in od.FIELDS.items():
            fields.append([label, [f"{s[key]:g}{unit}" if isinstance(s.get(key), (int, float)) else "정보 없음"
                                   for s in slots]])
        missing = any(s.get("missing_fields") for s in slots) or bool(weather.get("failed_windows"))
        fetched = ss.parse_iso(weather.get("fetched_at"))
        return {"city": weather.get("city"), "date_label": weather.get("date_label") or weather.get("date"),
                "label": weather.get("label"), "times": times, "fields": fields, "status": "ok",
                "missing_note": "일부 값은 예보에 없어 ‘정보 없음’으로 표시했어요. (0과 다름)" if missing else None,
                "source": "Open-Meteo (CC BY 4.0)", "fetched_at": clock_text(fetched) if fetched else None}

    def _facts(self, last: dict[str, Any]) -> dict[str, Any] | None:
        """답변 아래 한 줄 예보 요약: 백엔드가 조회한 모든 구간의 값만 쓴다. 없으면 None
        (7-6 BUG-08 보완) 첫 구간만 보여 주면 조회한 시간대 전체의 예보처럼 보여, 제목에 모든 시간대를, 값에 최저~최고 범위를 쓴다."""
        weather = last.get("weather")
        if not isinstance(weather, dict) or not weather.get("slots"):
            return None
        slots = [s for s in weather["slots"] if isinstance(s, dict)]
        # 1. 제목: 한 시간씩 이어지면 '11~14시'(마지막 구간의 끝, 자정은 24시), 떨어져 있으면 '9시·12시·15시'
        #    조회하지 않은 시각을 범위에 넣지 않고, 시각을 하나라도 모르면 시각을 쓰지 않는다.
        starts = [start for start in (ss.parse_iso(s.get("hour_start")) for s in slots) if start]
        if not slots or len(starts) < len(slots):
            hours = ""
        elif len(starts) > 1 and all(b - a == timedelta(hours=1) for a, b in zip(starts, starts[1:])):
            hours = f"{starts[0].hour}~{(starts[-1].hour + 1)}시 "
        else:
            hours = "·".join(f"{start.hour}시" for start in starts) + " "

        # 2. 값: 모두 같으면 값 하나, 다르면 범위. 빠진 값은 0으로 바꾸지 않고, 일부만 빠졌으면 범위 뒤에 알린다.
        def value(key: str, unit: str) -> str:
            known = [s[key] for s in slots if isinstance(s.get(key), (int, float))]
            if not known:
                return "정보 없음"
            low, high = min(known), max(known)
            text = f"{low:g}{unit}" if low == high else f"{low:g}~{high:g}{unit}"
            return text if len(known) == len(slots) else f"{text} (일부 정보 없음)"
        return {"title": f"{hours}{weather.get('city')} 예보",
                "items": [["기온", value("temperature_c", "°C")], ["체감", value("apparent_temperature_c", "°C")],
                          ["바람", value("wind_speed_mps", "m/s")], ["강수확률", value("precipitation_probability_pct", "%")]]}

    def _set_card(self, session: DemoSession, view: dict[str, Any]) -> None:
        """turn_view.pending을 화면 카드로. 구조화 값은 그래프가 대기 중인 제안 payload에서 읽기만 한다."""
        session.active_feature = view.get("active_feature")
        pending = view.get("pending")
        if not isinstance(pending, dict) or not pending.get("action_id"):
            session.card, session.card_action_id = None, None
            return
        kind = pending.get("type")
        title, approve, reject = CARD_TEXT.get(kind, ("확인이 필요해요", "승인하기", "거절하기"))
        card = {"action_id": pending["action_id"], "type": kind, "title": title, "summary": pending.get("summary"),
                "preview": pending.get("preview"), "approve_label": approve, "reject_label": reject,
                "mock": kind == "request_caregiver_help"}
        try:
            action = sg.waiting_action(session.app.graph, session.thread_id) or {}
        except Exception:  # noqa: BLE001
            action = {}
        payload = action.get("payload") if isinstance(action.get("payload"), dict) else {}
        if action.get("action_id") == pending["action_id"]:
            card.update(self._card_structure(kind, payload))
        session.card, session.card_action_id = card, pending["action_id"]

    def _card_structure(self, kind: Any, payload: dict[str, Any]) -> dict[str, Any]:
        if kind == "request_caregiver_help":
            items = [{"name": i.get("name"), "quantity": i.get("quantity"), "unit": i.get("unit")}
                     for i in payload.get("items") or [] if isinstance(i, dict) and i.get("name")]
            message = payload.get("message") if isinstance(payload.get("message"), str) else None
            return {"items": items or None, "message": message}
        operation = payload.get("operation")
        if operation not in ("create", "update", "cancel", "complete"):
            return {}

        def side(snap: Any) -> dict[str, Any] | None:
            if not isinstance(snap, dict):
                return None
            start, end = ss.parse_iso(snap.get("start_at")), ss.parse_iso(snap.get("end_at"))
            if not start or not end:
                return None
            return {"when": f"{day_text(start.date())} {sv.korean_time(start)}~{sv.korean_time(end)}", "title": snap.get("title")}
        before, after = side(payload.get("before")), side(payload.get("after"))
        labels = {"create": (None, "새 일정"), "update": ("지금", "바꾼 뒤"), "cancel": ("취소할 일정", None),
                  "complete": ("완료로 표시할 일정", None)}[operation]
        change = {"before": before if labels[0] else None, "after": after if labels[1] else None,
                  "before_label": labels[0], "after_label": labels[1]}
        facts = [f"이유: {payload['reason']}"] if isinstance(payload.get("reason"), str) and payload["reason"] else []
        return {"change": change if (change["before"] or change["after"]) else None, "facts": facts or None}

    def _dev(self, session: DemoSession, view: dict[str, Any], elapsed: float, *, last: dict[str, Any] | None = None,
             error: bool = False, button: str | None = None) -> dict[str, Any]:
        debug = view.get("debug") or {}
        last = last or {}
        usage = last.get("usage") if isinstance(last.get("usage"), dict) else {}
        llm = last.get("llm") if isinstance(last.get("llm"), dict) else {}
        routing = debug.get("routing") if isinstance(debug.get("routing"), dict) else {}
        execution = debug.get("execution_result") if isinstance(debug.get("execution_result"), dict) else {}
        turn_rows = [("기능 분기", {"A": "A (외출·날씨)", "B": "B (생활지원)", "S": "일정", "system": "시스템"}.get(
                         debug.get("feature"), debug.get("feature"))),
                     ("경로(route)", debug.get("route")), ("상태", debug.get("status")),
                     ("세부 코드", debug.get("detail_code")), ("답변 출처", debug.get("answer_source")),
                     ("최종 경로(routing)", routing.get("final_route")),
                     ("날씨 조회 수", usage.get("weather_calls")), ("RAG 검색 수", usage.get("rag_searches")),
                     ("처리 시간", f"{elapsed:.1f}초"), ("오류 턴", "예" if error else None)]
        if button:
            turn_rows += [("버튼", button), ("실행 결과", execution.get("status")),
                          ("반영 여부", {True: "반영됨", False: "반영 안 됨"}.get(execution.get("applied")))]
        trace = []
        for event in debug.get("tool_trace") or []:
            if not isinstance(event, dict):
                continue
            parts = [str(event.get(k)) for k in ("tool", "stage", "status") if event.get(k) is not None]
            inputs = event.get("input") if isinstance(event.get("input"), dict) else {}
            shown = [f"{k}={inputs[k]}" for k in SAFE_TRACE_INPUTS if k in inputs]
            if isinstance(inputs.get("question"), str):
                shown.append(f"질의={inputs['question'][:MAX_QUERY]}")
            if event.get("result_count") is not None:
                shown.append(f"결과 {event['result_count']}건")
            trace.append(" · ".join(parts) + (f" ({', '.join(shown)})" if shown else ""))
        for entry in debug.get("action_log") or []:
            if isinstance(entry, dict) and entry.get("event"):
                trace.append(f"기록: {entry['event']}" + (f" · {entry.get('type')}" if entry.get("type") else ""))
        return {"groups": [{"title": "모델", "rows": [("LLM 모델", llm.get("model")), ("LLM 호출 수", usage.get("llm_calls"))]},
                           {"title": "실행 환경", "rows": self.runtime.runtime_rows()},
                           {"title": "이번 턴 처리", "rows": turn_rows}],
                "trace": [scrub(t, 200) for t in trace]}

    # %% 5. 화면 모델
    def view(self, session: DemoSession, *, notice: str | None = None, keep_input: str | None = None) -> dict[str, Any]:
        # 토큰 → 처리 중 표시 순서로 읽는다(_accept와 반대). 처리 중인 세션의 새 토큰이 화면에 나가지 않는다.
        token, busy = session.token, session.processing
        messages = session.messages[-MAX_MESSAGES:]
        latest = session.snapshots.get(session.latest_ref or "")
        return {"session_id": session.session_id, "token": "" if busy else token, "rev": session.rev,
                "generation": session.generation, "needs_refresh": busy,
                "status": self.runtime.status(), "messages": messages, "notice": notice, "card": session.card,
                "can_end_consultation": session.active_feature == "B", "busy": busy, "input_text": keep_input,
                "panel": None, "dev": session.dev,
                "latest_evidence": {"ref": session.latest_ref, "count": latest["count"]} if latest else None}
