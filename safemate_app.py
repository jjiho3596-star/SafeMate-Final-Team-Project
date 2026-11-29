"""SafeMate 공통 앱 조립 함수 (6단계: A·일정·B 통합)

핵심 요약
- 콘솔 실행기(run_safemate.py)와 7단계 Gradio 화면이 같은 순서로 프로그램을 준비하도록 한 곳에 모은다.
  1. 일정 저장소 준비 → 2. 임베딩 장치 자동 선택(CUDA → XPU → CPU) → 3. 같은 장치로 B 생활지원 색인 준비
  → 4. 기존 공통 그래프(build_graph)에 A·일정·B 연결 → 5. 장치·색인·Ollama 상태 보고
- 새 그래프를 만들지 않는다. 승인 구조(approval은 그래프 execute 노드만 붙임)도 그대로다.
- B 모의 기록 경로는 시작할 때 한 번 정해 실행 함수·기록 읽기 함수에 함께 묶는다.
  SAFEMATE_ACTION_LOG 환경변수는 읽기만 하고 바꾸지 않는다. (같은 프로세스의 다른 앱·테스트와 기록이 섞이지 않음)
- 화면은 이후 safemate_graph의 send_message·press_button·end_consultation·turn_view만 부르면 된다.
"""

# %% 공통 라이브러리
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import b_living
import device_utils as du
import living_rag
import safemate_graph as sg
import schedule_service as sv
import schedule_store as ss


class AppStartError(RuntimeError):
    """그래프를 만들 수 없을 때(임베딩 장치 없음·장치 불일치). 화면은 message를 그대로 보여 준다."""


@dataclass
class SafeMateApp:
    """그래프 하나를 모든 상담(thread_id)이 함께 쓴다. 색인·저장소 객체는 그래프 State에 넣지 않는다."""

    graph: Any
    store: ss.ScheduleStore
    living_index: Any
    action_log_path: Path
    report: dict[str, Any]

    def read_living_records(self) -> dict[str, Any]:
        """B 모의 요청 기록 읽기 (읽기 전용, 일정 하루 정리와 같은 함수)"""
        return sv.read_living_action_log(self.action_log_path)


# %% 1. 기록 경로 결정
# 핵심 요약: 인자 → 기존 환경변수 값(읽기만) → 기본 경로. b_living 공개 함수의 규칙과 같은 순서다.
def resolve_action_log_path(action_log_path: str | Path | None = None) -> Path:
    if action_log_path is not None:
        return Path(action_log_path).expanduser()
    configured = os.environ.get("SAFEMATE_ACTION_LOG")
    return Path(configured).expanduser() if configured else b_living.DEFAULT_ACTION_LOG


# %% 2. 앱 만들기
# 핵심 요약: B 색인은 A와 같은 임베딩 장치로 준비한다. 색인 준비에 실패하면 B를 단순 단어 검색으로 바꾸지 않고,
# 검색할 때마다 실패를 알리는 객체를 연결해 B가 tool_error로 정직하게 안내하게 한다.
def create_app(device: str = "auto", *, schedule_path: str | Path | None = None,
               action_log_path: str | Path | None = None, living_data_dir: str | Path | None = None,
               living_cache_dir: str | Path | None = None, include_ollama: bool = True,
               b_runner: Any = None) -> SafeMateApp:
    """SafeMate 앱을 준비한다. 임베딩 장치를 고르지 못하거나 A·B 장치가 다르면 AppStartError."""
    # 1. 일정 저장소 (경로를 주지 않으면 기존 기본 경로·SAFEMATE_SCHEDULE_PATH 규칙)
    store = ss.ScheduleStore(schedule_path) if schedule_path is not None else ss.ScheduleStore()
    store.ensure_initialized()

    # 2. 임베딩 장치 선택: A 그래프와 B 색인이 같은 MiniLM 장치를 쓴다.
    selection = du.select_embedding_device(device)
    if not selection["ok"]:
        raise AppStartError(f"임베딩 장치를 준비하지 못했어요: {selection.get('error')}")
    selected = selection["selected"]

    # 3. B 생활지원 색인 (PDF가 같으면 재사용) + 장치 일치 확인
    try:
        living_index: Any = living_rag.prepare_living_index(selected, data_dir=living_data_dir,
                                                            cache_dir=living_cache_dir)
        check = sg._index_check(living_index, selected, selection["device"])
        if check["status"] != "match":
            raise AppStartError(f"B 색인 장치 확인 실패: {check['message']}")
    except living_rag.LivingRagError as error:
        living_index = living_rag.UnavailableLivingIndex(error.status, str(error))

    # 4. 기존 공통 그래프에 연결. B 장치는 이미 MiniLM으로 고른 값을 명시로 넘긴다(그래프의 B auto 동작은 바꾸지 않음).
    log_path = resolve_action_log_path(action_log_path)
    graph = sg.build_graph(
        a_device=selected, schedule_store=store,
        b_runner=b_runner or b_living.run_living_support, b_device=selected, b_index=living_index,
        b_executor=b_living.make_living_executor(log_path),
        life_record_reader=lambda: sv.read_living_action_log(log_path))

    # 5. 보고: A 장치 선택 결과는 앱이 고른 값, B 색인 요약, Ollama 추론 상태(임베딩과 따로)
    report = sg.runtime_report(graph, include_ollama=include_ollama)
    report["a"]["selection"] = selection
    report["living_index"] = living_rag.index_summary(living_index)
    report["action_log"] = log_path.name
    return SafeMateApp(graph, store, living_index, log_path, report)


def startup_summary(app: SafeMateApp) -> list[str]:
    """시작 화면에 보여 줄 B 색인 줄 (콘솔·Gradio 공용)"""
    info = app.report.get("living_index") or {}
    if info.get("status") == "ready":
        return [f"[B 색인] 청크 {info['chunks']}개, {'재사용' if info['reused'] else '새로 만듦'}, 장치 {info['device']}"]
    return [f"[B 색인 실패] {info.get('message') or info.get('status')} — 생활지원 안내는 '자료를 확인할 수 없음'으로 답합니다."]
