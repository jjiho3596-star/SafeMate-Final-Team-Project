"""SafeMate 7단계 화면 세션·통신 테스트 (백엔드 환경 .venv-xpu 에서 실행, GPU·Ollama 불필요)

핵심 요약
- U층: 입력 정책·토큰·카드 문구·패널 날짜·화면 모델 화이트리스트
- C층: 실제 그래프 + 가짜 A·B·일정 상담 함수 + 실제 일정 저장소·B 모의 기록 함수(임시 폴더) → 승인·거절 결과를 파일과 대조
- K층: 같은 토큰 2회, 이전 토큰, 다른 세션 토큰, 오래된 카드, 동시 승인·거절, 새 대화·초기화 뒤 이전 이벤트, 정리 경쟁
- P층: ui_backend 통신(작업 목록·인자 검사·잘못된 JSON·요청 번호 중복·출력 섞임·크기 상한)과 실제 자식 프로세스 왕복
- L층: (8단계) 모델이 GPU에 없을 때 새 질문 차단·해제, 카드·토큰·입력 유지, A·B 설정 확인 (가짜 상태 사용)
실행: .venv-xpu\\Scripts\\python.exe test_ui_session.py -v
"""

# %% 공통 라이브러리와 테스트 도우미
from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import b_living
import safemate_app
import safemate_graph as sg
import schedule_service as sv
import schedule_store as ss
import test_safemate_graph as tg
import ui_backend
import ui_client
import ui_session as us

ROOT = Path(__file__).resolve().parent
ITEMS = [{"name": "우유", "quantity": 1, "unit": "개"}, {"name": "계란", "quantity": 1, "unit": "판"}]


def help_result() -> dict:
    """B 실행 함수 계약(build_help_message)과 맞는 보호자 도움 요청 제안"""
    action = tg.caregiver_action()
    action["payload"]["message"] = b_living.build_help_message("groceries", copy.deepcopy(ITEMS), "")
    action["summary"] = "보호자께 장보기 도움을 요청합니다."
    return tg.b_result(1, answer="보호자께 도움을 요청할까요?", requires_user_confirmation=True, proposed_action=action)


class FakeSchedule:
    """일정 상담 함수 대체: 저장된 '시장 장보기'를 오후 5시로 옮기는 제안을 schedule_service로 만든다."""

    def __init__(self):
        self.calls = 0

    def __call__(self, message, *, store, conversation_state, device, index, now, context):
        self.calls += 1
        doc = store.load()
        market = next(s for s in doc["schedules"] if s["title"] == "시장 장보기")
        start = ss.parse_iso(market["start_at"]).replace(hour=17)
        made = sv.propose_update(doc, market, start, now, reason="사용자 요청")
        return {"status": "ok", "route": "schedule", "answer": "시장 장보기를 오후 5시로 옮길까요?",
                "conversation_state": {}, "requires_user_confirmation": True, "proposed_action": made["action"],
                "decision": {"operation": "update"}, "tool_trace": []}


def factory(a_results=(), b_results=(), schedule=None, wrap_executor=lambda real: real):
    """세션 앱 대신 쓰는 가짜 앱 공장: 실제 그래프·저장소·B 실행 함수 + 가짜 상담 함수"""
    def build(schedule_path: Path, log_path: Path):
        store = ss.ScheduleStore(schedule_path)
        store.ensure_initialized()
        graph = sg.build_graph(a_runner=tg.FakeOuting(*copy.deepcopy(list(a_results))),
                               b_runner=tg.FakeLiving(*copy.deepcopy(list(b_results))), schedule_store=store,
                               schedule_runner=schedule, b_executor=wrap_executor(b_living.make_living_executor(log_path)),
                               life_record_reader=lambda: sv.read_living_action_log(log_path))
        return safemate_app.SafeMateApp(graph, store, None, log_path, {})
    return build


class SessionCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = us.UiRuntime(device="cpu", report={"ollama": {"server_running": True, "model_installed": True},
                                                          "living_index": {"status": "ready"}})

    def registry(self, **kw) -> us.SessionRegistry:
        return us.SessionRegistry(self.runtime, app_factory=factory(**kw), base_dir=Path(self.temp.name))

    def log_lines(self, reg, sid) -> list[dict]:
        path = reg.get(sid).data_dir / "mock_action_log.jsonl"
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def help_flow(self, reg):
        vm = reg.open_session()
        sid = vm["session_id"]
        vm = reg.send(sid, vm["token"], "장보기가 힘들어요")
        return sid, vm


A_TO_B = [tg.a_result(1, route="living_support")]
A_TO_S = [tg.a_result(1, route="schedule_change", intent="schedule_change")]


# %% U층: 입력 정책·토큰·화면 모델
class U_Policy(SessionCase):
    def test_U01_open_session_view(self):
        """U-01 새 세션: 무작위 32자 세션 id·토큰, 대화 없음, 상태 ok, JSON으로 바꿀 수 있음"""
        vm = self.registry().open_session()
        self.assertEqual((len(vm["session_id"]), len(vm["token"]), vm["messages"], vm["status"]["level"]), (32, 32, [], "ok"))
        json.dumps(vm, ensure_ascii=True)

    def test_U03_empty_and_long_input_keep_card(self):
        """U-03~05 빈 입력·공백·601자는 그래프를 부르지 않고 카드·토큰·입력 문장을 유지, 600자는 접수"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        card, token = vm["card"]["action_id"], vm["token"]
        for text in ("", "   \n ", "가" * 601):
            with self.subTest(len=len(text)):
                out = reg.send(sid, token, text)
                self.assertEqual((out["card"]["action_id"], out["token"]), (card, token))
                self.assertEqual(out["input_text"], text)
                self.assertTrue(out["notice"])
        self.assertIsNotNone(sg.waiting_action(reg.get(sid).app.graph, reg.get(sid).thread_id))   # 카드가 그대로 대기 중
        ok = reg.send(sid, token, "가" * 600)
        self.assertNotEqual(ok["token"], token)

    def test_U06_card_labels_and_structure(self):
        """U-06·07 B 카드: 버튼 문구·모의 표시·물품·보호자 문장은 백엔드 payload 값 그대로"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        _, vm = self.help_flow(reg)
        card = vm["card"]
        self.assertEqual((card["title"], card["approve_label"], card["reject_label"], card["mock"]),
                         ("도움 요청 확인", "도움 요청 기록하기", "요청하지 않기", True))
        self.assertEqual(card["items"], ITEMS)
        self.assertEqual(card["message"], help_result()["proposed_action"]["payload"]["message"])

    def test_U10_end_consultation_only_for_b(self):
        """U-10 상담 끝내기 버튼은 B가 추가 질문 중일 때만"""
        reg = self.registry(a_results=A_TO_B, b_results=[tg.b_question(1)])
        _, vm = self.help_flow(reg)
        self.assertTrue(vm["can_end_consultation"])
        reg2 = self.registry(a_results=[tg.a_result(1)])
        vm2 = reg2.open_session()
        self.assertFalse(reg2.send(vm2["session_id"], vm2["token"], "오늘 날씨")["can_end_consultation"])

    def test_U12_schedule_panel_day_matches_request(self):
        """U-12 일정 패널은 요청한 날짜를 그대로 돌려준다 (오늘→내일→오늘 반복)"""
        reg = self.registry()
        sid = reg.open_session()["session_id"]
        for day in ("오늘", "내일", "오늘", "내일", "오늘"):
            panel = reg.panel(sid, "schedule", day)["panel"]
            self.assertEqual(panel["day"], day)
            self.assertTrue(panel["day_label"].startswith(day))
        titles = [i["title"] for i in reg.panel(sid, "schedule", "내일")["panel"]["items"]]
        self.assertEqual(titles, ["시장 장보기", "복지관 방문"])

    def test_U12b_schedule_read_error_differs_from_empty(self):
        """U-12b 일정 파일 손상은 '일정 없음'이 아니라 읽기 오류로 알린다"""
        reg = self.registry()
        sid = reg.open_session()["session_id"]
        (reg.get(sid).data_dir / "schedule_store.json").write_text("{깨진 파일", encoding="utf-8")
        panel = reg.panel(sid, "schedule", "오늘")["panel"]
        self.assertEqual(panel["status"], "error")

    def test_U13_records_missing_is_empty_ok(self):
        """U-13 기록 파일이 아직 없으면 오류가 아니라 '기록 없음'"""
        reg = self.registry()
        sid = reg.open_session()["session_id"]
        self.assertEqual((reg.panel(sid, "records")["panel"]["status"], reg.panel(sid, "records")["panel"]["items"]),
                         ("ok", []))

    def test_U19_dev_info_whitelist(self):
        """U-19 개발자 정보에는 화이트리스트 값만: 프롬프트·질의 전문·절대 경로가 없다"""
        trace = [{"tool": "ollama_chat", "stage": "answer", "status": "ok", "input": {"model": "qwen", "prompt": "비밀 프롬프트"}},
                 {"tool": "search", "status": "error", "input": {"question": "가" * 200},
                  "message": "C:\\Users\\someone\\secret.txt 없음"}]
        reg = self.registry(a_results=[tg.a_result(1, tool_trace=trace, llm={"model": "qwen2.5:3b", "calls": ["원문"]})])
        vm = reg.open_session()
        out = reg.send(vm["session_id"], vm["token"], "날씨")
        text = json.dumps(out["dev"], ensure_ascii=False)
        self.assertNotIn("비밀 프롬프트", text)
        self.assertNotIn("원문", text)
        self.assertNotIn("가" * 81, text)
        self.assertIn("qwen2.5:3b", text)

    def test_U20_unavailable_runtime(self):
        """U-20 시작 점검 실패면 세션을 만들지 않고 '실행할 수 없어요' 상태"""
        runtime = us.UiRuntime(device=None, error="DeviceSelectionError: 없음")
        reg = us.SessionRegistry(runtime, base_dir=Path(self.temp.name))
        vm = reg.open_session()
        self.assertEqual((vm["status"]["level"], vm["session_id"]), ("unavailable", ""))

    def test_U21_error_turn_has_no_old_evidence(self):
        """U-21 그래프 오류 턴은 '[오류]' 답변이고 이전 턴 근거를 붙이지 않는다"""
        ev = {"evidence_id": "E1", "text": "공식 안내", "publisher": "기관", "title": "문서", "pdf_page": 1, "url": None}
        reg = self.registry(a_results=[tg.a_result(1, official_guidance=[ev]), RuntimeError("고장")])
        vm = reg.open_session()
        first = reg.send(vm["session_id"], vm["token"], "첫 질문")
        self.assertEqual(first["messages"][-1]["evidence_count"], 1)
        second = reg.send(vm["session_id"], first["token"], "둘째 질문")
        last = second["messages"][-1]
        self.assertNotIn("evidence_count", last)

    # 예보 요약(BUG-08): 조회한 모든 시간대를 대표하는지 본다. 조회하지 않은 시각을 포함하거나 빠진 값을 0으로 바꾸지 않는다.
    def weather(self, *hours, day="2026-12-01", **values) -> dict:
        """hours 시각의 예보. values는 항목별 값 목록(없는 항목은 10·8·2·30)"""
        base = {"temperature_c": 10, "apparent_temperature_c": 8, "wind_speed_mps": 2, "precipitation_probability_pct": 30,
                "precipitation_mm": 0}
        slots = [{"hour_start": f"{day}T{hour:02}:00+09:00", "missing_fields": [],
                  **{key: (values[key][n] if key in values else default) for key, default in base.items()}}
                 for n, hour in enumerate(hours)]
        return {"city": "인천", "slots": slots}

    def facts(self, weather) -> dict:
        out = self.registry()._facts({"weather": weather})
        self.assertEqual([label for label, _ in out["items"]], ["기온", "체감", "바람", "강수확률"])
        return {"title": out["title"], **dict(out["items"])}

    def test_U22_facts_cover_every_fetched_hour(self):
        """U-22 (BUG-08) 여러 시간대를 조회했으면 제목에 모든 시간대를, 값에 전체 범위를 보여 준다. 한 시간대는 기존과 같다"""
        one = self.facts(self.weather(15, temperature_c=[4.1]))
        self.assertEqual((one["title"], one["기온"], one["강수확률"]), ("15시 인천 예보", "4.1°C", "30%"))
        many = self.facts(self.weather(11, 12, 13, temperature_c=[12, 14, 13], precipitation_probability_pct=[10, 80, 40]))
        self.assertEqual((many["title"], many["기온"], many["강수확률"]), ("11~14시 인천 예보", "12~14°C", "10~80%"))
        self.assertEqual((many["체감"], many["바람"]), ("8°C", "2m/s"))             # 모두 같으면 값 하나
        cold = self.facts(self.weather(6, 7, temperature_c=[-5.5, -3]))
        self.assertEqual((cold["title"], cold["기온"]), ("6~8시 인천 예보", "-5.5~-3°C"))

    def test_U23_facts_title_lists_separate_hours(self):
        """U-23 (BUG-08) 이어지지 않는 시간대(대표 시각·중간 구간 조회 실패)는 범위로 묶지 않고, 자정까지는 24시로 적는다"""
        self.assertEqual(self.facts(self.weather(9, 12, 15))["title"], "9시·12시·15시 인천 예보")
        self.assertEqual(self.facts(self.weather(11, 13))["title"], "11시·13시 인천 예보")
        self.assertEqual(self.facts(self.weather(21, 22, 23))["title"], "21~24시 인천 예보")
        broken = self.weather(11, 12)
        broken["slots"][1]["hour_start"] = None
        self.assertEqual(self.facts(broken)["title"], "인천 예보")       # 시각을 하나라도 모르면 추측하지 않는다

    def test_U24_facts_keep_zero_and_missing_apart(self):
        """U-24 (BUG-08·점검 13 관련 자동 확인) 0은 값으로, 모두 없으면 '정보 없음', 일부만 없으면 범위와 함께 일부가 없다고 알린다"""
        zero = self.facts(self.weather(11, 12, wind_speed_mps=[0, 0], precipitation_probability_pct=[0, 20]))
        self.assertEqual((zero["바람"], zero["강수확률"]), ("0m/s", "0~20%"))
        missing = self.facts(self.weather(11, 12, 13, temperature_c=[None, None, None], apparent_temperature_c=[0, None, 3],
                                          precipitation_probability_pct=[None, 0, 0]))
        self.assertEqual(missing["기온"], "정보 없음")
        self.assertEqual((missing["체감"], missing["강수확률"]), ("0~3°C (일부 정보 없음)", "0% (일부 정보 없음)"))
        for weather in (None, {}, {"city": "인천", "slots": []}):
            self.assertIsNone(self.registry()._facts({"weather": weather}))

    def test_U25_facts_reach_the_answer_message(self):
        """U-25 (BUG-08) 실제 보내기 경로에서도 답변에 모든 시간대의 요약이 붙고, 근거 패널에는 시간대별 값이 그대로 있다"""
        weather = {**self.weather(11, 12, 13, temperature_c=[12, 14, None]), "fetched_at": "2026-12-01T09:00:00+09:00"}
        reg = self.registry(a_results=[tg.a_result(1, weather=weather)])
        vm = reg.open_session()
        message = reg.send(vm["session_id"], vm["token"], "내일 점심 날씨 어때?")["messages"][-1]
        self.assertEqual((message["facts"]["title"], dict(message["facts"]["items"])["기온"]),
                         ("11~14시 인천 예보", "12~14°C (일부 정보 없음)"))
        panel = reg.panel(vm["session_id"], "evidence", None, message["ref"])["panel"]["weather"]
        self.assertEqual((panel["times"], dict(panel["fields"])["기온"]), (["11:00", "12:00", "13:00"], ["12°C", "14°C", "정보 없음"]))


# %% C층: 승인·거절과 실제 파일 대조
class C_Connection(SessionCase):
    def test_C01_b_approve_writes_once(self):
        """C-01 B 승인: 모의 기록 1줄, 화면에 결정·결과, 카드 사라짐, 기록 패널에 표시"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        self.assertEqual(self.log_lines(reg, sid), [])                       # 승인 전 실행 0
        out = reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")
        self.assertIsNone(out["card"])
        self.assertEqual([m["kind"] for m in out["messages"][-2:]], ["decision", "answer"])
        self.assertEqual(len(self.log_lines(reg, sid)), 1)
        self.assertEqual(len(reg.panel(sid, "records")["panel"]["items"]), 1)

    def test_C02_b_reject_writes_nothing(self):
        """C-02 B 거절: 기록 0줄"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        reg.press(sid, vm["token"], vm["card"]["action_id"], "reject")
        self.assertEqual(self.log_lines(reg, sid), [])

    def test_C03_schedule_approve_changes_store(self):
        """C-03 일정 변경 승인: 카드에 변경 전후 구조, 승인 후 저장소의 시장 장보기가 오후 5시, 이력 1건"""
        reg = self.registry(a_results=A_TO_S, schedule=FakeSchedule())
        vm = reg.open_session()
        sid = vm["session_id"]
        vm = reg.send(sid, vm["token"], "시장 가는 시간 바꿔 줘")
        card = vm["card"]
        self.assertEqual((card["type"], card["approve_label"]), ("update_schedule", "변경하기"))
        self.assertEqual((card["change"]["before_label"], card["change"]["after_label"]), ("지금", "바꾼 뒤"))
        reg.press(sid, vm["token"], card["action_id"], "approve")
        doc = reg.get(sid).app.store.load()
        market = next(s for s in doc["schedules"] if s["title"] == "시장 장보기")
        self.assertEqual(ss.parse_iso(market["start_at"]).hour, 17)
        self.assertEqual(len(doc["action_history"]), 1)

    def test_C04_schedule_reject_keeps_store(self):
        """C-04 일정 변경 거절: 저장소 그대로(이력 0건)"""
        reg = self.registry(a_results=A_TO_S, schedule=FakeSchedule())
        vm = reg.open_session()
        sid = vm["session_id"]
        vm = reg.send(sid, vm["token"], "시장 가는 시간 바꿔 줘")
        reg.press(sid, vm["token"], vm["card"]["action_id"], "reject")
        self.assertEqual(reg.get(sid).app.store.load()["action_history"], [])

    def test_C05_new_message_cancels_card(self):
        """C-05 카드 대기 중 새 질문: 이전 카드 취소 안내, 실행 0"""
        reg = self.registry(a_results=A_TO_B + [tg.a_result(2)], b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        out = reg.send(sid, vm["token"], "오늘 날씨 알려 줘")
        self.assertIsNone(out["card"])
        self.assertIn(sg.CANCELLED, [m["text"] for m in out["messages"]])
        self.assertEqual(self.log_lines(reg, sid), [])

    def test_C07_write_failure_not_success(self):
        """C-07 기록 쓰기 실패(폴더 자리에 파일): 성공으로 표시하지 않는다"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        log = reg.get(sid).data_dir / "mock_action_log.jsonl"
        log.mkdir()                                             # 파일 대신 폴더 → 쓰기 실패
        out = reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")
        self.assertIn(sg.EXECUTION_FAILED, out["messages"][-1]["text"])


# %% K층: 경쟁·토큰
class K_Race(SessionCase):
    def test_K01_same_token_twice_runs_once(self):
        """K-01 같은 토큰·같은 문장 두 번(Enter+클릭): 두 번째는 조용히 무시, 질문 처리 1회"""
        a = [tg.a_result(1), tg.a_result(2)]
        reg = self.registry(a_results=a)
        vm = reg.open_session()
        first = reg.send(vm["session_id"], vm["token"], "날씨")
        second = reg.send(vm["session_id"], vm["token"], "날씨")
        self.assertIsNone(second["notice"])
        self.assertEqual(sum(1 for m in second["messages"] if m["role"] == "user"), 1)
        self.assertEqual(first["token"], second["token"])

    def test_K02_approve_and_reject_concurrently(self):
        """K-02 승인·거절 동시: 하나만 처리, 기록 최대 1줄"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        results = []
        threads = [threading.Thread(target=lambda d=d: results.append(reg.press(sid, vm["token"], vm["card"]["action_id"], d)))
                   for d in ("approve", "reject", "approve", "approve")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertLessEqual(len(self.log_lines(reg, sid)), 1)
        decisions = [m for m in reg.get(sid).messages if m["kind"] == "decision"]
        self.assertEqual(len(decisions), 1)

    def test_K03_old_token_rejected(self):
        """K-03 새 토큰이 발급된 뒤 이전 토큰으로 승인: 실행 0"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        reg.send(sid, vm["token"], "   ")                       # 빈 입력은 토큰을 바꾸지 않음
        old = vm["token"]
        reg.end_consultation(sid, vm["token"])                  # 접수되어 토큰이 바뀜 (카드도 취소)
        out = reg.press(sid, old, vm["card"]["action_id"], "approve")
        self.assertEqual(out["notice"], us.TEXT["stale"])
        self.assertEqual(self.log_lines(reg, sid), [])

    def test_K04_other_session_token(self):
        """K-04 다른 세션의 토큰으로 이 세션의 카드 승인: 실행 0"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        other = reg.open_session()
        out = reg.press(sid, other["token"], vm["card"]["action_id"], "approve")
        self.assertEqual(out["notice"], us.TEXT["stale"])
        out2 = reg.press(other["session_id"], vm["token"], vm["card"]["action_id"], "approve")
        self.assertIn(out2["notice"], (us.TEXT["stale"],))
        self.assertEqual(self.log_lines(reg, sid), [])

    def test_K05_stale_card_and_after_new_conversation(self):
        """K-05 카드가 바뀐 뒤 옛 action_id, 새 대화·초기화 뒤 옛 토큰: 모두 실행 0"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, vm = self.help_flow(reg)
        wrong = reg.press(sid, vm["token"], "0" * 32, "approve")
        self.assertEqual(wrong["notice"], us.TEXT["card_changed"])
        fresh = reg.new_conversation(sid, wrong["token"])
        self.assertEqual(reg.press(sid, wrong["token"], vm["card"]["action_id"], "approve")["notice"], us.TEXT["stale"])
        reset = reg.reset_demo(sid, fresh["token"])
        self.assertEqual(reg.send(sid, fresh["token"], "안녕")["notice"], us.TEXT["stale"])
        self.assertEqual(reset["messages"], [])
        self.assertEqual(self.log_lines(reg, sid), [])

    def test_K06_two_sessions_isolated(self):
        """K-06 두 세션은 폴더·기록이 분리된다"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid1, vm1 = self.help_flow(reg)
        sid2 = reg.open_session()["session_id"]
        reg.press(sid1, vm1["token"], vm1["card"]["action_id"], "approve")
        self.assertEqual((len(self.log_lines(reg, sid1)), len(self.log_lines(reg, sid2))), (1, 0))
        self.assertNotEqual(reg.get(sid1).data_dir, reg.get(sid2).data_dir)

    def test_K10_cleanup_skips_busy_and_reading(self):
        """K-10 정리는 처리 중·읽는 중 세션을 지우지 않고, 지운 세션에 늦게 온 요청은 '세션이 끝났어요'"""
        reg = self.registry()
        vm = reg.open_session()
        s = reg.get(vm["session_id"])
        s.closed_at = us.now_kst() - us.CLOSED_GRACE * 2
        s.lock.acquire()
        self.assertEqual(reg.cleanup(), [])
        s.lock.release()
        s.readers = 1
        self.assertEqual(reg.cleanup(), [])
        s.readers = 0
        self.assertEqual(reg.cleanup(), [vm["session_id"]])
        self.assertFalse(s.folder.exists())
        late = reg.send(vm["session_id"], vm["token"], "늦은 요청")
        self.assertEqual(late["status"]["text"], us.TEXT["session_missing"])


    def test_K11_refresh_many_times_does_not_block(self):
        """K-11 새로고침을 반복해도(이전 화면은 닫힘) 새 화면이 열리고, 열려 있는 화면은 지우지 않는다"""
        reg = self.registry()
        first_open = reg.open_session()["session_id"]                # 계속 열려 있는 다른 창
        for _ in range(us.MAX_SESSIONS * 2):
            vm = reg.open_session()
            self.assertEqual(len(vm["session_id"]), 32, vm["status"]["text"])
            reg.close_session(vm["session_id"])
        self.assertIsNotNone(reg.get(first_open))
        self.assertLessEqual(len(reg.sessions), us.MAX_SESSIONS)

    def test_K12_limit_still_applies_to_open_screens(self):
        """K-12 닫히지 않은 화면이 상한만큼 있으면 새 화면을 거절하고, 닫혔어도 처리 중·읽는 중이면 지우지 않는다"""
        reg = self.registry()
        sids = [reg.open_session()["session_id"] for _ in range(us.MAX_SESSIONS)]
        self.assertEqual(reg.open_session()["session_id"], "")
        for sid in sids[:2]:
            reg.close_session(sid)
        busy, reading = reg.get(sids[0]), reg.get(sids[1])
        busy.lock.acquire()
        reading.readers = 1
        self.assertEqual(reg.open_session()["session_id"], "")
        busy.lock.release()
        reading.readers = 0
        self.assertEqual(len(reg.open_session()["session_id"]), 32)
        self.assertIsNone(reg.get(sids[0]))                          # 먼저 닫힌 화면부터 정리
        self.assertIsNotNone(reg.get(sids[1]))

    def test_K13_used_again_after_disconnect_is_kept(self):
        """K-13 잠깐 끊겨 닫힘으로 알려진 화면을 다시 쓰면 닫힘 표시를 없애고 정리하지 않는다(패널 조회도 사용으로 본다)"""
        for use in ("send", "panel", "view"):
            with self.subTest(use=use):
                reg = self.registry(a_results=[tg.a_result(1)])
                vm = reg.open_session()
                sid = vm["session_id"]
                reg.close_session(sid)
                {"send": lambda: reg.send(sid, vm["token"], "날씨"), "panel": lambda: reg.panel(sid, "records"),
                 "view": lambda: reg.session_view(sid)}[use]()
                self.assertIsNone(reg.get(sid).closed_at)


# %% V층: 처리 중 표시·결과 확인·패널 순번
# 핵심 요약: 승인 처리를 원하는 시점에 멈춰 두고, 처리 중에 읽은 화면·패널이 완료된 것처럼 보이지 않는지 확인한다.
class HeldExecutor:
    """실제 B 실행 함수를 부르되, 저장 앞이나 뒤에서 신호를 기다린다."""

    def __init__(self, before: bool = False, fail_after: bool = False):
        self.before, self.fail_after = before, fail_after
        self.entered, self.go = threading.Event(), threading.Event()

    def wrap(self, real):
        def run(action):
            if self.before:
                self.entered.set()
                self.go.wait(10)
            result = real(action)
            if not self.before:
                self.entered.set()
                self.go.wait(10)
            if self.fail_after:
                raise RuntimeError("저장 뒤 오류")
            return result
        run.log_path = real.log_path
        return run


class V_View(SessionCase):
    def held(self, **kw):
        hold = HeldExecutor(**kw)
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()], wrap_executor=hold.wrap)
        sid, vm = self.help_flow(reg)
        return hold, reg, sid, vm

    def press_in_thread(self, reg, sid, vm):
        out: dict = {}
        worker = threading.Thread(target=lambda: out.update(
            vm=reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")), daemon=True)
        worker.start()
        return worker, out

    def test_V01_view_is_busy_while_processing(self):
        """V-01 저장은 됐지만 처리가 끝나지 않은 동안 session_view는 처리 중(busy)이고 쓸 수 있는 토큰을 주지 않는다"""
        hold, reg, sid, vm = self.held()
        worker, out = self.press_in_thread(reg, sid, vm)
        self.assertTrue(hold.entered.wait(10))
        self.assertEqual(len(self.log_lines(reg, sid)), 1)             # 실제로 저장된 시점
        during = reg.session_view(sid)
        self.assertEqual((during["busy"], during["token"], bool(during.get("needs_refresh"))), (True, "", True))
        hold.go.set()
        worker.join(10)
        after = reg.session_view(sid)
        self.assertEqual((after["busy"], after["token"], after["card"]), (False, out["vm"]["token"], None))
        self.assertEqual(len(reg.panel(sid, "records")["panel"]["items"]), 1)
        self.assertEqual(len(self.log_lines(reg, sid)), 1)

    def test_V02_panel_read_before_write_has_lower_rev(self):
        """V-02 접수 뒤·저장 전에 읽은 패널(옛 데이터)은 완료된 화면보다 낮은 rev를 갖는다"""
        hold, reg, sid, vm = self.held(before=True)
        worker, out = self.press_in_thread(reg, sid, vm)
        self.assertTrue(hold.entered.wait(10))
        early = reg.panel(sid, "records")
        self.assertEqual(early["panel"]["items"], [])
        hold.go.set()
        worker.join(10)
        self.assertLess(early["rev"], out["vm"]["rev"])
        self.assertEqual(reg.panel(sid, "records")["rev"], out["vm"]["rev"])

    def test_V03_generation_changes_on_new_conversation_and_reset(self):
        """V-03 새 대화·초기화는 generation을 올리고, 화면과 패널이 같은 값을 알려 준다. 다른 변경은 올리지 않는다"""
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        sid, first = vm["session_id"], vm["generation"]
        vm = reg.send(sid, vm["token"], "날씨")
        self.assertEqual((vm["generation"], reg.panel(sid, "guide")["generation"]), (first, first))
        vm = reg.new_conversation(sid, vm["token"])
        self.assertEqual((vm["generation"], reg.panel(sid, "guide")["generation"]), (first + 1, first + 1))
        self.assertEqual(reg.reset_demo(sid, vm["token"])["generation"], first + 2)

    def test_V04_error_after_save_is_not_reported_as_failure(self):
        """V-04 저장 뒤 오류: 기록을 읽어 '반영됨'으로 알리고 다시 실행하지 않는다"""
        hold, reg, sid, vm = self.held(fail_after=True)
        hold.go.set()
        out = reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")
        self.assertEqual(len(self.log_lines(reg, sid)), 1)
        text = out["messages"][-1]["text"]
        self.assertIn("저장되어 있어요", text)
        self.assertNotEqual(text, sg.SAFE_ANSWER)

    def test_V05_error_before_save_or_unreadable(self):
        """V-05 그래프 오류: 저장 기록이 없으면 '저장된 기록이 없어요', 기록을 읽지 못하면 '결과 미확인'"""
        original = sg.press_button
        self.addCleanup(setattr, sg, "press_button", original)
        for broken, expected in ((False, "저장된 기록이 없어요"), (True, "결과 미확인")):
            with self.subTest(broken=broken):
                reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
                sid, vm = self.help_flow(reg)
                if broken:
                    (reg.get(sid).data_dir / "mock_action_log.jsonl").mkdir()
                sg.press_button = lambda *a: (_ for _ in ()).throw(RuntimeError("고장"))
                out = reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")
                sg.press_button = original
                self.assertIn(expected, out["messages"][-1]["text"])

    def test_V06_schedule_error_after_save(self):
        """V-06 일정 저장 뒤 오류도 저장 이력(action_history)으로 확인한다"""
        original = sg.press_button
        self.addCleanup(setattr, sg, "press_button", original)
        reg = self.registry(a_results=A_TO_S, schedule=FakeSchedule())
        vm = reg.open_session()
        sid = vm["session_id"]
        vm = reg.send(sid, vm["token"], "시장 가는 시간 바꿔 줘")

        def save_then_fail(*args):
            original(*args)
            raise RuntimeError("저장 뒤 오류")
        sg.press_button = save_then_fail
        out = reg.press(sid, vm["token"], vm["card"]["action_id"], "approve")
        self.assertEqual(len(reg.get(sid).app.store.load()["action_history"]), 1)
        self.assertIn("저장되어 있어요", out["messages"][-1]["text"])


# %% P층: 통신 규약 (함수 단위)
class FakeRegistry:
    def __init__(self):
        self.runtime = us.UiRuntime(device="cpu")

    def session_view(self, sid):
        time.sleep(0.001)
        return {"sid": sid, "text": "한글 \"따옴표\" 줄\n바꿈 😀"}

    def panel(self, sid, kind, day, ref):
        return {"panel": {"kind": kind, "day": day}}

    def send(self, sid, token, text):
        time.sleep(0.2)
        return {"echo": text}

    def open_session(self):
        return {"session_id": "a" * 32}


class P_Protocol(unittest.TestCase):
    def setUp(self):
        self.out = io.BytesIO()
        self.lock = threading.Lock()

        class Sink(io.RawIOBase):
            def write(inner, b):            # noqa: N805
                with self.lock:
                    self.out.write(b)
                return len(b)
        self.writer = ui_backend.Writer(Sink())
        self.backend = ui_backend.Backend(FakeRegistry(), self.writer)
        self.addCleanup(self.backend.stop)

    def lines(self, wait=0.5):
        time.sleep(wait)
        with self.lock:
            raw = self.out.getvalue().decode("ascii").splitlines()
        return [json.loads(l) for l in raw]

    def responses(self, wait=0.5):
        return {m["id"]: m for m in self.lines(wait) if "id" in m}

    def req(self, rid, op, **args):
        self.backend.accept_line(json.dumps({"id": rid, "op": op, "args": args}).encode())

    def test_P01_unknown_op_and_bad_args(self):
        """P-01 작업 목록 밖·잘못된 인자는 거부"""
        self.req(1, "exec_python", code="1")
        self.req(2, "send", session_id="x", token="y", text="안녕")
        self.req(3, "panel", session_id="a" * 32, kind="../../etc")
        r = self.responses()
        self.assertEqual((r[1]["code"], r[2]["code"], r[3]["code"]), ("unknown_op", "bad_session_id", "bad_panel"))

    def test_P01b_rejection_says_not_executed(self):
        """P-01b 실행 전 거절에는 executed=False가 있고, 처리 중 오류(server_error)에는 없다"""
        self.req(1, "exec_python", code="1")
        self.req(2, "send", session_id="x", token="y", text="안녕")
        self.req(3, "reset_demo", session_id="a" * 32, token="b" * 32)     # 가짜 레지스트리에 없는 함수 → 처리 중 오류
        self.backend.stopping.set()
        self.req(4, "send", session_id="a" * 32, token="b" * 32, text="종료 중")
        r = self.responses()
        self.assertEqual([r[i].get("executed") for i in (1, 2, 4)], [False, False, False])
        self.assertEqual((r[3]["code"], r[3].get("executed")), ("server_error", None))

    def test_P04b_session_view_is_busy_until_change_is_answered(self):
        """P-04b 변경 요청이 접수된 순간부터 응답 전까지, 그 세션의 session_view는 처리 중으로 답한다"""
        self.req(1, "send", session_id="a" * 32, token="b" * 32, text="느린 변경")
        self.req(2, "send", session_id="c" * 32, token="b" * 32, text="뒤에서 기다리는 변경")
        for rid, sid in ((3, "a"), (4, "c"), (5, "d")):
            self.req(rid, "session_view", session_id=sid * 32)
        r = self.responses(0.8)
        self.assertEqual([r[i]["result"].get("busy") for i in (3, 4, 5)], [True, True, None])
        self.req(6, "session_view", session_id="a" * 32)
        self.assertIsNone(self.responses(0.3)[6]["result"].get("busy"))

    def test_P02_bad_json_and_size(self):
        """P-02·06 JSON이 아닌 줄·너무 큰 요청은 거부하고 계속 동작"""
        self.backend.accept_line(b"{not json")
        self.backend.accept_line(b"x" * (ui_backend.MAX_REQUEST_BYTES + 1))
        self.req(5, "session_view", session_id="a" * 32)
        msgs = self.lines()
        codes = [m.get("code") for m in msgs if m.get("id") is None and "code" in m]
        self.assertEqual(codes, ["bad_json", "too_large"])
        self.assertTrue(any(m.get("id") == 5 and m["ok"] for m in msgs))

    def test_P03_duplicate_id(self):
        """P-03 처리 중인 요청과 같은 번호는 거부"""
        self.req(7, "send", session_id="a" * 32, token="b" * 32, text="느린 요청")
        self.req(7, "send", session_id="a" * 32, token="b" * 32, text="같은 번호")
        msgs = [m for m in self.lines(0.6) if m.get("id") == 7]
        self.assertEqual(sorted(m.get("code") or "ok" for m in msgs), ["duplicate_id", "ok"])

    def test_P04_P05_P07_order_mixing_and_unicode(self):
        """P-04 읽기가 변경보다 먼저 끝나도 번호로 짝, P-05 많은 동시 응답에도 모든 줄이 JSON, P-07 한글·이모지 왕복"""
        self.req(1, "send", session_id="a" * 32, token="b" * 32, text="느린 변경")
        for i in range(2, 402):
            self.req(i, "session_view", session_id="a" * 32)
        msgs = self.lines(1.5)
        ids = [m["id"] for m in msgs if "id" in m]
        self.assertEqual(sorted(ids), list(range(1, 402)))
        self.assertLess(ids.index(2), ids.index(1))
        self.assertEqual(next(m for m in msgs if m.get("id") == 2)["result"]["text"], "한글 \"따옴표\" 줄\n바꿈 😀")


# %% P층: 실제 자식 프로세스 (출력 오염·종료)
class P_Process(unittest.TestCase):
    SCRIPT = (
        "import sys, os\n"
        "sys.path.insert(0, {root!r})\n"
        "import ui_backend\n"
        "proto = ui_backend.claim_stdout()\n"
        "print('라이브러리 출력', flush=True)\n"
        "os.write(1, b'native print\\n')\n"
        "w = ui_backend.Writer(proto)\n"
        "w.send({{'type': 'hello', 'protocol': 1}})\n"
        "line = sys.stdin.buffer.readline()\n"
        "w.send({{'id': 1, 'ok': True, 'result': line.decode().strip()}})\n"
        "sys.stdin.buffer.readline()\n"
        "w.close()\n"
    )

    def test_P08_stdout_pollution_goes_to_stderr(self):
        """P-08 백엔드 print·네이티브 출력은 통신 채널을 오염하지 않고 stderr로 간다"""
        proc = subprocess.Popen([sys.executable, "-c", self.SCRIPT.format(root=str(ROOT))], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = proc.communicate(b"ping\n", timeout=60)
        lines = [json.loads(l) for l in out.decode("ascii").splitlines()]
        self.assertEqual([l.get("type") or l.get("result") for l in lines], ["hello", "ping"])
        self.assertIn("native print", err.decode("utf-8", "replace"))

    def test_P09_child_exits_on_stdin_eof(self):
        """P-09 부모가 사라져 stdin이 닫히면 자식이 스스로 끝난다"""
        proc = subprocess.Popen([sys.executable, "-c", self.SCRIPT.format(root=str(ROOT))], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        proc.stdin.write(b"ping\n")
        proc.stdin.flush()
        proc.stdin.close()
        self.assertEqual(proc.wait(timeout=30), 0)
        proc.stdout.close()


# %% L층: (8단계) GPU 확인과 새 질문 차단
# 핵심 요약: 모델이 GPU에 없으면 그래프를 부르기 전에 막는다. 이때 카드·토큰·입력은 그대로 남고, 승인 버튼은 계속 쓸 수 있다.
FULL = "gpu_memory_full"
NOT_ON_GPU = ("not_loaded", "no_gpu_memory", "gpu_memory_partial", "server_unreachable", "response_error",
              "invalid_values", "check_failed")


class L_GpuGuard(SessionCase):
    def guard(self, *states: str) -> us.GpuGuard:
        """정한 순서대로 상태를 돌려주는 GPU 확인. 마지막 상태는 계속 쓴다."""
        self.states, self.probed, self.locked = list(states), 0, []

        def probe() -> str:
            self.probed += 1
            return self.states.pop(0) if len(self.states) > 1 else self.states[0]
        self.runtime.gpu_guard = us.GpuGuard(probe, self.locked.append)
        return self.runtime.gpu_guard

    def test_L01_off_by_default(self):
        """L-01 옵션을 쓰지 않으면 GPU 확인을 하지 않고 기존과 같이 답한다"""
        self.assertIsNone(us.UiRuntime().gpu_guard)
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        with mock.patch.object(us, "model_state", side_effect=AssertionError("확인하면 안 됨")):
            done = reg.send(vm["session_id"], vm["token"], "오늘 날씨")
        self.assertIsNone(done["notice"])
        self.assertEqual([m["role"] for m in done["messages"]], ["user", "assistant"])

    def test_L02_blocked_before_graph_and_screen_is_kept(self):
        """L-02 GPU에 없으면 그래프 호출 0회. 카드·토큰·rev·대화·입력은 그대로이고, 실행기에는 한 번만 알린다"""
        for state in NOT_ON_GPU:
            with self.subTest(state=state):
                self.runtime.gpu_guard = None
                reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
                sid, before = self.help_flow(reg)
                self.guard(state)
                with mock.patch.object(us.sg, "send_message", side_effect=AssertionError("그래프를 부르면 안 됨")) as send:
                    for _ in range(2):
                        vm = reg.send(sid, before["token"], "  다른 질문이에요  ")
                self.assertEqual(send.call_count, 0)
                for key in ("token", "rev", "generation", "messages", "card"):
                    self.assertEqual(vm[key], before[key])
                self.assertEqual((vm["notice"], vm["input_text"], vm["busy"]),
                                 (us.TEXT["gpu_blocked"], "  다른 질문이에요  ", False))
                self.assertEqual((self.locked, self.probed), ([state], 1))
                self.assertIsNotNone(sg.waiting_action(reg.get(sid).app.graph, reg.get(sid).thread_id))
                self.assertEqual(self.log_lines(reg, sid), [])

    def test_L03_approval_still_works_while_blocked(self):
        """L-03 승인 버튼은 LLM을 쓰지 않으므로 막힌 동안에도 쓸 수 있고, 저장은 한 번만 된다"""
        reg = self.registry(a_results=A_TO_B, b_results=[help_result()])
        sid, before = self.help_flow(reg)
        self.guard("not_loaded")
        blocked = reg.send(sid, before["token"], "다른 질문")
        done = reg.press(sid, blocked["token"], blocked["card"]["action_id"], "approve")
        again = reg.press(sid, blocked["token"], blocked["card"]["action_id"], "approve")
        self.assertEqual((done["card"], again["card"], len(self.log_lines(reg, sid))), (None, None, 1))
        self.assertEqual(self.probed, 1)

    def test_L04_answer_is_kept_and_next_question_is_blocked(self):
        """L-04 답변을 처리한 뒤 GPU에 없으면 답변은 보여 주고 알린다. 다음 질문부터 막고 다시 보내지 않는다"""
        self.guard(FULL, "gpu_memory_partial")
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        with mock.patch.object(us.sg, "send_message", wraps=sg.send_message) as send:
            first = reg.send(vm["session_id"], vm["token"], "오늘 날씨")
            second = reg.send(vm["session_id"], first["token"], "내일 날씨")
        self.assertEqual((send.call_count, first["notice"], first["input_text"]), (1, us.TEXT["gpu_after"], ""))
        self.assertEqual(first["messages"][-1]["kind"], "answer")
        self.assertEqual((second["notice"], second["messages"]), (us.TEXT["gpu_blocked"], first["messages"]))
        self.assertEqual((self.locked, self.probed), (["gpu_memory_partial"], 2))

    def test_L05_error_answer_also_checks_gpu(self):
        """L-05 처리 중 예외가 나도 GPU를 확인해 다음 질문을 막고, 오류 답변과 입력을 남긴다"""
        self.guard(FULL, "server_unreachable")
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        with mock.patch.object(us.sg, "send_message", side_effect=RuntimeError("x")):
            out = reg.send(vm["session_id"], vm["token"], "오늘 날씨")
        self.assertEqual((out["notice"], out["messages"][-1]["kind"], out["input_text"], out["busy"]),
                         (us.TEXT["gpu_after"], "error", "오늘 날씨", False))
        self.assertEqual(self.locked, ["server_unreachable"])

    def test_L06_unlock_needs_model_on_gpu_and_never_resends(self):
        """L-06 풀기 직전에도 GPU에 있어야 한다. 풀린 뒤 사용자가 다시 보내야 처리하며, 같은 토큰을 쓸 수 있다"""
        guard = self.guard("not_loaded", "no_gpu_memory", FULL)
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        sid = vm["session_id"]
        with mock.patch.object(us.sg, "send_message", wraps=sg.send_message) as send:
            blocked = reg.send(sid, vm["token"], "오늘 날씨")
            self.assertEqual(guard.unlock(), {"unlocked": False, "state": "no_gpu_memory"})
            self.assertEqual(reg.send(sid, vm["token"], "오늘 날씨")["notice"], us.TEXT["gpu_blocked"])
            self.assertEqual(guard.unlock(), {"unlocked": True, "state": FULL})
            self.assertEqual(send.call_count, 0)                 # 풀기만 했을 때는 다시 보내지 않는다
            done = reg.send(sid, blocked["token"], blocked["input_text"])
        self.assertEqual((send.call_count, done["notice"], done["messages"][-1]["kind"]), (1, None, "answer"))

    def test_L07_input_rules_come_first(self):
        """L-07 빈 입력·긴 입력·이전 토큰은 기존 안내를 먼저 보여 주고 GPU를 확인하지 않는다"""
        self.guard("not_loaded")
        reg = self.registry(a_results=[tg.a_result(1)])
        vm = reg.open_session()
        sid = vm["session_id"]
        notices = [reg.send(sid, vm["token"], text)["notice"] for text in ("", "  ", "가" * 601)]
        notices.append(reg.send(sid, us.new_token(), "오늘 날씨")["notice"])
        self.assertNotIn(us.TEXT["gpu_blocked"], notices)
        self.assertEqual((self.probed, self.locked), (0, []))

    def test_L08_state_probe_failure_is_not_gpu(self):
        """L-08 적재 상태를 확인하다 오류가 나면 GPU에 있다고 보지 않는다. 확인할 때 추론 요청을 보내지 않는다"""
        with mock.patch.object(us.du, "_get_json", side_effect=RuntimeError("x")):
            self.assertEqual(us.model_state(), "check_failed")
        entry = {"name": "qwen2.5:3b", "size": 10, "size_vram": 10}
        with mock.patch.dict(os.environ, {"OLLAMA_MODEL": "qwen2.5:3b"}), \
                mock.patch.object(us.du, "_get_json", return_value=(200, {"models": [entry]}, None)) as get:
            self.assertEqual(us.model_state(), FULL)
        self.assertEqual([call.args[1] for call in get.call_args_list], ["/api/ps"])

    def test_L09_targets_show_real_a_and_b_settings(self):
        """L-09 A와 B가 실제로 쓸 주소·모델·문맥 길이를 읽는다. B만 다른 모델이거나 설정이 잘못된 것도 드러난다"""
        env = {"OLLAMA_BASE_URL": "http://127.0.0.1:5001/", "OLLAMA_MODEL": "qwen2.5:3b", "OLLAMA_NUM_CTX": "8192"}
        same = {"url": "http://127.0.0.1:5001", "model": "qwen2.5:3b", "num_ctx": 8192}
        clean = {key: value for key, value in os.environ.items() if "OLLAMA" not in key.upper()}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            self.assertEqual(us.ollama_targets(), {"a": same, "b": same})
            os.environ["B_OLLAMA_MODEL"] = "other:1b"
            self.assertEqual(us.ollama_targets(), {"a": same, "b": {**same, "model": "other:1b"}})
            del os.environ["B_OLLAMA_MODEL"]
            os.environ["OLLAMA_NUM_CTX"] = "1"
            self.assertEqual(us.ollama_targets(), {"a": None, "b": None})

    def test_L10_facts_are_only_selected_values(self):
        """L-10 실행기에 보내는 값은 임베딩 장치와 A·B 설정뿐이며 JSON으로 바꿀 수 있다"""
        details = {"weights": "xpu:0", "token_input": "xpu:0", "token_output": "xpu:0", "embedding": "xpu:0", "dimensions": 384,
                   "path": "C:\\비공개"}
        runtime = us.UiRuntime(device="xpu", report={"a": {"selection": {"requested": "xpu", "selected": "xpu", "details": details}}})
        facts = runtime.facts()
        self.assertEqual((facts["embedding"]["selected"], facts["embedding"]["details"]["dimensions"]), ("xpu", 384))
        self.assertNotIn("비공개", json.dumps(facts, ensure_ascii=False))
        self.assertIsNone(us.UiRuntime(error="x").facts()["embedding"]["selected"])


class L_GuardProtocol(unittest.TestCase):
    def backend(self, guard):
        self.sent = []
        writer = mock.Mock()
        writer.send.side_effect = self.sent.append
        registry = FakeRegistry()
        registry.runtime.gpu_guard = guard
        backend = ui_backend.Backend(registry, writer)
        self.addCleanup(backend.stop)
        return backend

    def ask(self, backend, rid, op):
        backend.accept_line(json.dumps({"id": rid, "op": op, "args": {}}).encode())
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(m.get("id") == rid for m in self.sent):
            time.sleep(0.02)
        return next(m for m in self.sent if m.get("id") == rid)

    def test_L11_unlock_exists_only_with_guard(self):
        """L-11 차단 해제는 GPU 확인을 켠 백엔드만 받고, 변경 줄에서 처리한다. 막힌 사실은 번호 없는 알림으로 보낸다"""
        off = self.ask(self.backend(None), 1, "gpu_unlock")
        self.assertEqual((off["code"], off["executed"]), ("unknown_op", False))
        threads = []
        states = ["not_loaded", FULL]

        def probe():
            threads.append(threading.current_thread().name)
            return states.pop(0)
        guard = us.GpuGuard(probe)
        backend = self.backend(guard)
        self.assertFalse(guard.check())
        self.assertIn({"type": "gpu_guard", "state": "not_loaded"}, self.sent)
        self.assertEqual(self.ask(backend, 2, "gpu_unlock")["result"], {"unlocked": True, "state": FULL})
        self.assertEqual(threads[-1], "change")

    def test_L13_lock_reply_means_no_question_is_running(self):
        """L-13 (8-2) 차단 요청은 앞의 질문이 끝난 뒤에 처리된다. 모델이 GPU에 있으면 막지 않고, 이미 막혔으면 다시 확인하지 않는다"""
        states = [FULL, "server_unreachable"]
        guard = us.GpuGuard(lambda: states.pop(0))
        backend = self.backend(guard)
        backend.accept_line(json.dumps({"id": 1, "op": "send", "args": {"session_id": "a" * 32, "token": "b" * 32,
                                                                        "text": "느린 질문"}}).encode())
        self.assertEqual(self.ask(backend, 2, "gpu_lock")["result"], {"locked": False, "state": None})
        self.assertEqual([m["id"] for m in self.sent if "id" in m], [1, 2])
        for rid in (3, 4):
            self.assertEqual(self.ask(backend, rid, "gpu_lock")["result"], {"locked": True, "state": "server_unreachable"})
        self.assertEqual(states, [])
        self.assertEqual(self.ask(self.backend(None), 5, "gpu_lock")["code"], "unknown_op")

    def test_L12_gpu_option_needs_explicit_gpu(self):
        """L-12 --require-gpu는 cuda·xpu를 직접 지정했을 때만 쓸 수 있다(auto는 CPU로 바뀔 수 있으므로 거부)"""
        for device in ("auto", "cpu"):
            with self.subTest(device=device), mock.patch.object(ui_backend, "claim_stdout") as claim, \
                    mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as caught:
                ui_backend.main(["--device", device, "--require-gpu"])
            self.assertEqual((caught.exception.code, claim.call_count), (2, 0))


# %% E층: 실제 통신 왕복 (화면 쪽 ui_client ↔ 실제 ui_backend.main ↔ 세션·그래프·저장소, 가짜 LLM·임시 폴더)
# 핵심 요약: 승인이 '저장된 뒤' 응답만 늦는 상황을 실제 두 프로세스로 만든다. 저장은 정확히 한 번이어야 한다.
E2E_SCRIPT = """
import sys, time
from pathlib import Path
sys.path.insert(0, {root!r})
sys.argv = [sys.argv[0]]
import ui_backend

def slow_after_save(real):
    def run(action):
        result = real(action)          # 실제 기록 저장은 여기서 끝난다
        time.sleep({delay})            # 응답만 늦어진다
        return result
    run.log_path = real.log_path
    return run

claim = ui_backend.claim_stdout
def claim_then_patch():
    stream = claim()                   # 통신 채널을 먼저 분리한 뒤 시험용 앱으로 바꾼다
    import test_ui_session as t
    import ui_session as us
    runtime = us.UiRuntime(device="cpu", report={{"ollama": {{"server_running": True, "model_installed": True}},
                                                  "living_index": {{"status": "ready"}}}})
    us.UiRuntime.start = classmethod(lambda cls, device: runtime)
    real = us.SessionRegistry
    build = t.factory(a_results=t.A_TO_B, b_results=[t.help_result()], wrap_executor=slow_after_save)
    us.SessionRegistry = lambda rt: real(rt, app_factory=build, base_dir=Path({base!r}))
    return stream
ui_backend.claim_stdout = claim_then_patch
raise SystemExit(ui_backend.main([]))
"""


class E_EndToEnd(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.temp.cleanup)

    def start(self, delay: float):
        base = Path(self.temp.name)
        script = base / "e2e_backend.py"
        script.write_text(E2E_SCRIPT.format(root=str(ROOT), base=str(base / "sessions"), delay=delay), encoding="utf-8")
        original = ui_client.BACKEND_SCRIPT
        ui_client.BACKEND_SCRIPT = script
        self.addCleanup(setattr, ui_client, "BACKEND_SCRIPT", original)
        client = ui_client.BackendClient(sys.executable)
        client.start(wait=120)
        self.addCleanup(client.close)
        self.sent: list[str] = []
        submit = client.submit

        def spy(op, args=None):
            result = submit(op, args)
            self.sent.append(op)
            return result
        client.submit = spy
        return client, ui_client.BackendController(client, wait_limit=30)

    def card(self, controller):
        sid, vm = controller.open_session()
        vm = list(controller.send(sid, vm["token"], "장보기가 힘들어요"))[-1]
        return sid, vm

    def records(self, sid) -> list[str]:
        files = list(Path(self.temp.name).glob(f"sessions/*/{sid}/data_*/mock_action_log.jsonl"))
        return [line for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_E01_saved_but_response_late(self):
        """E-01 승인이 저장됐지만 응답이 늦음 → 결과 미확인 → 처리 중 확인(계속 잠금) → 끝난 뒤 실제 결과, 저장 1줄"""
        _, controller = self.start(delay=2.5)
        sid, vm = self.card(controller)
        controller.wait_limit = 1.0
        out = controller.press(sid, vm["token"], vm["card"]["action_id"], "approve")
        self.assertIn("결과 미확인", out["notice"] or "")
        self.assertEqual((out["busy"], out["token"]), (True, ""))
        self.assertEqual(len(self.records(sid)), 1)                    # 응답 전이지만 실제로는 저장돼 있다
        during = controller.session_view(sid)
        self.assertEqual((during["busy"], during["token"], during.get("needs_refresh")), (True, "", True))
        again = controller.press(sid, vm["token"], vm["card"]["action_id"], "approve")      # 다시 눌러도 보내지 않음
        self.assertTrue(again["busy"])
        time.sleep(2.5)
        done = controller.session_view(sid)
        self.assertEqual((done["busy"], done["card"], done["messages"][-1]["kind"]), (False, None, "answer"))
        self.assertEqual(len(controller.panel(sid, "records")["items"]), 1)
        self.assertEqual((len(self.records(sid)), self.sent.count("press")), (1, 1))

    def test_E02_request_waiting_behind_other_session_is_busy(self):
        """E-02 다른 화면의 작업 뒤에서 순서를 기다리는 요청도 '처리 중'으로 보인다(끝난 것으로 보이지 않음)"""
        _, controller = self.start(delay=2.5)
        sid1, vm1 = self.card(controller)
        sid2, vm2 = self.card(controller)
        worker = threading.Thread(target=controller.press, daemon=True,
                                  args=(sid1, vm1["token"], vm1["card"]["action_id"], "approve"))
        worker.start()
        time.sleep(0.5)
        controller.wait_limit = 0.5
        out = controller.press(sid2, vm2["token"], vm2["card"]["action_id"], "reject")
        self.assertTrue(out["busy"])
        self.assertEqual(self.records(sid2), [])
        self.assertTrue(controller.session_view(sid2)["busy"])         # 아직 시작도 안 했지만 접수된 요청
        worker.join(10)
        time.sleep(0.5)
        done = controller.session_view(sid2)
        self.assertEqual((done["busy"], done["card"]), (False, None))
        self.assertEqual((len(self.records(sid1)), len(self.records(sid2))), (1, 0))


if __name__ == "__main__":
    unittest.main()
