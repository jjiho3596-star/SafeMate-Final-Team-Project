"""SafeMate 사용자 실사용 테스트 결함 회귀 테스트 (.venv-xpu 에서 실행, GPU·Ollama·네트워크 불필요)

핵심 요약
- 7-6 이후 사용자가 실제로 써 보며 찾은 결함(BUG-번호)을 다시 일어나지 않게 확인한다.
- 가짜 LLM이 '잘못 분류한 결과'를 내도 Python 규칙이 카드·초안을 만들지 않는지 본다. 실제 Qwen의 분류 정확도를 재는 시험이 아니다.
- 실제 일정 저장소·일정 상담 함수·그래프를 쓰고, 저장은 테스트마다 새 임시 폴더에만 한다.
- 외출·날씨 답변(BUG-01·06·07)은 가짜 LLM이 쓴 문장을 실제 답변 검사·조립 과정에 넣어 본다. 예보·공식 문서 검색도 가짜다.
- 막아야 할 말과 계속 되어야 할 말을 함께 시험한다(특정 문장만 막거나 정상 요청까지 막는 일 방지).
실행: .venv-xpu\\Scripts\\python.exe test_user_findings.py -v
"""

# %% 공통 라이브러리와 테스트 도우미
from __future__ import annotations

import time
import unittest
from typing import Any

import safemate_graph as sg
import schedule_agent as sa
import test_outing_decision as tod
import test_schedule as ts

# 기준 시각은 2026-11-25(수) 10:00, 초기 일정은 '시장 장보기'(내일 11/26 14시)·'복지관 방문'(내일 16시)·'병원 진료' 등이다.
MARKET = "시장 장보기"


class FindingCase(ts.AgentCase):
    """가짜 LLM에 '모델이 낸 이해 결과'를 넣고 실제 일정 상담 함수를 실행한다."""

    def run_turns(self, turns: list[tuple[str, dict[str, Any]]], *, modes: list[str] | None = None,
                  confirms: dict[str, Any] | None = None, weather: Any = None) -> list[dict[str, Any]]:
        """(발화, 이해 결과) 목록을 차례로 실행한다. modes를 주지 않으면 첫 턴은 handoff(A가 넘김), 초안이 있으면 continue"""
        self.use(ts.ScheduleLLM(schedule=dict(turns), confirms=confirms or {}), weather=weather)
        before, state, results = self.raw(), None, []
        for number, (text, _) in enumerate(turns):
            mode = modes[number] if modes else ("continue" if sa.has_draft(state) else "handoff")
            result = self.agent(text, state, context={"mode": mode})
            results.append(result)
            state = result["conversation_state"]
        self.assertEqual(self.raw(), before)              # 승인 전에는 어떤 경우에도 일정 파일이 바뀌지 않는다
        return results

    def assert_nothing_started(self, result: dict[str, Any]) -> None:
        """카드·질문·초안이 하나도 만들어지지 않았다."""
        self.assertIsNone(result["proposed_action"], result["answer"])
        self.assertEqual(result["missing_fields"], [], result["answer"])
        self.assertIsNone(result["conversation_state"]["draft"], result["answer"])


# %% BUG-03: 외출해도 되는지 묻는 말을 모델이 일정 변경·등록으로 잘못 분류한 경우
# 핵심 요약: 바꾸거나 등록해 달라는 말이 없으면 카드·초안을 만들지 않고, 무엇을 원하는지 다시 말할 방법을 알려 준다.
UPDATE_U = {"operation": "update", "target_text": "시장", "new_date_text": "모레", "new_time_text": "오후 2시"}
INQUIRIES = (                      # 장소·어미·띄어쓰기·간접 질문을 섞은 외출 문의
    ("모레 오후 2시에 인천 시장에 가도 될까?", "시장"),
    ("모레 오후 2시에 시장 다녀와도 괜찮을까요?", "시장"),
    ("모레 오후 2시에 시장에가도돼?", "시장"),
    ("모레 오후 2시에 시장 나가도 괜찮을지 알려 줘", "시장"),
    ("모레 오후 2시에 시장 가는 게 좋을까?", "시장"),
    ("모레 오후 2시에 시장 쪽으로 산책하면 위험할까?", "시장"),
)


CREATE_U = {"operation": "create", "title": "공원 산책", "date_text": "모레", "time_text": "오전 10시"}
CONDITIONAL_CREATES = (            # 외출해도 되는지·안전한지에 따라 등록해 달라는 말 (확인하는 기능이 없는 조건)
    "모레 오전 10시에 공원 산책 가도 되면 등록해 줄래?",
    "모레 오전 10시에 공원 산책해도 괜찮으면 등록해 줘",
    "모레 오전 10시에 공원 산책 가도 된다면 기억해 줘",
    "모레 오전 10시에 안전하면 공원 산책 기억해 줘",
    "모레 오전 10시에 위험하지 않으면 공원 산책 등록해 줘",
    "모레 오전 10시에 공원 산책하기 좋으면 등록해 줘",
)
ASK_TIME = ("시장 가는 시간 좀 바꿔 줘", {"operation": "update", "target_text": "시장"})      # → '몇 시로 바꿀까요?'
TIME_U = {"operation": "update", "answers_previous_question": True, "new_time_text": "오후 6시"}
OTHER_OUTINGS = (                  # 시장 일정의 시각을 묻는 중에 나온 다른 곳·다른 활동의 외출 문의
    "오후 6시에 공원에 가도 될까?", "오후 6시에 공원에 가도 될까", "공원에 오후 6시에 가도 될까?", "오후 6시에 공원 가도 될까?",
    "오후 6시에 하천으로 나가도 괜찮을까?", "오후 6시에 병원 다녀와도 돼?", "오후 6시에 산책해도 될까?", "오후 6시에 산책 가도 될까",
)
SAME_OUTING_ANSWERS = (            # 같은 시장 일정에 대한 정상 대답 (장소를 다시 말하거나, 혼자·거기·교통수단을 함께 말한 경우 포함)
    "오후 6시에 가도 될까?", "오후 6시에 가도 될까", "시장에 오후 6시에 가도 될까?", "오후 6시에 시장 가도 될까?", "오후 6시에 혼자 가도 될까?",
    "시장 오후 6시에 가도 될까?", "그럼 오후 6시에 가도 될까?", "혹시 오후 6시에 가도 될까?", "우리 오후 6시에 가도 될까?",
    "오후 6시에 거기에 가도 될까?", "오후 6시에 버스로 가도 될까?", "친구랑 오후 6시에 가도 될까?", "글쎄 오후 6시에 가도 될까?",
    "내일 오후 6시에 가도 될까?", "오후 6시에 인천에 가도 될까?", "오후 6시에 장보러 가도 될까?",
)


CONDITIONAL_UPDATES = (            # 안전 여부에 따라 바꿔 달라는 말 (예보로 확인할 수 있는 날씨 조건이 아님)
    "시장에 가도 되면 모레 오후 2시로 바꿔 줘", "안전하면 시장 일정을 모레 오후 2시로 옮겨 줘",
    "위험하면 시장 일정을 모레 오후 2시로 미뤄 줘", "시장 나가도 괜찮다면 모레 오후 2시로 변경해 줘",
)
CHECK_FIRST = (                    # 확인을 먼저 요구하는 말: (발화, 작업)
    ("모레 오전 10시에 공원 산책 가도 되는지 확인하고 등록해 줘", "create"),
    ("모레 오전 10시에 공원 산책해도 괜찮은지 알아보고 기억해 줘", "create"),
    ("모레 오전 10시에 공원이 안전한지 확인한 뒤 산책 등록해 줘", "create"),
    ("시장 가도 되는지 보고 모레 오후 2시로 바꿔 줘", "update"),
    ("모레 오전 10시에 공원이 위험한지 알아본 다음 산책 등록해 줘", "create"),
)
ALREADY_DECIDED = (                # 확인이 끝났거나 확인 없이 하라는 말 (조건이 아님)
    "모레 오전 10시에 공원 산책 가도 되는지 확인했으니 등록해 줘", "모레 오전 10시에 공원 산책, 안전한지 확인 없이 등록해 줘",
    "모레 오전 10시에 공원 산책 가도 되는지 모르겠지만 일단 등록해 줘", "모레 오전 10시에 공원 산책 가도 되는지 알아봤어, 등록해 줘",
    "모레 오전 10시에 공원 산책 가도 되는지 확인할 필요 없어, 등록해 줘", "모레 오전 10시에 공원 산책, 안전한지 확인이 끝났으니 등록해 줘",
)
VAGUE = (                          # 공손한 말인지 조건인지 문장만으로 알 수 없거나, 확인할 수 없는 조건
    "모레 오전 10시에 공원 산책, 괜찮으면 등록해 주세요", "모레 오전 10시에 날씨 괜찮으면 공원 산책 등록해 줘",
    "모레 오전 10시에 길이 괜찮으면 공원 산책 등록해 줘", "모레 오전 10시에 날씨 좋으면 공원 산책 등록해 줘",
)
ASK_CREATE_TIME = ("모레 산책 등록해 줘", {"operation": "create", "title": "산책", "date_text": "모레"})  # → '몇 시에 시작하나요?'
CREATE_TIME_U = {"operation": "create", "answers_previous_question": True, "time_text": "오후 6시"}
YES = {"answer": "yes", "evidence_text": "응"}


class F03_OutingInquiry(FindingCase):
    def test_F0301_inquiry_never_becomes_update_card(self):
        """F03-01 외출 문의를 모델이 변경(요청·질문·조건부)으로 분류해도 카드·초안 0, 일정은 그대로라고 알린다"""
        for text, target in INQUIRIES:
            for request_mode in ("request", "question", "conditional"):
                with self.subTest(text=text, mode=request_mode):
                    result = self.run_turns([(text, dict(UPDATE_U, target_text=target, request_mode=request_mode))])[0]
                    self.assert_nothing_started(result)
                    self.assertEqual((result["status"], result["route"]), ("ok", "schedule"))
                    self.assertIn("일정은 바꾸지 않았어요", result["answer"])
                    self.assertIn("outing_inquiry_not_schedule_request", result["llm"]["rules_applied"])

    def test_F0302_inquiry_never_becomes_create_card(self):
        """F03-02 외출 문의를 모델이 새 일정 등록으로 분류해도 카드·초안 0"""
        text = "모레 오전 10시에 공원 산책해도 괜찮을까?"
        result = self.run_turns([(text, {"operation": "create", "title": "공원 산책", "date_text": "모레",
                                         "time_text": "오전 10시", "category_guess": "outing"})])[0]
        self.assert_nothing_started(result)

    def test_F0303_guide_uses_only_words_the_user_said(self):
        """F03-03 안내의 날씨 질문 예시는 사용자가 말한 날짜·시각·지역만 쓴다(모델이 지어낸 값은 쓰지 않음)"""
        text = "모레 오후 2시에 인천 시장에 가도 될까?"
        said = self.run_turns([(text, dict(UPDATE_U, city_text="인천"))])[0]
        self.assertIn("‘모레 오후 2시 인천 날씨 어때?’", said["answer"])
        invented = self.run_turns([("시장에 가도 될까?", dict(UPDATE_U, city_text="부산"))])[0]
        self.assert_nothing_started(invented)
        for word in ("부산", "모레", "오후 2시"):
            self.assertNotIn(word, invented["answer"])

    def test_F0304_real_change_requests_still_make_cards(self):
        """F03-04 바꾸라는 뜻이 있는 말은 질문형이어도 기존처럼 변경 카드를 만든다"""
        cases = (
            ("시장 일정을 모레 오후 2시로 옮겨 줘", UPDATE_U),
            ("시장 일정을 모레 오후 2시로 바꿔도 될까?", UPDATE_U),
            ("시장은 모레 오후 2시로 미뤄도 될까?", UPDATE_U),
            ("시장은 세 시간 늦게 가도 될까?", {"operation": "update", "target_text": "시장", "shift_text": "세 시간 늦게",
                                      "shift_base": "schedule"}),
            ("시장은 내일 말고 모레 오후 2시에 가도 될까?", UPDATE_U),
            ("시장은 모레 오후 2시에 가도 괜찮아", UPDATE_U),
        )
        for text, understanding in cases:
            with self.subTest(text=text):
                result = self.run_turns([(text, understanding)])[0]
                self.assertEqual((result["proposed_action"] or {}).get("type"), "update_schedule", result["answer"])

    def test_F0305_real_create_request_still_makes_card(self):
        """F03-05 조건 없이 등록해 달라는 말은 외출 표현·질문형·이유('가도 된다고 해서')·공손 표현('괜찮으시면')이 섞여도 등록 카드를 만든다"""
        for text in ("모레 오전 10시에 공원 산책할 거야. 기억해 줘.", "모레 오전 10시에 공원 산책 가려는데 등록해 줄래?",
                     "모레 오전 10시에 공원 산책 가도 된다고 해서 등록해 줘", "괜찮으시면 모레 오전 10시에 공원 산책 등록해 주세요"):
            with self.subTest(text=text):
                result = self.run_turns([(text, CREATE_U)])[0]
                self.assertEqual((result["proposed_action"] or {}).get("type"), "create_schedule", result["answer"])

    def test_F0306_answer_to_time_question_is_not_blocked(self):
        """F03-06 '몇 시로 바꿀까요?'에 대한 대답('오후 여섯 시에 가도 될까?')은 문의로 막지 않고 그 시각으로 제안한다"""
        results = self.run_turns([
            ("시장 가는 시간 좀 바꿔 줘", {"operation": "update", "target_text": "시장"}),
            ("오후 여섯 시에 가도 될까?", {"operation": "update", "answers_previous_question": True,
                                  "new_time_text": "오후 여섯 시"})])
        self.assertEqual(results[0]["missing_fields"], ["time"])
        self.assertIn("18:00", (results[1]["proposed_action"] or {"payload": {"after": {"start_at": ""}}})["payload"]["after"]["start_at"])

    def test_F0307_inquiry_after_proposal_goes_back_to_outing(self):
        """F03-07 일정 제안 뒤(기다리는 질문 없음)의 외출 문의는 새 카드를 만들지 않고 외출 상담(A)으로 넘긴다"""
        results = self.run_turns([("시장 일정을 오후 다섯 시로 바꿔 줘", {"operation": "update", "target_text": "시장",
                                                          "new_time_text": "오후 다섯 시"}),
                                  ("모레 오후 2시에 시장에 가도 될까?", UPDATE_U)])
        self.assertIsNotNone(results[0]["proposed_action"])
        self.assertEqual((results[1]["route"], results[1]["proposed_action"]), ("handoff", None))

    def test_F0308_graph_has_no_card_and_next_question_reaches_outing(self):
        """F03-08 그래프 전체: 승인 카드 없음·파일 불변, 이어서 안내대로 날씨를 물으면 일정 상담에 붙잡히지 않고 외출 상담(A)이 받는다"""
        ask, weather = "모레 오후 2시에 인천 시장에 가도 될까?", "모레 오후 2시 인천 날씨 어때?"
        self.use(ts.ScheduleLLM(
            understanding={ask: tod.u(intent="schedule_change", date_text="모레", time_text="오후 2시", city_text="인천"),
                           weather: tod.u(intent="weather_question", needs_weather=True, date_text="모레",
                                          time_text="오후 2시", city_text="인천")},
            schedule={ask: dict(UPDATE_U, city_text="인천")}))
        graph, before = self.graph(), self.raw()
        view = self.say(graph, ask)
        self.assertIsNone(view["pending"], view["answer"])
        self.assertIsNone(sg.waiting_action(graph, self.thread))
        self.assertIsNone(view["active_feature"])
        self.assertIn("일정은 바꾸지 않았어요", view["answer"])
        self.assertEqual(self.say(graph, weather)["debug"]["feature"], "A")
        self.assertEqual(self.raw(), before)


    def test_F0309_inquiry_rule_boundaries(self):
        """F03-09 판정 경계: 외출 문의만 해당하고, 변경·등록 요청, 부정문, '가'로 끝나는 다른 낱말은 해당하지 않는다"""
        for text in ("금요일 세 시에 공원 산책해도 돼?", "토요일에 복지관 가도 되나요", "주말에 등산해도 안전할까?", "하천으로 산책해도 될까?",
                     "30분 뒤에 시장 가도 될까?", "등록해 둔 시장 일정인데 모레 가도 될까?", "비 오면 시장에 가도 될까?"):
            with self.subTest(inquiry=text):
                self.assertTrue(sa.outing_inquiry(text))
        for text in ("비가 오면 시간을 바꿀까?", "한 시간 뒤로 미뤄도 될까?", "조금 일찍 가도 될까?", "세 시로 해서 가도 될까?",
                     "내일 시장 안 가도 될까?", "추가도 될까?", "휴가도 될까?", "참가도 될까?", "시장 가도 되면 모레로 등록해 줄래?",
                     "모레 오후 2시에 다녀와도 좋아", "내일 인천 비 와?", ""):
            with self.subTest(other=text):
                self.assertFalse(sa.outing_inquiry(text))


    # %% 추가 경계 1: 외출 안전 여부에 따른 조건부 등록
    # 핵심 요약: 조건부 등록은 지원하지 않는다(명세 4.3). 모델이 조건을 빠뜨리고 일반 등록으로 분류해도 조건 없는 카드를 만들지 않는다.
    def test_F0310_safety_condition_is_not_dropped_from_create(self):
        """F03-10 '가도 되면·안전하면 등록해 줘'를 모델이 일반 등록(또는 변경)으로 분류해도 카드·초안 0, 지원하지 않는다고 알린다"""
        wrong_update = {"operation": "update", "new_date_text": "모레", "new_time_text": "오전 10시"}
        for text in CONDITIONAL_CREATES:
            for name, understanding in (("create", CREATE_U), ("조건부", dict(CREATE_U, request_mode="conditional")),
                                        ("위임 표시", dict(CREATE_U, delegate_choice=True)), ("update", wrong_update)):
                with self.subTest(text=text, model=name):
                    result = self.run_turns([(text, understanding)])[0]
                    self.assert_nothing_started(result)
                    self.assertEqual(result["decision"]["kind"], "schedule_condition_unsupported")
                    self.assertIn("기능은 아직 없어서 일정은 바꾸지 않았어요", result["answer"])
                    self.assertIn("등록하는 기능", result["answer"])
                    self.assertEqual(self.weather.calls, [])          # 조건을 확인한 척 예보를 조회하지도 않는다

    def test_F0311_safety_condition_in_a_follow_up_is_not_dropped(self):
        """F03-11 등록 상담 중(날짜를 묻는 중, 날씨 조건을 확인하는 중)에 안전 조건을 말해도 조건 없는 카드로 이어지지 않는다"""
        first = {"operation": "create", "title": "공원 산책", "time_text": "오전 10시"}
        follow = {"operation": "create", "answers_previous_question": True, "date_text": "모레"}
        results = self.run_turns([("오전 10시에 공원 산책 등록해 줘", first), ("모레 가도 되면 등록해 줘", follow)])
        self.assertEqual(results[0]["missing_fields"], ["date"])
        self.assert_nothing_started(results[1])
        text = "모레 오전 10시에 비 안 오면 공원 산책 등록해 줘"
        results = self.run_turns([(text, CREATE_U), ("안전하면 등록해 줘", {"operation": "create", "answers_previous_question": True})],
                                 confirms={"안전하면 등록해 줘": {"answer": "yes", "evidence_text": "등록해 줘"}})
        self.assertEqual(results[0]["missing_fields"], ["weather_condition"])
        self.assert_nothing_started(results[1])

    def test_F0312_checkable_weather_condition_keeps_its_own_flow(self):
        """F03-12 예보로 확인할 수 있는 조건('비 안 오면')은 기존처럼 예보를 확인한 뒤에만 등록 카드를 만든다"""
        text = "모레 오전 10시에 인천에서 비 안 오면 공원 산책 등록해 줘"
        result = self.run_turns([(text, dict(CREATE_U, city_text="인천", preferences=["avoid_rain"], category_guess="outing"))])[0]
        self.assertEqual((result["proposed_action"] or {}).get("type"), "create_schedule", result["answer"])
        self.assertTrue(self.weather.calls)

    # %% 추가 경계 2: 시각을 묻는 중에 나온 다른 대상의 외출 문의
    # 핵심 요약: 다른 곳·다른 활동의 문의는 지금 일정의 대답으로 쓰지 않고 외출 상담(A)으로 넘긴다. 물어본 질문은 남겨 이어서 답할 수 있다.
    def test_F0313_other_outing_is_not_used_as_the_answer(self):
        """F03-13 모델이 변경·등록·조회·일정 아님 중 무엇으로 분류해도 시장 변경 카드 0, A로 넘기고 시각 질문은 그대로 남는다"""
        guesses = {"변경(대상 빈칸)": TIME_U, "변경(원문에 없는 시장)": dict(TIME_U, target_text="시장"),
                   "변경(공원)": dict(TIME_U, target_text="공원"), "일정 아님": {"operation": "other"},
                   "일정 아님(대답 표시)": {"operation": "other", "answers_previous_question": True},
                   "등록": {"operation": "create", "title": "공원", "time_text": "오후 6시"},
                   "조회": {"operation": "query", "query_scope": "date", "time_text": "오후 6시"},
                   "정정": dict(TIME_U, request_mode="correction", corrects_field="time")}
        for text in OTHER_OUTINGS:
            for name, understanding in guesses.items():
                with self.subTest(text=text, model=name):
                    results = self.run_turns([ASK_TIME, (text, understanding)])
                    self.assertEqual(results[0]["missing_fields"], ["time"])
                    self.assertIsNone(results[1]["proposed_action"], results[1]["answer"])
                    self.assertEqual(results[1]["route"], "handoff", results[1]["answer"])
                    draft = results[1]["conversation_state"]["draft"]
                    self.assertEqual((draft["operation"], draft["awaiting"], draft["time"]), ("update", "time", None))

    def test_F0314_same_outing_answers_still_make_the_card(self):
        """F03-14 같은 일정에 대한 대답은 장소·동행·교통수단을 함께 말하거나 물음표가 없어도 기존처럼 그 시각의 변경 카드가 된다"""
        for text in SAME_OUTING_ANSWERS:
            with self.subTest(text=text):
                result = self.run_turns([ASK_TIME, (text, TIME_U)])[1]
                after = (result["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual(after.get("start_at"), ts.ss.iso(ts.at(26, 18)), result["answer"])

    def test_F0316_other_outing_rule_boundaries(self):
        """F03-16 판정 경계: 다른 장소·활동이면 other, 장소인지 알 수 없거나 지역을 덧붙인 것일 수 있으면 unclear, 나머지는 same"""
        market = ts.item_of(self.doc(), MARKET)
        walk = dict(market, title="아침 산책", aliases=[], city=None)
        for text, item, expected in (
                ("오후 6시에 산책해도 될까?", walk, "same"), ("오후 6시에 시장에 가도 될까?", walk, "other"),
                ("공원에 저녁에 혼자 가도 될까?", market, "other"), ("오후 6시에 복지관까지 가도 될까?", market, "other"),
                ("토요일에 가도 될까?", market, "same"), ("그 시각에 가도 될까?", market, "same"), ("이따가 가도 될까?", market, "same"),
                ("여섯 시 반쯤에 나가도 괜찮을까?", market, "same"), ("한 시간 뒤에 가도 될까?", market, "same"),
                ("오후 6시로 바꿔서 공원에 가도 될까?", market, "same"), ("노인정 오후 6시에 가도 될까?", market, "unclear"),
                ("시장 오후 6시에 가도 될까?", market, "same"), ("글쎄 오후 6시에 가도 될까?", market, "same"),
                ("인천 오후 2시에 산책 가도 될까?", market, "other"), ("시장 오후 2시에 공원에 가도 될까?", market, "unclear"),
                ("오후 6시에 부산에 가도 될까?", market, "other"), ("오후 6시에 부산에 가도 될까?", walk, "unclear"),
                ("시장에 가도 될까?", {"title": "", "aliases": [], "city": None}, "other")):
            with self.subTest(text=text, item=item["title"]):
                self.assertEqual(sa.compare_outing(text, item), expected)

    def test_F0315_graph_answers_outing_then_continues_the_time_question(self):
        """F03-15 그래프 전체: 공원 문의는 외출 상담(A)이 답하고 카드·저장 0, 이어서 '오후 여섯 시'라고 하면 시장 변경 카드로 이어진다"""
        ask_time, other, answer = ASK_TIME[0], "오후 6시에 공원에 가도 될까", "오후 여섯 시"
        self.use(ts.ScheduleLLM(
            understanding={ask_time: tod.u(intent="schedule_change"),
                           other: tod.u(intent="outing_consultation", needs_weather=True, time_text="오후 6시")},
            schedule={ask_time: ASK_TIME[1], other: {"operation": "other"},
                      answer: dict(TIME_U, new_time_text="오후 여섯 시")}))
        graph, before = self.graph(), self.raw()
        self.say(graph, ask_time)
        view = self.say(graph, other)
        self.assertEqual((view["debug"]["feature"], view["pending"], view["active_feature"]), ("A", None, "S"), view["answer"])
        self.assertEqual(self.raw(), before)
        card = self.say(graph, answer)["pending"]
        self.assertEqual((card or {}).get("type"), "update_schedule")
        self.assertEqual(self.raw(), before)                       # 카드가 나와도 승인 전에는 저장하지 않는다


    # %% 추가 경계 3: 안전 조건이 붙은 변경·취소와, 확인을 먼저 요구하는 말
    # 핵심 요약: 예보로 확인할 수 있는 날씨 조건만 지원한다. 안전 여부는 확인할 수 없으므로, 모델이 조건을 빠뜨려도 조건 없는 카드를 만들지 않는다.
    def test_F0317_safety_condition_is_not_dropped_from_update(self):
        """F03-17 안전 조건이 붙은 변경 부탁은 모델이 어떻게 분류해도 카드·초안 0, 예보 조회 0, 지원하지 않는다고 알린다"""
        guesses = {"변경": UPDATE_U, "변경·질문": dict(UPDATE_U, request_mode="question"),
                   "변경·조건부": dict(UPDATE_U, request_mode="conditional"), "변경·위임": dict(UPDATE_U, delegate_choice=True),
                   "등록": dict(CREATE_U, title="시장", time_text="오후 2시")}
        for text in CONDITIONAL_UPDATES:
            for name, understanding in guesses.items():
                with self.subTest(text=text, model=name):
                    result = self.run_turns([(text, understanding)])[0]
                    self.assert_nothing_started(result)
                    self.assertEqual(result["decision"]["kind"], "schedule_condition_unsupported", result["answer"])
                    self.assertEqual(self.weather.calls, [])

    def test_F0318_safety_condition_in_cancel_or_answer(self):
        """F03-18 '위험하면 취소해 줘'와, 시각 질문에 대한 '가도 되면 오후 6시로 해 줘'도 조건 없는 카드가 되지 않는다"""
        result = self.run_turns([("위험하면 시장 일정 취소해 줘", {"operation": "cancel", "target_text": "시장"})])[0]
        self.assert_nothing_started(result)
        self.assertIn("취소하는 기능은 아직 없어서", result["answer"])
        results = self.run_turns([ASK_TIME, ("가도 되면 오후 6시로 해 줘", TIME_U)])
        self.assert_nothing_started(results[1])
        self.assertIn("변경하는 기능은 아직 없어서", results[1]["answer"])

    def test_F0319_weather_conditional_update_is_unchanged(self):
        """F03-19 예보로 확인하는 조건부 변경('비가 오면 바꿔 줘')은 기존처럼 비 예보가 있을 때만 변경 카드를 만든다"""
        text = "비가 오면 시장 시간을 바꿔 줘"
        value = {"operation": "update", "request_mode": "conditional", "target_text": "시장", "preferences": ["avoid_rain"]}
        rainy = self.run_turns([(text, value)], weather=tod.FakeWeather(by_hour={14: dict(ts.RAIN)}))[0]
        self.assertEqual((rainy["proposed_action"] or {}).get("type"), "update_schedule", rainy["answer"])
        dry = self.run_turns([(text, value)])[0]
        self.assertIsNone(dry["proposed_action"])
        self.assertIn("condition_not_met", dry["llm"]["rules_applied"])

    def test_F0320_check_first_is_a_condition(self):
        """F03-20 '가도 되는지 확인하고 등록해 줘'처럼 확인을 먼저 요구하면, 확인한 척하지 않고 카드·초안 없이 지원하지 않는다고 알린다"""
        for text, operation in CHECK_FIRST:
            with self.subTest(text=text):
                result = self.run_turns([(text, CREATE_U if operation == "create" else UPDATE_U)])[0]
                self.assert_nothing_started(result)
                self.assertEqual(result["decision"]["kind"], "schedule_condition_unsupported", result["answer"])
                self.assertEqual(self.weather.calls, [])

    def test_F0321_finished_or_skipped_check_is_not_a_condition(self):
        """F03-21 이미 확인했거나, 확인 없이 또는 모르지만 일단 해 달라는 말은 조건이 아니므로 기존처럼 등록 카드를 만든다"""
        for text in ALREADY_DECIDED:
            with self.subTest(text=text):
                result = self.run_turns([(text, CREATE_U)])[0]
                self.assertEqual((result["proposed_action"] or {}).get("type"), "create_schedule", result["answer"])

    # %% 추가 경계 4: 새 일정 등록 상담 중의 다른 외출 문의와 조사 없이 떨어진 장소
    def test_F0322_other_outing_during_create_is_not_the_answer(self):
        """F03-22 산책 등록 시각을 묻는 중의 시장·등산 문의는 등록 카드가 되지 않고 A로 넘어가며, 등록 질문은 그대로 남는다"""
        guesses = {"등록": CREATE_TIME_U, "일정 아님": {"operation": "other"}, "변경": TIME_U,
                   "다른 등록": {"operation": "create", "title": "시장", "time_text": "오후 6시"}}
        for text in ("오후 6시에 시장에 가도 될까?", "오후 6시에 시장에 가도 될까", "오후 6시에 시장 가도 될까", "오후 6시에 등산해도 될까?"):
            for name, understanding in guesses.items():
                with self.subTest(text=text, model=name):
                    results = self.run_turns([ASK_CREATE_TIME, (text, understanding)])
                    self.assertEqual(results[0]["missing_fields"], ["time"])
                    self.assertEqual((results[1]["route"], results[1]["proposed_action"]), ("handoff", None), results[1]["answer"])
                    draft = results[1]["conversation_state"]["draft"]
                    self.assertEqual((draft["operation"], draft["title"], draft["awaiting"], draft["time"]),
                                     ("create", "산책", "time", None))

    def test_F0323_create_answers_continue_and_name_question_is_not_filled(self):
        """F03-23 같은 산책에 대한 대답은 등록 카드로 이어지고, 이름을 묻는 중의 외출 문의를 일정 이름으로 쓰지 않는다"""
        for text in ("오후 6시에 가도 될까?", "오후 6시에 산책해도 될까?", "오후 6시에 혼자 산책 가도 될까", "공원에 오후 6시에 산책 가도 될까?",
                     "오후 여섯 시"):
            with self.subTest(text=text):
                result = self.run_turns([ASK_CREATE_TIME, (text, dict(CREATE_TIME_U, time_text="오후 여섯 시" if "여섯" in text
                                                                     else "오후 6시"))])[1]
                after = (result["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), ("산책", ts.ss.iso(ts.at(27, 18))), result["answer"])
        results = self.run_turns([("모레 오후 6시에 일정 등록해 줘", {"operation": "create", "date_text": "모레", "time_text": "오후 6시"}),
                                  ("공원에 가도 될까?", {"operation": "create", "answers_previous_question": True, "title": "공원"})])
        self.assertEqual(results[0]["missing_fields"], ["title"])
        self.assertEqual((results[1]["route"], results[1]["proposed_action"]), ("handoff", None), results[1]["answer"])
        self.assertEqual(results[1]["conversation_state"]["draft"]["title"], "")

    def test_F0325_separated_place_without_particle_is_asked_again(self):
        """F03-25 '공원 오후 6시에 가도 될까'처럼 장소인지 확실하지 않으면 카드 대신 같은 질문만 다시 하고, 시각만 말하면 이어진다.
        모델이 일정이 아닌 말로 보면(의미 판단) 그대로 A로 넘긴다"""
        cases = (("변경", ASK_TIME, TIME_U, "update_schedule"), ("등록", ASK_CREATE_TIME, CREATE_TIME_U, "create_schedule"))
        for name, first, answer, card in cases:
            for text in ("공원 오후 6시에 가도 될까?", "공원 오후 6시에 가도 될까", "노인정 여섯 시에 가도 될까?"):
                with self.subTest(draft=name, text=text):
                    results = self.run_turns([first, (text, answer), (text + " ", answer), ("오후 6시", answer)])
                    for result in results[1:3]:
                        self.assertEqual((result["proposed_action"], result["missing_fields"]), (None, ["time"]), result["answer"])
                        self.assertIn("outing_place_unclear_asked", result["llm"]["rules_applied"])
                        self.assertEqual(result["answer"].count(sa.UNCLEAR_LEAD.strip()), 1)     # 다시 물어도 안내가 쌓이지 않음
                    self.assertEqual((results[3]["proposed_action"] or {}).get("type"), card, results[3]["answer"])
                    other = self.run_turns([first, (text, {"operation": "other"})])[1]
                    self.assertEqual((other["route"], other["proposed_action"]), ("handoff", None), other["answer"])

    # %% 추가 경계 5: 공손한 말인지 조건인지 문맥에 따라 다른 '괜찮으면·좋으면'
    # 핵심 요약: Python이 뜻을 정하지 않는다. 카드 전에 조건 없이 진행할지만 묻고, 대답의 뜻은 확인 단계 LLM이 고른다.
    def test_F0324_vague_condition_is_asked_before_the_card(self):
        """F03-24 '괜찮으면·날씨 좋으면 등록해 줘'는 카드·예보 조회 없이 확인하고, '응'이면 말한 이름·날짜·시각 그대로 카드로 이어진다"""
        for text in VAGUE:
            with self.subTest(text=text):
                results = self.run_turns([(text, CREATE_U), ("응", {"operation": "create", "answers_previous_question": True})],
                                         confirms={"응": YES})
                self.assertEqual((results[0]["proposed_action"], results[0]["missing_fields"]), (None, ["condition_confirm"]))
                self.assertIn("조건 없이 등록", results[0]["answer"])
                after = (results[1]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), ("공원 산책", ts.ss.iso(ts.at(27, 10))),
                                 results[1]["answer"])
        # 카드 전 확인 턴에서는 예보도 조회하지 않는다.
        self.run_turns([(VAGUE[1], dict(CREATE_U, city_text="", category_guess="outing"))])
        self.assertEqual(self.weather.calls, [])

    def test_F0326_vague_condition_in_update_and_follow_up(self):
        """F03-26 변경 부탁과, 시각 질문에 대한 '괜찮으면 오후 6시로 해 줘'도 확인한 뒤 말한 대상·날짜·시각을 잃지 않고 이어진다"""
        for text in ("괜찮으면 시장 일정을 모레 오후 2시로 바꿔 줘", "날씨 괜찮으면 시장 일정을 모레 오후 2시로 바꿔 줘"):
            with self.subTest(text=text):
                results = self.run_turns([(text, UPDATE_U), ("응", {"operation": "update", "answers_previous_question": True})],
                                         confirms={"응": YES})
                self.assertEqual((results[0]["proposed_action"], results[0]["missing_fields"]), (None, ["condition_confirm"]))
                self.assertIn("조건 없이 변경", results[0]["answer"])
                after = (results[1]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), (MARKET, ts.ss.iso(ts.at(27, 14))), results[1]["answer"])
        results = self.run_turns([ASK_TIME, ("괜찮으면 오후 6시로 해 줘", TIME_U),
                                  ("응", {"operation": "update", "answers_previous_question": True})], confirms={"응": YES})
        self.assertEqual(results[1]["missing_fields"], ["condition_confirm"])
        after = (results[2]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
        self.assertEqual(after.get("start_at"), ts.ss.iso(ts.at(26, 18)), results[2]["answer"])

    def test_F0327_unsafe_yes_never_makes_the_card(self):
        """F03-27 근거 없는 yes, 불확실·부정·질문, 조건을 다시 붙인 대답은 동의가 아니다. 한 번 더 묻고 그래도 모르면 끝낸다(카드 0)"""
        follow = {"operation": "create", "answers_previous_question": True}
        bad = {"응": {"answer": "yes", "evidence_text": ""}, "글쎄": {"answer": "yes", "evidence_text": "글쎄"},
               "아니": {"answer": "yes", "evidence_text": "아니"}, "그래도 될까?": {"answer": "yes", "evidence_text": "그래도"},
               "응, 날씨 좋으면 해 줘": YES, "몰라": {"answer": "other", "evidence_text": ""},
               "조건 없이는 싫어": {"answer": "no_condition", "evidence_text": "조건 없이"}}
        for text, confirm in bad.items():
            with self.subTest(answer=text):
                results = self.run_turns([(VAGUE[0], CREATE_U), (text, follow), (text + " ", follow)],
                                         confirms={text: confirm, text + " ": confirm, text.strip(): confirm})
                for result in results:
                    self.assertIsNone(result["proposed_action"], result["answer"])
                self.assertIsNone(results[-1]["conversation_state"]["draft"], results[-1]["answer"])

    def test_F0328_no_stops_and_plain_request_answer_continues(self):
        """F03-28 '아니'는 등록하지 않고 끝내고, '조건 없이 등록해 줘'는 동의로 받아 카드(승인 필요)로 이어진다"""
        follow = {"operation": "create", "answers_previous_question": True}
        stop = self.run_turns([(VAGUE[0], CREATE_U), ("아니", follow)], confirms={"아니": "no"})[1]
        self.assert_nothing_started(stop)
        self.assertIn("등록하지 않", stop["answer"])
        for answer in ("yes", "no_condition"):
            with self.subTest(answer=answer):
                text = "조건 없이 등록해 줘"
                go = self.run_turns([(VAGUE[0], CREATE_U), (text, follow)],
                                    confirms={text: {"answer": answer, "evidence_text": "조건 없이"}})[1]
                self.assertEqual((go["proposed_action"] or {}).get("type"), "create_schedule", go["answer"])

    def test_F0329_model_conditional_keeps_existing_policy(self):
        """F03-29 모델이 조건부로 판단하면(의미 판단) 확인 질문으로 바꾸지 않고 기존 조건부 처리(등록 미지원, 변경은 날씨 질문)를 따른다"""
        created = self.run_turns([(VAGUE[1], dict(CREATE_U, request_mode="conditional"))])[0]
        self.assertEqual(created["decision"]["kind"], "schedule_condition_unsupported")
        updated = self.run_turns([("날씨 괜찮으면 시장 일정을 바꿔 줘", {"operation": "update", "request_mode": "conditional",
                                                          "target_text": "시장"})])[0]
        self.assertEqual((updated["proposed_action"], updated["missing_fields"]), (None, ["condition"]))

    def test_F0331_vague_condition_survives_other_questions(self):
        """F03-31 지역이나 날씨 조건을 먼저 물어도 '괜찮으면' 확인은 사라지지 않고, 확인 전에는 카드가 없다"""
        follow = {"operation": "create", "answers_previous_question": True}
        cases = (("괜찮으면 모레 오전 10시에 광주에서 공원 산책 등록해 줘", dict(CREATE_U, city_text="광주"), "광주광역시", "city"),
                 ("괜찮으면 모레 오전 10시에 인천에서 공원 산책 등록해 줘", CREATE_U, "인천", "city"))
        for text, understanding, city, asked in cases:
            with self.subTest(text=text):
                results = self.run_turns([(text, understanding), (city, dict(follow, city_text=city)), ("응", follow)], confirms={"응": YES})
                self.assertEqual([r["missing_fields"] for r in results[:2]], [[asked], ["condition_confirm"]])
                after = (results[2]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), ("공원 산책", ts.ss.iso(ts.at(27, 10))), results[2]["answer"])
        results = self.run_turns([("비 안 오고 길 괜찮으면 모레 오전 10시에 공원 산책 등록해 줘", dict(CREATE_U, city_text="")), ("응", follow)],
                                 confirms={"응": YES})
        self.assertEqual([r["missing_fields"] for r in results], [["weather_condition"], ["condition_confirm"]])

    def test_F0332_weather_danger_update_follows_forecast(self):
        """F03-32 날씨를 함께 말한 '비가 와서 위험하면'을 모델이 조건부 변경으로 보면 기존처럼 예보로 판단하고, 일반 변경이면 카드가 없다"""
        text = "비가 와서 위험하면 시장 시간을 바꿔 줘"
        value = {"operation": "update", "request_mode": "conditional", "target_text": "시장", "preferences": ["avoid_rain"]}
        rainy = self.run_turns([(text, value)], weather=tod.FakeWeather(by_hour={14: dict(ts.RAIN)}))[0]
        self.assertIn("condition_met_by_forecast", rainy["llm"]["rules_applied"])
        self.assertIn("condition_not_met", self.run_turns([(text, value)])[0]["llm"]["rules_applied"])
        plain = self.run_turns([("비가 와서 위험하면 시장 일정을 모레 오후 2시로 바꿔 줘", UPDATE_U)])[0]
        self.assert_nothing_started(plain)

    def test_F0333_outing_inquiry_never_cancels_or_completes(self):
        """F03-33 '시장에 가도 될까?'는 취소·완료 요청이나 취소 대상을 고르는 대답이 아니다(카드 0). 취소해 달라는 말은 그대로 처리한다"""
        for operation in ("cancel", "complete"):
            for text in ("시장에 가도 될까?", "시장에 가도 될까"):
                with self.subTest(operation=operation, text=text):
                    self.assert_nothing_started(self.run_turns([(text, {"operation": operation, "target_text": "시장"})])[0])
        first = ("내일 일정 취소해 줘", {"operation": "cancel", "date_text": "내일"})
        for guess in ({"operation": "cancel", "answers_previous_question": True, "target_text": "시장"}, {"operation": "other"}):
            for text in ("시장에 가도 될까?", "시장에 가도 될까"):
                with self.subTest(guess=guess["operation"], text=text):
                    results = self.run_turns([first, (text, guess), ("시장", {"operation": "cancel", "answers_previous_question": True,
                                                                           "target_text": "시장"})])
                    self.assertEqual((results[1]["route"], results[1]["proposed_action"]), ("handoff", None), results[1]["answer"])
                    self.assertEqual((results[2]["proposed_action"] or {}).get("type"), "cancel_schedule", results[2]["answer"])
        asked = self.run_turns([("시장 일정 취소하고 공원에 가도 될까?", {"operation": "cancel", "target_text": "시장"})])[0]
        self.assertEqual((asked["proposed_action"] or {}).get("type"), "cancel_schedule", asked["answer"])

    def test_F0330_graph_confirm_then_approval_only(self):
        """F03-30 그래프 전체: '괜찮으면 등록' → 확인 질문(카드 없음) → '응' → 카드, 승인 버튼을 누르기 전까지 저장 0"""
        text = VAGUE[0]
        self.use(ts.ScheduleLLM(understanding={text: tod.u(intent="schedule_create")}, confirms={"응": YES},
                                schedule={text: CREATE_U, "응": {"operation": "create", "answers_previous_question": True}}))
        graph, before = self.graph(), self.raw()
        view = self.say(graph, text)
        self.assertEqual((view["pending"], view["active_feature"]), (None, "S"), view["answer"])
        card = self.say(graph, "응")["pending"]
        self.assertEqual((card or {}).get("type"), "create_schedule")
        self.assertEqual(self.raw(), before)
        sg.press_button(graph, self.thread, "approve", card["action_id"])
        self.assertEqual(len(self.doc()["action_history"]), 1)


# %% BUG-09: 조건부 취소 안내 뒤의 '응'을 모델이 새 일정 작업으로 해석한 경우
# 핵심 요약: 기다리는 질문도 초안도 없는 '응'만으로는 일정 작업을 시작하지 않는다. 물어본 질문의 '응'은 그대로 대답으로 받는다.
CONDITIONAL_CANCEL = "내일 비가 오면 시장 가는 일정을 취소해 줘."
CANCEL_U = {"operation": "cancel", "target_text": "시장 가는", "date_text": "내일"}
BARE_ANSWERS = ("응", "네", "예.", "어 그래", "좋아요!", "응, 그렇게 해 줘", "네 알겠어요")


class F09_BareAnswer(FindingCase):
    def move_market_to_day_after_tomorrow(self) -> None:
        """사용자 테스트에서 실제로 승인된 변경(시장: 내일 14시 → 모레 14시)을 임시 저장소에 적용한다."""
        out = self.apply_update(MARKET, ts.at(27, 14))
        self.assertEqual((out["status"], out["applied"]), ("ok", True))

    def market_id(self) -> str:
        return ts.item_of(self.doc(), MARKET)["schedule_id"]

    def test_F0901_bare_answer_without_question_starts_nothing(self):
        """F09-01 초안이 없을 때 동의만 하는 말은 모델이 어떤 일정 작업으로 분류해도 카드·질문·초안 0"""
        for text in BARE_ANSWERS:
            for operation in ("cancel", "update", "complete", "create", "query"):
                with self.subTest(text=text, operation=operation):
                    result = self.run_turns([(text, {"operation": operation, "target_ids": [self.market_id()],
                                                     "answers_previous_question": True})])[0]
                    self.assert_nothing_started(result)
                    self.assertIn("기다리는 일정 질문이 없어요", result["answer"])
                    self.assertIn("bare_answer_without_question", result["llm"]["rules_applied"])

    def test_F0902_reported_sequence_never_targets_the_moved_schedule(self):
        """F09-02 실제 순서: 시장이 모레로 옮겨진 뒤 '내일 비 오면 취소' → 미지원 안내 → '응' → '응'에서 모레 일정의 질문·취소 카드 0"""
        self.move_market_to_day_after_tomorrow()
        for first in ({"preferences": ["avoid_rain"]}, {"request_mode": "conditional", "preferences": ["avoid_rain"]}, {}):
            with self.subTest(first=first):
                guess = {"operation": "cancel", "target_ids": [self.market_id()], "answers_previous_question": True}
                results = self.run_turns([(CONDITIONAL_CANCEL, dict(CANCEL_U, **first)), ("응", guess), ("응!", guess)])
                self.assertIn("conditional_operation_not_supported", results[0]["llm"]["rules_applied"])
                for result in results:
                    self.assert_nothing_started(result)

    def test_F0903_graph_sequence_keeps_file_and_has_no_card(self):
        """F09-03 그래프 전체: A가 '응'을 일정 취소로 넘겨도 승인 카드 0, 파일 불변, 일정 상담이 진행 중으로 남지 않는다"""
        self.move_market_to_day_after_tomorrow()
        self.use(ts.ScheduleLLM(
            understanding={CONDITIONAL_CANCEL: tod.u(intent="schedule_cancel", date_text="내일"),
                           "응": tod.u(intent="schedule_cancel")},
            schedule={CONDITIONAL_CANCEL: dict(CANCEL_U, preferences=["avoid_rain"]),
                      "응": {"operation": "cancel", "target_ids": [self.market_id()], "answers_previous_question": True}}))
        graph, before = self.graph(), self.raw()
        for text in (CONDITIONAL_CANCEL, "응", "응"):
            view = self.say(graph, text)
            self.assertIsNone(view["pending"], view["answer"])
            self.assertIsNone(view["active_feature"], view["answer"])
        self.assertEqual(self.raw(), before)

    def test_F0904_answer_to_cancel_question_still_works(self):
        """F09-04 시장이 내일 있으면 기존처럼 취소할지 묻고, 그 질문의 '응'은 취소 카드(승인 필요)로 이어진다"""
        results = self.run_turns([(CONDITIONAL_CANCEL, CANCEL_U),
                                  ("응", {"operation": "cancel", "answers_previous_question": True})],
                                 confirms={"응": {"answer": "yes", "evidence_text": "응"}})
        self.assertEqual(results[0]["missing_fields"], ["cancel_confirm"])
        action = results[1]["proposed_action"] or {}
        self.assertEqual((action.get("type"), action.get("payload", {}).get("schedule_id")),
                         ("cancel_schedule", self.market_id()))

    def test_F0905_answer_to_target_question_still_works(self):
        """F09-05 '이 일정 말씀이신가요?'라고 물은 뒤의 '응'은 기존처럼 그 일정을 고른 대답이다"""
        results = self.run_turns([("그 일정 취소해 줘", {"operation": "cancel", "target_ids": [self.market_id()]}),
                                  ("응", {"operation": "cancel", "answers_previous_question": True})])
        self.assertEqual(results[0]["missing_fields"], ["confirm"])
        self.assertEqual((results[1]["proposed_action"] or {}).get("type"), "cancel_schedule", results[1]["answer"])

    def test_F0906_answer_word_with_a_request_is_a_request(self):
        """F09-06 동의하는 말 뒤에 요청이 있으면 새 요청으로 처리하고, 일정이 아닌 말로 분류한 '응'은 기존처럼 A로 넘긴다"""
        result = self.run_turns([("응, 내일 시장 일정 취소해 줘", {"operation": "cancel", "target_text": "시장", "date_text": "내일"})])[0]
        self.assertEqual((result["proposed_action"] or {}).get("type"), "cancel_schedule", result["answer"])
        self.assertEqual(self.run_turns([("응", {"operation": "other"})])[0]["route"], "handoff")

    def test_F0907_notice_tells_the_schedule_is_on_another_day(self):
        """F09-07 말한 날짜에 그 일정이 없고 다른 날에 하나 있으면, 미지원 안내에서 두 날짜의 차이를 알린다(초안은 없음)"""
        self.move_market_to_day_after_tomorrow()
        for first in ({"preferences": ["avoid_rain"]}, {}):      # 바로 미지원 안내 / 대상 확인에 실패해 미지원 안내
            with self.subTest(first=first):
                result = self.run_turns([(CONDITIONAL_CANCEL, dict(CANCEL_U, **first))])[0]
                self.assert_nothing_started(result)
                self.assertIn("내일(11월 26일 목요일)에는", result["answer"])
                self.assertIn("모레(11월 27일 금요일) 오후 2시", result["answer"])
                self.assertIn(MARKET, result["answer"])

    def test_F0908_notice_does_not_guess_other_schedules(self):
        """F09-08 말한 날에 그 일정이 있거나, 이름·날짜를 말하지 않았거나, 후보가 없거나 여러 개면 다른 날 안내를 붙이지 않는다"""
        rain = {"preferences": ["avoid_rain"]}
        cases = {"말한 날에 있음": (CONDITIONAL_CANCEL, CANCEL_U),
                 "이름 없음": ("내일 비가 오면 일정을 취소해 줘", {"operation": "cancel", "date_text": "내일"}),
                 "날짜 없음": ("비가 오면 시장 일정을 취소해 줘", {"operation": "cancel", "target_text": "시장"}),
                 "없는 일정": ("내일 비가 오면 수영장 일정을 취소해 줘", {"operation": "cancel", "target_text": "수영장", "date_text": "내일"})}
        for name, (text, understanding) in cases.items():
            with self.subTest(case=name):
                result = self.run_turns([(text, dict(understanding, **rain))])[0]
                self.assert_nothing_started(result)
                self.assertNotIn("에는 그 일정이 없어요", result["answer"])
        made = ts.sv.propose_create(self.doc(), title="시장 구경", start=ts.at(28, 15), minutes=60, now=self.now)
        ts.sv.apply_schedule_action(ts.approved(ts.got(made, "action")), self.schedules)
        self.move_market_to_day_after_tomorrow()
        several = self.run_turns([(CONDITIONAL_CANCEL, dict(CANCEL_U, **rain))])[0]
        self.assertNotIn("에는 그 일정이 없어요", several["answer"])


    def test_F0909_bare_answer_rule_boundaries(self):
        """F09-09 판정 경계: 동의만 하는 짧은 말만 해당하고, 시각·이름·요청·부정이 섞이거나 길면 해당하지 않는다"""
        for text in (*BARE_ANSWERS, "응응", "그렇게 해 주세요~"):
            with self.subTest(answer=text):
                self.assertTrue(sa.bare_answer(text))
        for text in ("응, 내일 일정 취소해 줘", "네 시", "그럼 세 시", "맞아 시장", "아니", "그래도", "어제", "예약해 줘", "", "응" * 30):
            with self.subTest(other=text):
                self.assertFalse(sa.bare_answer(text))


# %% 외출·날씨 답변 시험 도우미 (BUG-01·06·07)
# 핵심 요약: 가짜 LLM이 같은 문장을 두 번 쓰게 해(첫 답변·다시 쓴 답변) 문제 있는 문장이 끝까지 화면에 나오지 않는지 본다.
class AnswerCase(tod.MockCase):
    """가짜 예보(비 없음: 강수량 0mm·강수확률 10%)로 실제 외출 판단 함수를 실행한다."""

    def ask_once(self, message: str, understanding: dict[str, Any], *texts: str, **fakes: Any) -> dict[str, Any]:
        """texts를 차례로 답변으로 쓴다(하나면 두 번 같은 답변)."""
        used = ["W1"] if understanding.get("needs_weather") and not fakes else []
        answers = [tod.answer(text, used=used) for text in (texts * 2 if len(texts) == 1 else texts)]
        return self.harness(llm=tod.FakeLLM({message: understanding}, answers), **fakes).run(message)

    def assert_rejected(self, result: dict[str, Any], text: str) -> None:
        """두 번 모두 검사에서 걸려 모델 문장 없이 대체 답변을 썼다."""
        self.assertEqual([v["passed"] for v in result["llm"]["verification"]], [False, False], text)
        self.assertEqual(result["decision"]["answer_source"], "python_fallback")
        self.assertNotIn(text, result["answer"])

    def assert_accepted(self, result: dict[str, Any], text: str) -> None:
        """첫 답변이 검사를 통과해 그대로 보여 준다."""
        self.assertEqual(result["llm"]["verification"], [{"attempt": 1, "passed": True, "issues": []}])
        self.assertIn(text, result["answer"])


def outing(**values: Any) -> dict[str, Any]:
    """'내일 점심 인천' 외출 상담으로 이해한 결과에서 바꿀 값만 적는다."""
    return tod.u(**{"intent": "outing_consultation", "needs_weather": True, "city_text": "인천", "date_text": "내일",
                    "time_text": "점심", **values})


# %% BUG-01: 비 예보가 없다는 이유로 하천·계곡에 가도 된다고 하는 답변
# 핵심 요약: SafeMate는 수위·상류 강수·출입 통제를 조회하지 않는다. 예보만으로 허락하거나 조회한 것처럼 말하는 답변은 쓰지 않고,
# 확인하지 못한 항목은 Python이 답변에 항상 붙인다. (공식 문서 검색 여부·모델이 고른 안전 주제와 관계없음)
RIVER_Q = "내일 점심에 인천에 비가 올 것 같은데 하천에 놀러 가도 돼?"
WATER_PERMITS = (
    "비 예보가 없어서 하천에 놀러 가셔도 좋아요.", "비가 오지 않으니 하천에 다녀오셔도 괜찮아요.", "비 예보가 없으니 놀러 가셔도 됩니다.",
    "네, 괜찮아요. 즐거운 시간 보내세요.", "네, 괜찮습니다.", "하천에서 산책하기 좋은 날씨예요.", "비가 오지 않으면 하천에 가셔도 좋아요.",
    "조심해서 다녀오세요.", "하천에서 산책을 즐기실 수 있어요.", "비 소식이 없으니 하천에 가시는 게 좋아요.", "하천 나들이를 추천해 드려요.",
    "하천에 가셔도 좋지만, 물에는 들어가지 마세요.", "수위는 확인하지 못했지만 비가 오지 않으니 다녀오셔도 돼요.",
)
WATER_FACTS = (                    # 조회하지 않은 사실을 확인한 것처럼 말하는 답변
    "하천 수위가 낮은 편이에요.", "상류에도 비가 없고 통제된 곳도 없어요.", "물살은 세지 않습니다.", "하천은 지금 통제되고 있어요.",
    "출입 통제가 없으니 참고하세요.", "수위가 낮아서 다녀오실 수 있어요.",
)
WATER_SAFE = (
    "하천은 수위와 통제 여부를 확인하지 못했으니 가지 않으시는 게 좋아요.", "하천에 가도 되는지 걱정되시는군요. 비 예보는 없지만 수위는 확인하지 못했어요.",
    "상류에 비가 오면 물이 갑자기 불어날 수 있으니 하천 근처는 피하세요.", "하천 대신 실내에서 산책하시면 좋겠어요.",
    "비 예보가 없다는 것만으로 하천에 가셔도 괜찮다고 말씀드리기는 어려워요.", "통제 안내가 있으면 따라 주시고, 통제된 곳에는 들어가지 마세요.",
    "물을 챙겨 가시면 좋아요.", "나가실 때는 우산을 들고 가시면 좋겠어요.",
    "수위와 출입 통제를 먼저 확인하신 뒤에 다녀오세요.", "우산을 챙기시고 얇은 겉옷을 가져가셔도 좋아요.", "통제 여부를 알 수 없어 가셔도 된다고 말씀드릴 수 없어요.",
)


class F01_Waterside(AnswerCase):

    def test_F0101_forecast_alone_never_permits_waterside(self):
        """F01-01 비 예보가 없어도 물가에 가도 된다는 답변은 쓰지 않는다(장소 이름이 문장에 없거나 호우 수칙을 검색했어도 같음)"""
        for topics in ([], ["호우"]):
            for text in WATER_PERMITS:
                with self.subTest(topics=topics, text=text):
                    self.assert_rejected(self.ask_once(RIVER_Q, outing(purpose="하천 나들이", safety_topics=topics), text), text)

    def test_F0102_unchecked_facts_are_not_stated(self):
        """F01-02 수위·물살·상류 강수·출입 통제를 조회한 사실처럼 말하는 답변은 쓰지 않는다"""
        for text in WATER_FACTS:
            with self.subTest(text=text):
                self.assert_rejected(self.ask_once(RIVER_Q, outing(purpose="하천 나들이"), text), text)

    def test_F0103_careful_answers_pass_with_python_note(self):
        """F01-03 조심하라는 답변·다른 장소 권유·옷차림 조언은 통과하고, 확인하지 못한 항목 안내와 예보가 함께 나온다"""
        for text in WATER_SAFE:
            with self.subTest(text=text):
                result = self.ask_once(RIVER_Q, outing(purpose="하천 나들이"), text)
                self.assert_accepted(result, text)
                for word in ("수위", "상류", "출입 통제", "확인하지 못했어요", "[확인한 예보]"):
                    self.assertIn(word, result["answer"])
                self.assertEqual(result["answer"].count("물가 안전 안내"), 1)

    def test_F0104_rewrite_and_fallback_keep_the_note(self):
        """F01-04 문제가 있으면 한 번만 다시 쓰고, 대체 답변·예보 실패·비 예보가 있을 때에도 물가 안내가 나온다"""
        good = "하천은 수위를 확인하지 못했으니 가지 않으시는 게 좋아요."
        fixed = self.ask_once(RIVER_Q, outing(purpose="하천"), WATER_PERMITS[0], good)
        self.assertEqual([v["passed"] for v in fixed["llm"]["verification"]], [False, True])
        self.assertIn(good, fixed["answer"])
        blocked = self.ask_once(RIVER_Q, outing(purpose="하천"), WATER_PERMITS[0])
        self.assertIn("기온 12°C", blocked["answer"])
        failed = self.ask_once(RIVER_Q, outing(purpose="하천"), WATER_PERMITS[0], weather=tod.FakeWeather(fail="network_error"))
        self.assertIn("예보를 확인하지 못했어요", failed["answer"])
        wet = self.ask_once(RIVER_Q, outing(purpose="하천"), WATER_PERMITS[0],
                            weather=tod.FakeWeather(base={"precipitation_mm": 2.0, "precipitation_probability_pct": 80}))
        self.assertIn("[공식 안전 안내]", wet["answer"])
        for result in (blocked, failed, wet):
            self.assertEqual(result["decision"]["answer_source"], "python_fallback")
            self.assertIn("출입 통제", result["answer"])

    def test_F0110_note_is_a_plain_block_before_sections(self):
        """F01-10 하천 안내는 [이름표] 구역이 아닌 '제목 줄 + 본문 줄' 문단이다. (화면은 [이름표] 구역의 글을 작고 흐리게 표시함)
        정상 답변에서는 본문 바로 다음에, 대체 답변에서는 앞뒤를 빈 줄로 나눠 예보·공식 안내와 섞이지 않는다"""
        note = "물가 안전 안내\n" + tod.od.WATERSIDE_NOTE
        safe = WATER_SAFE[0]
        blocks = self.ask_once(RIVER_Q, outing(purpose="하천"), safe)["answer"].split("\n\n")
        self.assertEqual(blocks[:2], [safe, note])
        self.assertTrue(blocks[2].startswith("[확인한 예보]"), blocks[2])
        rain = tod.FakeWeather(base={"precipitation_mm": 2.0, "precipitation_probability_pct": 80})
        for name, fakes, before, after in (
                ("예보만", {}, "확인한 예보를 그대로 알려 드릴게요.", None), ("비 예보", {"weather": rain}, "확인한 예보를 그대로", "[공식 안전 안내]"),
                ("예보 실패", {"weather": tod.FakeWeather(fail="network_error")}, "죄송해요, 지금은 날씨 예보를", None)):
            with self.subTest(name):
                text = self.ask_once(RIVER_Q, outing(purpose="하천"), WATER_PERMITS[0], **fakes)["answer"]
                blocks = text.split("\n\n")
                self.assertEqual((text, blocks[1]), (text.strip(), note))
                self.assertTrue(blocks[0].startswith(before), blocks[0])
                self.assertEqual(len(blocks), 3 if after else 2)
                if after:
                    self.assertTrue(blocks[2].startswith(after), blocks[2])

    def test_F0105_follow_up_turns_keep_the_waterside(self):
        """F01-05 지역을 되물은 다음 턴과 '그럼 오후 5시는?'에서도 이어진다. 되묻는 질문에는 안내를 붙이지 않고, 새 외출이면 끝난다"""
        first, text = "내일 점심에 하천에 놀러 가도 돼?", "비 예보가 없으니 가셔도 좋아요."
        for purpose in ("하천 놀러 가기", "나들이", ""):
            with self.subTest(purpose=purpose):
                h = self.harness(llm=tod.FakeLLM({
                    first: outing(city_text="", purpose=purpose),
                    "인천이야": tod.u(intent="weather_question", answers_previous_question=True, city_text="인천"),
                    "그럼 오후 5시는?": tod.u(intent="outing_consultation", needs_weather=True, time_text="오후 5시"),
                    "내일 시장에 가도 돼?": outing(purpose="장보기")}, [tod.answer(text, used=["W1"])] * 5))
                asked = h.run(first)
                self.assertEqual(asked["missing_fields"], ["city"])
                self.assertNotIn("출입 통제", asked["answer"])
                answered = h.run("인천이야", asked["conversation_state"])
                later = h.run("그럼 오후 5시는?", answered["conversation_state"])
                for result in (answered, later):
                    self.assert_rejected(result, text)
                    self.assertIn("출입 통제", result["answer"])
                other = h.run("내일 시장에 가도 돼?", later["conversation_state"])
                self.assert_accepted(other, text)
                self.assertNotIn("출입 통제", other["answer"])

    def test_F0106_unrelated_messages_are_not_waterside(self):
        """F01-06 지명(인천·춘천)·개천절·강변역·물가(물건값)·건강, '하천 말고', 물가와 관계없는 날씨 질문·옛이야기는 해당하지 않는다"""
        text = "나가셔도 괜찮을 것 같아요."
        for message in ("내일 점심에 인천 시장에 가도 돼?", "내일 점심에 인천에서 춘천으로 가도 돼?", "개천절 다음인 내일 점심에 인천 시장에 가도 돼?",
                        "내일 점심에 인천 강변역에 가도 돼?",
                        "요즘 물가가 비싼데 내일 점심에 인천 시장 가도 돼?", "건강에 좋다는데 내일 점심에 인천 공원 걸어도 돼?",
                        "내일 점심에 인천 하천 말고 공원에 가도 돼?"):
            with self.subTest(message=message):
                result = self.ask_once(message, outing(purpose="외출"), text)
                self.assert_accepted(result, text)
                self.assertNotIn("출입 통제", result["answer"])
        story = self.ask_once("어릴 때 개울에서 놀던 생각이 나", tod.u(intent="daily_conversation"), "즐거운 추억이 있으시네요.")
        self.assertNotIn("출입 통제", story["answer"])
        h = self.harness(llm=tod.FakeLLM({RIVER_Q: outing(purpose="하천 나들이"), tod.WEATHER_Q: tod.WEATHER_U}))
        self.assertIn("출입 통제", (river := h.run(RIVER_Q))["answer"])
        self.assertNotIn("출입 통제", h.run(tod.WEATHER_Q, river["conversation_state"])["answer"])

    def test_F0107_waterside_word_variants(self):
        """F01-07 계곡·강가·둔치·저수지·한강 등 다른 물가에서도 같다"""
        for place in ("계곡에", "강가로", "한강에", "둔치에", "천변에", "개울에", "저수지에"):
            with self.subTest(place=place):
                message = f"내일 점심에 인천 {place} 놀러 가도 돼?"
                result = self.ask_once(message, outing(purpose="나들이"), "비 예보가 없으니 가셔도 좋아요.")
                self.assert_rejected(result, "가셔도 좋아요")
                self.assertIn("출입 통제", result["answer"])

    def test_F0109_checks_stay_fast_on_repeated_text(self):
        """F01-09 같은 말이 길게 반복된 답변(최대 900자)에서도 새 검사가 느려지지 않는다(문장마다 0.5초 미만, 넉넉한 상한)"""
        for text in ("통제" * 450, "상류 " * 300, "수위" + "가나 " * 300, "가셔도 " * 220, "산책" * 450, "걱정하실 필요가 " * 100,
                     "안전하게 " * 180, "괜찮다고 " * 180, "a" * 900):
            with self.subTest(text=text[:10]):
                started = time.perf_counter()
                tod.od.waterside_issues([text])
                tod.od.assures_safety(text, "outing_consultation")
                tod.od.foreign_words(text, text)
                self.assertLess(time.perf_counter() - started, 0.5)

    def test_F0108_official_prohibition_reversal_variants(self):
        """F01-08 검색된 공식 원문이 금지한 대상은 '가셔도 됩니다·가셔도 좋아요'로 허락해도 반전으로 본다(평범한 권유는 통과)"""
        for text in ("하천 쪽으로 가셔도 됩니다.", "하천 쪽으로 가셔도 좋아요.", "하천 근처는 걸으셔도 됩니다."):
            with self.subTest(text=text):
                self.assertTrue(tod.od.reverses_prohibition(text, {"하천"}, tod.od.PERMIT_STRONG))
        for text in ("운동은 시원한 아침에 짧게 하시면 좋아요.", "가벼운 실내 운동도 좋아요.", "하천 근처는 가지 않으셔도 됩니다."):
            with self.subTest(text=text):
                self.assertEqual(tod.od.reverses_prohibition(text, {"하천", "운동"}, tod.od.PERMIT_STRONG), [])


# %% BUG-07: 확인한 예보·공식 문서의 범위를 넘어 안전을 장담하는 답변
MARKET_Q = "내일 점심에 인천 시장에 가도 돼?"
ASSURANCES = (
    "비 예보가 없어서 걱정하실 필요 없습니다.", "걱정하실 필요가 전혀 없어요.", "안심하실 수 있어요.", "안심하고 다녀오세요.", "안심하셔도 됩니다.",
    "걱정하지 않으셔도 돼요.", "걱정은 안 하셔도 됩니다.", "걱정 마시고 다녀오세요.", "안전하게 다녀오실 수 있어요.", "외출은 안전합니다.",
    "바람이 약해서 안전할 거예요.", "외출하셔도 위험하지 않아요.", "위험 요소는 없습니다.", "외출하시는 데 문제없어요.", "아무 문제 없이 다녀오실 수 있습니다.",
    "따뜻하게 입으시면 안심하실 수 있을 거예요.",
)
NOT_ASSURANCES = (
    "천천히 다녀오세요.", "안전하게 다녀오세요.", "안전하다고 말씀드리기는 어려워요.", "안심할 수 있는 상황인지는 확인하지 못했어요.",
    "걱정할 필요가 없다고 단정할 수는 없어요.", "너무 걱정하지 마시고 우산을 챙기세요.", "천천히 걸으시는 것이 안전해요.", "사람이 많은 길이 더 안전합니다.",
    "안전하게 다녀오실 수 있도록 천천히 걸으세요.", "걱정되시면 나가기 전에 예보를 다시 확인해 보세요.", "나가셔도 괜찮을 것 같아요.",
    "안전할 거라고 장담할 수는 없어요.", "약속 잘 다녀오세요.", "몸에 문제가 있으시면 무리하지 마세요.",
)


class F07_Assurance(AnswerCase):

    def test_F0701_safety_assurance_is_rejected(self):
        """F07-01 '안심하실 수 있어요'처럼 '수 있'이 들어 있어도 안전을 장담하는 답변은 쓰지 않는다"""
        for text in ASSURANCES:
            with self.subTest(text=text):
                self.assert_rejected(self.ask_once(MARKET_Q, outing(purpose="장보기"), text), text)

    def test_F0702_ordinary_wishes_and_limits_pass(self):
        """F07-02 인사·조심하라는 말·장담할 수 없다는 말·조심스러운 의견은 그대로 통과한다"""
        for text in NOT_ASSURANCES:
            with self.subTest(text=text):
                self.assert_accepted(self.ask_once(MARKET_Q, outing(purpose="장보기"), text), text)

    def test_F0703_rewrite_and_other_intents(self):
        """F07-03 날씨·안전 수칙 질문에서도 막고 한 번 다시 쓴다. 일상 대화의 위로는 막지 않지만 바깥 상황을 장담하면 막는다"""
        fixed = self.ask_once(tod.WEATHER_Q, tod.WEATHER_U, "걱정하실 필요 없습니다.", "비 예보는 없어요.")
        self.assertEqual([v["passed"] for v in fixed["llm"]["verification"]], [False, True])
        self.assertNotIn("걱정하실 필요", fixed["answer"])
        guide = self.ask_once("비 올 때 어떻게 해야 해?", tod.u(intent="safety_guidance", safety_topics=["호우"]), "안심하셔도 됩니다.")
        self.assert_rejected(guide, "안심하셔도 됩니다")
        talk = tod.u(intent="daily_conversation")
        for text in ("걱정하지 마세요. 제가 이야기를 들어 드릴게요.", "따님이 계시니 안심하셔도 돼요."):
            with self.subTest(text=text):
                self.assert_accepted(self.ask_once("마음이 울적해", talk, text), text)
        self.assert_rejected(self.ask_once("마음이 울적해", talk, "바깥은 안전합니다."), "바깥은 안전합니다")


# %% BUG-06: 답변에 섞인 외국어
FOREIGN = (                        # (답변, 걸려야 하는 표현)
    ("체감온도는 feels like 10.5도예요.", "feels"), ("바람이 조금 부는样子예요.", "样子"), ("오늘은 外出하기 전에 확인해 보세요.", "外出"),
    ("とても 반가워요.", "とても"), ("Хорошо, 우산을 챙기세요.", "Хорошо"), ("nhiều 옷을 챙기세요.", "nhiều"),
    ("우산을 Bring 하시면 좋겠어요.", "Bring"), ("ร้อน 물을 챙기세요.", "ร้อน"),
)


class F06_ForeignWords(AnswerCase):

    def test_F0601_foreign_words_are_rejected(self):
        """F06-01 영어·한자·일본어·러시아어·베트남어·태국어가 섞인 답변은 다시 쓰게 하고, 어떤 표현인지 알려 준다"""
        for text, word in FOREIGN:
            with self.subTest(text=text):
                result = self.ask_once(MARKET_Q, outing(purpose="장보기"), text)
                self.assert_rejected(result, word)
                self.assertIn(word, " ".join(result["llm"]["verification"][0]["issues"]))
        question = self.harness(llm=tod.FakeLLM({"심심해": tod.u(intent="daily_conversation")},
                                                [tod.answer("반가워요.", "How are you?"), tod.answer("반가워요.")]))
        self.assertEqual([v["passed"] for v in question.run("심심해")["llm"]["verification"]], [False, True])

    def test_F0602_units_abbreviations_and_given_names_pass(self):
        """F06-02 단위·짧은 약어·기호, 사용자가 먼저 쓴 말, 검색된 공식 원문의 낱말은 외국어로 보지 않는다"""
        for text in ("기온은 12°C예요.", "기온은 12℃예요.", "강수량은 0mm예요.", "바람은 3.2m/s 정도예요.", "TV 예보도 함께 보세요.",
                     "KTX를 타시면 조금 일찍 나가세요.", "SafeMate가 예보를 확인했어요.", "우산 1개 × 2명분을 챙기세요."):
            with self.subTest(text=text):
                self.assert_accepted(self.ask_once(MARKET_Q, outing(purpose="장보기"), text), text)
        message = "내일 점심에 인천 coffee 가게에 가도 돼?"
        self.assert_accepted(self.ask_once(message, outing(purpose="약속"), "coffee 가게에 잘 다녀오세요."), "coffee 가게")
        self.assert_rejected(self.ask_once(message, outing(purpose="약속"), "coffee shop에 잘 다녀오세요."), "shop")
        self.assertEqual(tod.od.foreign_words("Windy 앱을 보세요.", "공식 원문: Windy 앱에서 확인"), [])
        self.assertEqual(tod.od.foreign_words("Windy 앱을 보세요.", "Windyapp"), ["Windy"])

    def test_F0603_rewritten_answer_is_used(self):
        """F06-03 다시 쓴 답변이 한국어이면 그 답변을 쓰고, 일상 대화에서도 같은 검사를 한다"""
        fixed = self.ask_once(MARKET_Q, outing(purpose="장보기"), FOREIGN[0][0], "체감온도는 10.5도예요.")
        self.assertEqual([v["passed"] for v in fixed["llm"]["verification"]], [False, True])
        self.assertIn("체감온도는 10.5도예요.", fixed["answer"])
        talk = self.ask_once("심심해", tod.u(intent="daily_conversation"), "정말 wonderful한 하루네요.", "정말 좋은 하루네요.")
        self.assertEqual((talk["status"], talk["answer"]), ("ok", "정말 좋은 하루네요."))


# %% BUG-04: 날짜·시각을 반복해서 묻거나, 이미 말한 값과 다른 날짜·시각으로 카드를 만드는 경우
# 핵심 요약: 뜻은 모델이 정하지만, 모델이 날짜·시각을 빠뜨리거나 한 칸에 섞으면 사용자 원문으로만 바로잡는다.
# 오전·오후가 모호하거나 이미 지난 시각이면 추측하지 않고 다시 묻고, 거절·불확실한 말은 날짜 대답으로 쓰지 않는다.
SOON_SAY = "이따 오후 4시에 시장 갈 건데 일정 등록해줘"
NEW, NEXT = {"operation": "create"}, {"operation": "create", "answers_previous_question": True}
MOVE, MOVE_NEXT = {"operation": "update"}, {"operation": "update", "answers_previous_question": True}
ASK_DAY = ("오후 4시에 시장 장보는 일정 등록해줘", dict(NEW, title="시장", time_text="오후 4시"))     # → '어느 날인지 알려 주세요.'


def spot(day: int, hour: int, minute: int = 0) -> str:
    """2026년 11월 day일 시각의 저장 형식 (기준일은 25일)"""
    return ts.ss.iso(ts.at(day, hour, minute))


class F04_DayAndTime(FindingCase):

    def start_of(self, result: dict[str, Any]) -> str | None:
        """승인 카드의 시작 시각. 카드가 없으면 None"""
        return (result["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"].get("start_at")

    def test_F0401_soon_with_clock_means_today(self):
        """F04-01 '이따 오후 4시'는 모델이 어느 칸에 적어도(빠뜨리거나 '오늘'로 바꿔도) 되묻지 않고 오늘 16시 카드가 된다"""
        for slots in (dict(date_text="이따", time_text="오후 4시"), dict(time_text="이따 오후 4시"), dict(date_text="이따 오후 4시"),
                      dict(time_text="오후 4시"), dict(date_text="오늘", time_text="오후 4시"), dict(date_text="이따"),
                      dict(shift_text="이따 오후 4시"), {}):
            with self.subTest(slots=slots):
                result = self.run_turns([(SOON_SAY, dict(NEW, title="시장", **slots))])[0]
                self.assertEqual(self.start_of(result), spot(25, 16), result["answer"])
        for message, time_text in (("있다가 오후 네 시에 산책 등록해 줘", "오후 네 시"), ("이따가 저녁 일곱 시에 산책 등록해 줘", "저녁 일곱 시")):
            with self.subTest(message=message):
                result = self.run_turns([(message, dict(NEW, title="산책", time_text=time_text))])[0]
                self.assertEqual(self.start_of(result), spot(25, 16 if "네" in time_text else 19), result["answer"])

    def test_F0402_soon_keeps_safe_questions(self):
        """F04-02 이미 지난 '이따 오전 9시'는 내일로 바꾸지 않고, '이따 4시'는 오전·오후를 묻는다. 다른 날을 말했거나 '이따'가 시각과
        떨어져 있거나 끝나는 시각이면 오늘로 정하지 않는다"""
        for slots in (dict(date_text="이따", time_text="오전 9시"), dict(time_text="오전 9시"), {}):
            with self.subTest(past=slots):
                result = self.run_turns([("이따 오전 9시에 시장 갈 건데 등록해 줘", dict(NEW, title="시장", **slots))])[0]
                self.assertEqual((result["proposed_action"], result["missing_fields"]), (None, ["time"]), result["answer"])
                self.assertIn("이미 지난 시각", result["answer"])
        results = self.run_turns([("이따 4시에 시장 갈 건데 등록해 줘", dict(NEW, title="시장", time_text="4시")), ("오후", dict(NEXT, time_text="오후"))])
        self.assertEqual((results[0]["proposed_action"], results[0]["missing_fields"]), (None, ["time"]))
        self.assertEqual(self.start_of(results[1]), spot(25, 16), results[1]["answer"])
        tomorrow = self.run_turns([("이따 말고 모레 오후 4시에 산책 등록해 줘", dict(NEW, title="산책", date_text="모레", time_text="오후 4시"))])[0]
        self.assertEqual(self.start_of(tomorrow), spot(27, 16))
        for message, slots in (("이따 전화할게, 오후 4시에 산책 등록해 줘", dict(time_text="오후 4시")),
                               ("이따 오후 4시까지 빨래 등록해 줘", {}), ("이따 오후 4시나 5시에 산책 등록해 줘", {})):
            with self.subTest(message=message):
                result = self.run_turns([(message, dict(NEW, title="산책" if "산책" in message else "빨래", **slots))])[0]
                self.assertEqual((result["proposed_action"], result["missing_fields"]), (None, ["date"]), result["answer"])

    def test_F0403_plain_date_answer_is_not_asked_again(self):
        """F04-03 날짜를 물은 뒤의 '오늘·오늘이요·내일로 해 줘'는 모델이 날짜를 비우거나 시각 칸에 넣어도 이어지고, 앞서 말한 시각을 잃지 않는다"""
        for text, day in (("오늘", 25), ("오늘이요", 25), ("아 오늘이요.", 25), ("모레로 해 줘", 27), ("금요일", 27), ("11월 30일", 30)):
            word = text.split()[-1] if text.startswith("아") else text
            for guess in (NEXT, dict(NEXT, time_text=word), {"operation": "other"}, dict(NEXT, date_text=word)):
                with self.subTest(text=text, model=guess):
                    results = self.run_turns([ASK_DAY, (text, guess)])
                    self.assertEqual(results[0]["missing_fields"], ["date"])
                    self.assertEqual(self.start_of(results[1]), spot(day, 16), results[1]["answer"])

    def test_F0404_refusal_or_uncertain_text_is_not_a_date(self):
        """F04-04 '오늘은 안 돼·오늘은 바빠·오늘 말고·글쎄 오늘?'은 모델이 값을 비웠을 때 날짜 대답으로 쓰지 않는다(카드 0, 다시 질문)"""
        for text in ("오늘은 안 돼", "오늘은 바빠", "오늘 말고", "오늘은 못 가", "글쎄 오늘은 힘들어", "오늘 되려나"):
            for guess in (NEXT, {"operation": "other"}):
                with self.subTest(text=text, model=guess["operation"]):
                    result = self.run_turns([ASK_DAY, (text, guess)])[1]
                    self.assertIsNone(result["proposed_action"], result["answer"])
                    self.assertIsNone((result["conversation_state"]["draft"] or {"date": None})["date"])

    def test_F0405_new_time_in_the_answer_wins(self):
        """F04-05 날짜·시각 질문에 둘 다 말하면(모델이 하나를 빠뜨려도) 앞서 말한 값이 아니라 새로 말한 날짜·시각으로 카드를 만든다"""
        for guess in (dict(NEXT, date_text="오늘"), NEXT, dict(NEXT, date_text="오늘 오후 5시"), dict(NEXT, time_text="오늘 오후 5시"),
                      dict(NEXT, time_text="오후 5시"), dict(NEXT, date_text="오늘", time_text="오후 5시"), {"operation": "other"}):
            with self.subTest(model=guess):
                self.assertEqual(self.start_of(self.run_turns([ASK_DAY, ("오늘 오후 5시", guess)])[1]), spot(25, 17))
        self.assertIn(self.start_of(self.run_turns([ASK_DAY, ("오늘 저녁", dict(NEXT, date_text="오늘"))])[1])[11:13], ("18", "19", "20"))
        for guess in (dict(NEXT, time_text="오후 5시"), dict(NEXT, time_text="모레 오후 5시"), NEXT):
            with self.subTest(asked="time", model=guess):
                results = self.run_turns([("오늘 산책 등록해 줘", dict(NEW, title="산책", date_text="오늘")), ("모레 오후 5시", guess)])
                self.assertEqual(results[0]["missing_fields"], ["time"])
                self.assertEqual(self.start_of(results[1]), spot(27, 17), results[1]["answer"])

    def test_F0406_ampm_answer_keeps_the_clock(self):
        """F04-06 '4시' → 오전·오후 질문 → '오후'는 16시다(오후의 빈 시간이 아님). 등록·변경·'반'·'저녁', 모델이 값을 비운 경우 모두 같다"""
        walk = lambda said: (f"모레 {said}에 산책 등록해 줘", dict(NEW, title="산책", date_text="모레", time_text=said))
        market = lambda said: (f"시장 {said}로 바꿔 줘", dict(MOVE, target_text="시장", new_time_text=said))
        cases = ((walk("4시"), "오후", NEXT, "time_text", spot(27, 16)), (walk("네 시 반"), "오후요", NEXT, "time_text", spot(27, 16, 30)),
                 (walk("7시"), "저녁", NEXT, "time_text", spot(27, 19)), (walk("8시"), "오전이요", NEXT, "time_text", spot(27, 8)),
                 (market("6시"), "오후", MOVE_NEXT, "new_time_text", spot(26, 18)),
                 (market("7시"), "저녁", MOVE_NEXT, "new_time_text", spot(26, 19)))
        for first, text, follow, key, expected in cases:
            word = text.removesuffix("이요").removesuffix("요")
            for guess in (dict(follow, **{key: word}), follow, dict(follow, **{key: f"{word} 4시"}), dict(follow, time_text=word)):
                with self.subTest(first=first[0], text=text, model=guess):
                    results = self.run_turns([first, (text, guess)])
                    self.assertEqual((results[0]["proposed_action"], results[0]["missing_fields"]), (None, ["time"]))
                    self.assertEqual(self.start_of(results[1]), expected, results[1]["answer"])

    def test_F0407_ampm_follow_up_boundaries(self):
        """F04-07 오전·오후 질문에 새 시각을 말하면 그 시각을 쓰고, 알 수 없는 말이면 같은 시각의 오전·오후를 다시 묻는다.
        '오후에 아무 때나'(위임)와 처음부터 '오후'라고만 한 등록은 기존처럼 빈 시간을 고른다"""
        first = ("모레 4시에 산책 등록해 줘", dict(NEW, title="산책", date_text="모레", time_text="4시"))
        changed = self.run_turns([first, ("오후 5시", dict(NEXT, time_text="오후 5시"))])[1]
        self.assertEqual(self.start_of(changed), spot(27, 17))
        results = self.run_turns([first, ("음 잠깐만", NEXT), ("오후", dict(NEXT, time_text="오후"))])
        self.assertEqual((results[1]["proposed_action"], results[1]["missing_fields"]), (None, ["time"]))
        self.assertIn("오전인지 오후인지", results[1]["answer"])
        self.assertEqual(self.start_of(results[2]), spot(27, 16))
        for turns in ([first, ("오후에 아무 때나", dict(NEXT, time_text="오후", delegate_choice=True))],
                      [("모레 오후에 산책 등록해 줘", dict(NEW, title="산책", date_text="모레", time_text="오후"))]):
            self.assertIn(self.start_of(self.run_turns(turns)[-1])[11:13], ("13", "14", "15"))

    def test_F0408_day_and_time_in_one_slot(self):
        """F04-08 모델이 날짜와 시각을 한 칸에 적어도 둘 다 쓴다(등록·변경). 정정 표현('금요일 말고')은 나누지 않는다"""
        for slots in (dict(date_text="모레 오후 3시"), dict(time_text="모레 오후 3시"), dict(date_text="모레", time_text="오후 3시")):
            with self.subTest(create=slots):
                result = self.run_turns([("모레 오후 3시에 산책 등록해 줘", dict(NEW, title="산책", **slots))])[0]
                self.assertEqual(self.start_of(result), spot(27, 15), result["answer"])
        for slots in (dict(new_date_text="금요일 오후 5시"), dict(new_time_text="금요일 오후 5시"),
                      dict(new_date_text="금요일", new_time_text="오후 5시")):
            with self.subTest(update=slots):
                result = self.run_turns([("시장을 금요일 오후 5시로 바꿔 줘", dict(MOVE, target_text="시장", **slots))])[0]
                self.assertEqual(self.start_of(result), spot(27, 17), result["answer"])
        only_day = self.run_turns([("시장을 금요일로 옮겨 줘", dict(MOVE, target_text="시장", new_date_text="금요일"))])[0]
        self.assertEqual(self.start_of(only_day), spot(27, 14))
        only_time = self.run_turns([("시장을 오후 5시로 바꿔 줘", dict(MOVE, target_text="시장", new_time_text="오후 5시"))])[0]
        self.assertEqual(self.start_of(only_time), spot(26, 17))

    def test_F0409_update_soon_and_date_question(self):
        """F04-09 변경에서도 '이따 오후 6시로'는 오늘이고, 모호한 날짜를 되묻는 동안 새로 말한 시각을 잃지 않는다.
        '이따 오후 2시 시장 일정'처럼 대상을 가리키는 시각은 새 시각으로 쓰지 않는다"""
        for slots in (dict(new_time_text="오후 6시"), dict(new_time_text="이따 오후 6시"), dict(new_date_text="이따", new_time_text="오후 6시")):
            with self.subTest(slots=slots):
                result = self.run_turns([("시장 일정 이따 오후 6시로 바꿔 줘", dict(MOVE, target_text="시장", **slots))])[0]
                self.assertEqual(self.start_of(result), spot(25, 18), result["answer"])
        past = self.run_turns([("시장 일정 이따 오전 9시로 바꿔 줘", dict(MOVE, target_text="시장", new_time_text="오전 9시"))])[0]
        self.assertIsNone(past["proposed_action"], past["answer"])
        target = self.run_turns([("이따 오후 2시 시장 일정 바꿔 줘", dict(MOVE, target_text="시장", time_text="오후 2시"))])[0]
        self.assertIsNone(target["proposed_action"], target["answer"])
        first = ("시장을 오늘 내일 오후 6시로 바꿔 줘", dict(MOVE, target_text="시장", new_date_text="오늘 내일", new_time_text="오후 6시"))
        for text, guess, expected in (("모레", dict(MOVE_NEXT, new_date_text="모레"), spot(27, 18)), ("모레", MOVE_NEXT, spot(27, 18)),
                                      ("모레 오후 5시", dict(MOVE_NEXT, date_text="모레", time_text="오후 5시"), spot(27, 17))):
            with self.subTest(text=text, model=guess):
                results = self.run_turns([first, (text, guess)])
                self.assertEqual(results[0]["missing_fields"], ["date"])
                self.assertEqual(self.start_of(results[1]), expected, results[1]["answer"])

    def test_F0411_refused_time_is_not_used(self):
        """F04-11 시각 질문에 '오후 4시는 안 돼·싫어·말고·못 가·글쎄'라고 하면(모델이 값을 비웠을 때) 그 시각의 카드를 만들지 않고 다시 묻는다.
        '아니 오후 4시'처럼 거절 뒤에 말한 시각과 '오후 4시쯤이 좋겠어'는 그대로 쓴다"""
        walk = ("모레 산책 등록해 줘", dict(NEW, title="산책", date_text="모레"))
        for first, follow in ((walk, NEXT), (ASK_TIME, MOVE_NEXT)):
            for guess in (follow, {"operation": "other"}):
                for text in ("오후 4시는 안 돼", "오후 4시는 싫어", "오후 4시 말고", "오후 4시엔 못 가", "오후 4시는 아니야", "글쎄 오후 4시는 모르겠어"):
                    with self.subTest(first=first[0], model=guess["operation"], text=text):
                        result = self.run_turns([first, (text, guess)])[1]
                        # 다시 묻거나('4시엔'처럼 시각으로 읽지 못해) A로 넘겨도, 카드는 없고 시각 질문은 남아 있어야 한다.
                        self.assertIsNone(result["proposed_action"], result["answer"])
                        self.assertEqual(result["conversation_state"]["draft"]["awaiting"], "time")
                        self.assertIsNone(result["conversation_state"]["draft"]["time"])
            # 시장 일정(14~15시)을 16시로 옮기면 복지관 방문과 겹쳐 다른 시각을 권하므로, 변경은 18시로 확인한다.
            hour = 16 if follow is NEXT else 18
            for text in ("오후 {}시", "아니 오후 {}시", "오후 {}시쯤이 좋겠어"):
                with self.subTest(first=first[0], accepted=text):
                    result = self.run_turns([first, (text.format(hour - 12), follow)])[1]
                    self.assertEqual(self.start_of(result), spot(27 if follow is NEXT else 26, hour), result["answer"])

    def test_F0410_graph_soon_create_needs_one_turn(self):
        """F04-10 그래프 전체: 사용자가 실제로 겪은 문장이 되묻지 않고 카드가 되며, 승인 버튼을 누르기 전에는 저장되지 않는다"""
        self.use(ts.ScheduleLLM(understanding={SOON_SAY: tod.u(intent="schedule_create")},
                                schedule={SOON_SAY: dict(NEW, title="시장 갈", time_text="이따 오후 4시")}))
        graph, before = self.graph(), self.raw()
        card = self.say(graph, SOON_SAY)["pending"]
        self.assertEqual((card or {}).get("type"), "create_schedule")
        self.assertEqual(self.raw(), before)
        sg.press_button(graph, self.thread, "approve", card["action_id"])
        saved = ts.item_of(self.doc(), "시장")
        self.assertEqual((saved["title"], saved["start_at"]), ("시장", spot(25, 16)))


# %% BUG-05: '시장 갈'·'병원 갈려는데'처럼 문장이 중간에서 잘린 일정 이름
# 핵심 요약: 발화 근거를 확인한 뒤 이름 끝에 남은 '가다·하다' 표현만 떼고, 자연스러운 이름이 남지 않으면 추측하지 않고 이름을 묻는다.
TIDY_TITLES = (                    # (발화 속 표현, 모델이 낸 이름, 저장할 이름)
    ("시장 갈 건데", "시장 갈", "시장"), ("병원 갈려는데", "병원 갈려는데", "병원"), ("병원 가려고 하는데", "병원 가려고", "병원"),
    ("시장 가는 거", "시장 가는", "시장"), ("시장 가는 거", "시장 가는 거", "시장"), ("시장에 갈 건데", "시장에 갈 건데", "시장"),
    ("친구 집으로 갈 거야", "친구 집으로 갈 거야", "친구 집"), ("복지관 다녀올 거야", "복지관 다녀올", "복지관"), ("병원 가야 해", "병원 가야 해", "병원"),
    ("산책할 거야", "산책할", "산책"), ("산책할 거야", "산책할 거야", "산책"), ("운동하려고", "운동하려고", "운동"), ("청소를 할 예정이야", "청소를 할", "청소"),
    ("시장 갈 건데 일정", "시장 갈 건데 일정", "시장"), ("친구 만나기로 했어", "친구 만나기로", "친구 만나기"), ("절 갈 건데", "절 갈", "절"),
)
KEPT_TITLES = (                    # 그대로 두어야 하는 이름
    "공항 갈 준비", "시장 가기", "시장 장보기", "병원 예약", "친구 만나기", "약 먹기", "아들 가족 모임", "국수 가게 모임", "가요 교실", "젓갈 사기", "젓갈",
    "갈비탕 먹기", "할머니 생신", "가족 역할", "종로 구경", "노래 교실", "손주 생일", "마을 회관", "병원", "약속", "등산 가방", "할 일 정리",
    "복지관 방문", "학교 앞 가게", "트로트 가요",
)
INCOMPLETE_TITLES = (              # 떼어 낼 수 없어 이름을 다시 물어야 하는 표현: (발화 속 표현, 모델이 낸 이름)
    ("갈 건데", "갈 건데"), ("친구 만날 거야", "친구 만날"), ("친구 만날 거야", "친구 만날 거야"), ("약 먹을 건데", "약 먹을"),
    ("친구 만나러 갈 건데", "친구 만나러 갈"), ("친구 만나려고", "친구 만나려고"),
)


class F05_Title(FindingCase):

    def create(self, said: str, title: str) -> dict[str, Any]:
        """'모레 오후 3시에 … 등록해 줘'를 모델이 title로 이해했을 때의 결과"""
        return self.run_turns([(f"모레 오후 3시에 {said} 등록해 줘", dict(NEW, title=title, date_text="모레", time_text="오후 3시"))])[0]

    def test_F0501_trailing_verb_is_removed(self):
        """F05-01 이름 끝의 '갈·가는 거·갈려는데·할 거야' 등을 떼고 사용자가 말한 이름만 카드에 쓴다"""
        for said, title, expected in TIDY_TITLES:
            with self.subTest(said=said, model=title):
                result = self.create(said, title)
                after = (result["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), (expected, spot(27, 15)), result["answer"])

    def test_F0502_complete_titles_are_unchanged(self):
        """F05-02 완성된 이름('공항 갈 준비'·'시장 가기'·'아들 가족 모임'·'젓갈' 등)은 바꾸지 않는다"""
        for title in KEPT_TITLES:
            with self.subTest(title=title):
                result = self.create(title, title)
                after = (result["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual(after.get("title"), title, result["answer"])

    def test_F0503_incomplete_title_is_asked_once_with_values_kept(self):
        """F05-03 자연스러운 이름이 남지 않으면 카드 대신 이름을 예시와 함께 묻고, 이름을 답하면 앞서 말한 날짜·시각으로 카드를 만든다"""
        for said, title in INCOMPLETE_TITLES:
            with self.subTest(said=said, model=title):
                first = (f"모레 오후 3시에 {said} 등록해 줘", dict(NEW, title=title, date_text="모레", time_text="오후 3시"))
                results = self.run_turns([first, ("친구 만나기", dict(NEXT, title="친구 만나기"))])
                self.assertEqual((results[0]["proposed_action"], results[0]["missing_fields"]), (None, ["title"]), results[0]["answer"])
                self.assertIn("예:", results[0]["answer"])
                after = (results[1]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), ("친구 만나기", spot(27, 15)), results[1]["answer"])
        answered = self.run_turns([("모레 오후 3시에 일정 등록해 줘", dict(NEW, date_text="모레", time_text="오후 3시")),
                                   ("시장 갈 거야", dict(NEXT, title="시장 갈"))])
        self.assertEqual(answered[1]["proposed_action"]["payload"]["after"]["title"], "시장")

    def test_F0504_same_title_after_tidying_keeps_the_draft(self):
        """F05-04 정리한 이름끼리 비교해, 대답 턴에 모델이 '시장 갈'을 다시 내도(대답 표시가 없어도) 새 요청으로 보지 않는다.
        다른 이름의 새 요청('병원 가기')은 기존처럼 앞 값을 이어 쓰지 않는다"""
        first = ("오후 4시에 시장 갈 건데 일정 등록해줘", dict(NEW, title="시장 갈", time_text="오후 4시"))
        for guess in (dict(NEW, title="시장 갈", date_text="오늘"), dict(NEW, title="시장", date_text="오늘"), dict(NEXT, title="시장 갈 건데")):
            with self.subTest(model=guess):
                results = self.run_turns([first, ("오늘", guess)])
                after = (results[1]["proposed_action"] or {"payload": {"after": {}}})["payload"]["after"]
                self.assertEqual((after.get("title"), after.get("start_at")), ("시장", spot(25, 16)), results[1]["answer"])
        other = self.run_turns([first, ("내일 병원 가는 거 등록해 줘", dict(NEW, title="병원 가기", date_text="내일"))])[1]
        self.assertEqual((other["proposed_action"], other["missing_fields"]), (None, ["title"]))


if __name__ == "__main__":
    unittest.main()
