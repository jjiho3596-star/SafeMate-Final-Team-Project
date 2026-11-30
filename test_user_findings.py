"""SafeMate 사용자 실사용 테스트 결함 회귀 테스트 (.venv-xpu 에서 실행, GPU·Ollama·네트워크 불필요)

핵심 요약
- 7-6 이후 사용자가 실제로 써 보며 찾은 결함(BUG-번호)을 다시 일어나지 않게 확인한다.
- 가짜 LLM이 '잘못 분류한 결과'를 내도 Python 규칙이 카드·초안을 만들지 않는지 본다. 실제 Qwen의 분류 정확도를 재는 시험이 아니다.
- 실제 일정 저장소·일정 상담 함수·그래프를 쓰고, 저장은 테스트마다 새 임시 폴더에만 한다.
- 막아야 할 말과 계속 되어야 할 말을 함께 시험한다(특정 문장만 막거나 정상 요청까지 막는 일 방지).
실행: .venv-xpu\\Scripts\\python.exe test_user_findings.py -v
"""

# %% 공통 라이브러리와 테스트 도우미
from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
