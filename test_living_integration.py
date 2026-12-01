r"""SafeMate 6단계 B기능·생활지원 RAG·A·B·일정 통합 테스트

층 구성
- B층 (항상 실행, CPU, 가짜 LLM): B 보완 P1~P8. 물품·수량 근거, 철회·화제 전환, 지역, 답변 근거, Ollama 오류·옵션, 기록 경로
- R층 (항상 실행): 실제 PDF 4개의 본문 추출·출처 정보·정리·청킹 (임베딩 없음)
- V층 (--device 를 줄 때만): 실제 MiniLM·Chroma 색인 생성·재사용·재생성·장치 일치·대표 질의 검색
- G층 (항상 실행): 공통 그래프 + 실제 B 함수 + 실제 실행 함수(임시 기록) + 임시 일정 저장소, A·일정은 가짜 LLM
- L층 (--live-ollama 를 줄 때만): 실제 qwen2.5:3b·실제 B 색인, 계획 10.3의 BL1~BL8 35회차

실행 예시 (.venv-xpu)
    python test_living_integration.py                       # B·R·G층
    python test_living_integration.py --device auto         # + V층
    python test_living_integration.py --device auto --live-ollama -v L_BLive   # + 실제 Qwen 35회차
"""

# %% 공통 라이브러리와 실행 옵션
from __future__ import annotations

import copy
import io
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError, URLError

import b_living
import living_rag as lr
import safemate_app
import safemate_graph as sg
import schedule_service as sv
import schedule_store as ss
import test_outing_decision as tod
import test_safemate_graph as tsg
import test_schedule as ts
from test_b_living import check_living_result

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / ".safemate" / "test_logs"
KST = timezone(timedelta(hours=9))


@dataclass
class Options:
    device: str | None = None
    live_ollama: bool = False
    rerun_reason: str | None = None


OPTIONS = Options()


# %% 가짜 근거·색인·LLM
# 핵심 요약: 실제 자료 문장을 줄여 쓴 근거 조각과, b_living이 부르는 similarity_search 모양의 가짜 색인.
EV_MOHW = {"content": "이동활동지원 외출동행\n가사활동지원 식사관리, 청소관리", "title": "노인맞춤돌봄서비스",
           "publisher": "보건복지부", "url": "https://www.mohw.go.kr/menu.es?mid=a10712010400", "pdf_page": 2, "region": "전국"}
EV_FOOD = {"content": "1. 지원 내용\n푸드뱅크·푸드마켓은 기부받은 식품과 생활용품 등을 경제적 어려움이 있는 개인에게 우선 제공합니다.",
           "title": "전국푸드뱅크 이용 안내", "publisher": "전국푸드뱅크", "url": "https://foodbank1377.org/guide/useInfo.do",
           "pdf_page": 1, "region": "전국"}
EV_129 = {"content": "1. 전화 상담 방법\n국내에서는 지역번호 없이 129로 전화하면 무료로 보건복지 상담을 받을 수 있습니다.",
          "title": "보건복지상담센터 129 이용 안내", "publisher": "보건복지부 보건복지상담센터",
          "url": "https://www.129.go.kr/counsel/counsel01.do", "pdf_page": 1, "region": "전국"}
EV_INCHEON = {"content": "경로식당 무료급식\n식사를 거를 우려가 있는 만60세 이상 노인\n재가노인 식사배달\n"
                         "거동이 불편하여 경로식당을 이용하지 못하는 노인들에게 식사배달을 함으로써 기본적 생계유지\n지원기준 : 1인 1식 4,000원",
              "title": "노인무료급식(경로식당 무료급식·재가노인 식사배달)", "publisher": "인천광역시",
              "url": "https://www.incheon.go.kr/welfare/WE010309", "pdf_page": 1, "region": "인천"}


class FakeIndex:
    """{content, metadata} 목록을 돌려주는 색인. 받은 질의와 k를 기록한다."""

    def __init__(self, evidence, error=None):
        self.evidence, self.error, self.queries = evidence, error, []
        self.device = {"requested": "xpu", "embedding": "xpu:0"}

    def similarity_search(self, query, k=4):
        self.queries.append((query, k))
        if self.error:
            raise self.error
        return [{"content": e["content"], "metadata": {key: v for key, v in e.items() if key != "content"}}
                for e in self.evidence][:k]


def model(**over):
    """B 모델 출력 JSON (스키마와 같은 키)"""
    out = {"intent": "living_support", "category": "other", "items": [], "remove_items": [], "urgency": "normal",
           "answer": "공식 자료를 참고해 안내해 드릴게요."}
    out.update(over)
    return out


def item(name, quantity, unit=""):
    return {"name": name, "quantity": quantity, "unit": unit}


class FakeB:
    """_ollama_chat 대체. outputs: 발화별 출력(dict 또는 [턴별 출력]) 또는 순서 목록. 받은 프롬프트를 기록한다."""

    def __init__(self, outputs=None, default=None):
        self.outputs = outputs if outputs is not None else {}
        self.default = default or model()
        self.prompts = []

    def __call__(self, system_prompt, user_prompt):
        payload = json.loads(user_prompt)
        self.prompts.append(payload)
        if isinstance(self.outputs, list):
            out = self.outputs.pop(0) if self.outputs else self.default
        else:
            out = self.outputs.get(payload["user_message"].split("\n")[0], self.default)
            if isinstance(out, list):
                out = out.pop(0) if len(out) > 1 else out[0]
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


class BCase(unittest.TestCase):
    """B 함수를 가짜 LLM으로 실행하고, 모든 결과에 팀원 계약 검사(check_living_result)를 적용한다."""

    def setUp(self):
        self.index = FakeIndex([EV_MOHW, EV_FOOD])

    def run_b(self, outputs, message, state=None, index=None, context=None, fake=None):
        fake = fake or FakeB(outputs)
        self.fake = fake
        request = {"user_message": message, "context": context}
        with mock.patch.object(b_living, "_ollama_chat", fake):
            result = b_living.run_living_support(request, index=index or self.index, conversation_state=state)
        check_living_result(result)
        return result


# %% B층 1. 물품·수량 근거 (P1·P2)
class B_ItemGrounding(BCase):
    def test_B01_invented_quantity_is_asked_not_carded(self):
        """B01 P1: '우유가 필요해'에 모델이 수량 7을 지어내도 카드를 만들지 않고 수량을 묻는다."""
        result = self.run_b({"우유가 필요해": model(intent="request_caregiver_help", category="groceries",
                                                 items=[item("우유", 7, "개")])}, "우유가 필요해")
        self.assertEqual((result["status"], result["missing_fields"]), ("needs_input", ["quantity"]))
        self.assertIsNone(result["proposed_action"])
        self.assertEqual(result["conversation_state"]["pending_items"], [item("우유", None, "")])

    def test_B02_spoken_quantities_and_units_make_card(self):
        """B02 발화의 수량·단위가 모델 값과 같으면 그대로 카드에 들어간다."""
        message = "우유 두 개랑 계란 한 판 필요해"
        result = self.run_b({message: model(intent="request_caregiver_help", category="groceries",
                                            items=[item("우유", 2, "개"), item("계란", 1, "판")])}, message)
        payload = result["proposed_action"]["payload"]
        self.assertEqual(payload["items"], [item("우유", 2, "개"), item("계란", 1, "판")])
        self.assertIn("우유 2개, 계란 1판", payload["message"])

    def test_B03_swapped_quantities_are_not_trusted(self):
        """B03 모델이 수량을 바꿔 붙이면(우유 1, 계란 2) 두 물품 모두 다시 묻는다."""
        message = "우유 두 개랑 계란 한 판 필요해"
        result = self.run_b({message: model(intent="request_caregiver_help", category="groceries",
                                            items=[item("우유", 1, "개"), item("계란", 2, "판")])}, message)
        self.assertEqual(result["status"], "needs_input")
        self.assertEqual([i["quantity"] for i in result["conversation_state"]["pending_items"]], [None, None])

    def test_B04_invented_unit_is_replaced_by_spoken_unit(self):
        """B04 모델이 단위를 지어내면 발화의 단위를 쓰고, 발화에 단위가 없으면 비운다."""
        out = model(intent="request_caregiver_help", category="groceries", items=[item("우유", 2, "팩")])
        with_unit = self.run_b({"우유 두 개 사다 줘": out}, "우유 두 개 사다 줘")
        self.assertEqual(with_unit["proposed_action"]["payload"]["items"], [item("우유", 2, "개")])
        without = self.run_b({"우유 2 사다 줘": out}, "우유 2 사다 줘")
        self.assertEqual(without["proposed_action"]["payload"]["items"], [item("우유", 2, "")])

    def test_B05_handoff_context_is_not_item_evidence(self):
        """B05 P2: A가 넘긴 user_goal(A 모델 문장)에만 있는 물품은 근거로 인정하지 않는다."""
        result = self.run_b({"장보기가 힘들어": model(intent="request_caregiver_help", category="groceries",
                                                  items=[item("우유", 2, "개")])}, "장보기가 힘들어",
                            context={"source": "outing_decision", "user_goal": "우유 두 개 구매 도움"})
        self.assertEqual((result["status"], result["detail_code"]), ("llm_invalid_output", "understanding"))
        self.assertIsNone(result["proposed_action"])
        # 검색어에는 context를 써도 된다.
        self.assertIn("우유 두 개 구매 도움", self.index.queries[0][0])

    def test_B34_unspoken_items_without_quantity_are_asked(self):
        """B34 (8단계 실측) 물품을 말하지 않은 도움 요청에 모델이 이름만 채운 물품(수량 0)을 내면, 카드 없이 물품을 묻는다.
        다음 턴에는 사용자가 말한 물품만 카드에 담는다. (수정 전: llm_invalid_output)"""
        names = ["일반 음식", "과일", "채소", "육류", "해산물", "유제품", "과자"] + ["주스"] * 13
        raw = model(intent="request_caregiver_help", category="daily_necessities", items=[item(n, 0, "개") for n in names])
        for message in ("장보기가 힘들어요. 보호자에게 도움을 요청하고 싶어요.", "딸한테 뭐 좀 사다 달라고 부탁하고 싶어"):
            with self.subTest(message=message):
                asked = self.run_b({message: raw}, message)
                self.assertEqual((asked["status"], asked["detail_code"]), ("needs_input", "missing_items"))
                self.assertIsNone(asked["proposed_action"])
                self.assertEqual(asked["conversation_state"]["pending_items"], [])
                self.assertIn({"tool": "item_check", "status": "unspoken_items_ignored", "count": 20}, asked["tool_trace"])
                reply = "우유 1개와 계란 1판이요"
                card = self.run_b({reply: model(intent="request_caregiver_help", category="groceries",
                                                items=[item("우유", 1, "개"), item("계란", 1, "판")])},
                                  reply, state=asked["conversation_state"])
                self.assertEqual(card["proposed_action"]["payload"]["items"], [item("우유", 1, "개"), item("계란", 1, "판")])
        # 모델이 처음부터 물품을 비워 두면 무시한 물품이 없으므로 처리 기록도 남기지 않는다.
        empty = self.run_b({}, "보호자에게 도움을 요청하고 싶어요", fake=FakeB(default=model(intent="request_caregiver_help")))
        self.assertEqual(empty["detail_code"], "missing_items")
        self.assertNotIn("item_check", [event["tool"] for event in empty["tool_trace"]])

    def test_B35_other_unspoken_items_stay_errors(self):
        """B35 말한 물품·수량이 섞였거나 진행 중인 물품이 있으면 빈 목록으로 보지 않고 기존처럼 오류로 끝낸다.
        (말한 물품이 빠진 카드를 막는다. 모델이 도움 요청으로 보지 않은 말도 도움 요청으로 바꾸지 않는다)"""
        ask = "보호자에게 도움을 요청하고 싶어요"
        pending = {"turn": 1, "pending_category": "groceries", "pending_items": [item("우유", None, "")]}
        juice = item("주스", 0, "개")
        cases = (
            ("말한 물품과 섞임", "우유가 필요하다고 보호자에게 부탁해 줘", [item("우유", 0, "개"), juice], None, "request_caregiver_help"),
            ("모델 수량 있음", ask, [item("주스", 2, "개")], None, "request_caregiver_help"),
            ("일부만 모델 수량 있음", ask, [juice, item("과자", 1, "개")], None, "request_caregiver_help"),
            ("사용자가 수량을 말함", "달걀 두 개 사다 달라고 부탁해 줘", [item("계란", 0, "개")], None, "request_caregiver_help"),
            ("진행 중인 물품 있음", "그것도 같이 부탁해 줘", [juice], pending, "request_caregiver_help"),
            ("화제 전환으로 분류", ask, [juice], None, "out_of_scope"),
            ("철회로 분류", ask, [juice], None, "withdraw"),
            ("21개", ask, [juice] * 21, None, "request_caregiver_help"),
        )
        for name, message, items, state, intent in cases:
            with self.subTest(name=name):
                result = self.run_b({message: model(intent=intent, category="groceries", items=items)}, message, state=state)
                self.assertEqual((result["status"], result["detail_code"]), ("llm_invalid_output", "understanding"))
                self.assertIsNone(result["proposed_action"])
                self.assertEqual(result["conversation_state"]["pending_items"], state["pending_items"] if state else [])
                self.assertNotIn("item_check", [event["tool"] for event in result["tool_trace"]])

    def test_B38_spoken_bag_and_bundle_units_stay_in_card(self):
        """B38 (8단계 실측) '쌀 1포대'의 포대처럼 말한 단위가 카드의 물품과 전달 문장에 남는다. (수정 전: '쌀 1')
        한 글자 단위는 '한 매장'처럼 다른 낱말을 수량으로 읽을 수 있어 추가하지 않는다."""
        for text, name, quantity, unit in (("쌀 1포대를", "쌀", 1, "포대"), ("감자 두 자루를", "감자", 2, "자루"),
                                           ("대파 3다발을", "대파", 3, "다발"), ("바나나 한 송이를", "바나나", 1, "송이")):
            with self.subTest(unit=unit):
                message = f"보호자에게 {text} 사다 달라고 부탁해 줘"
                result = self.run_b({message: model(intent="request_caregiver_help", category="groceries",
                                                    items=[item(name, quantity, unit)])}, message)
                payload = result["proposed_action"]["payload"]
                self.assertEqual(payload["items"], [item(name, quantity, unit)])
                self.assertIn(f"{name} {quantity}{unit}", payload["message"])
        self.assertEqual([(q["value"], q["unit"]) for q in b_living._quantities("한 매장에서 우유 2개 사다 줘")], [(2, "개")])

    def test_B06_confirmed_items_are_kept_across_turns(self):
        """B06 이전 턴에 확인한 수량은 다음 턴에 모델이 바꿔 말해도 유지된다."""
        first = self.run_b({"우유 두 개랑 계란 필요해": model(intent="request_caregiver_help", category="groceries",
                                                       items=[item("우유", 2, "개"), item("계란", 0, "")])},
                           "우유 두 개랑 계란 필요해")
        self.assertEqual(first["missing_fields"], ["quantity"])
        self.assertIn("계란", first["answer"])
        second = self.run_b({"계란 한 판": model(intent="request_caregiver_help", category="groceries",
                                              items=[item("계란", 1, "판"), item("우유", 5, "개")])},
                            "계란 한 판", state=first["conversation_state"])
        self.assertEqual(second["proposed_action"]["payload"]["items"], [item("우유", 2, "개"), item("계란", 1, "판")])

    def test_B07_user_correction_updates_quantity(self):
        """B07 사용자가 수량을 고치면 최신 값을 쓴다."""
        first = self.run_b({"우유 두 개랑 계란 필요해": model(intent="request_caregiver_help", category="groceries",
                                                       items=[item("우유", 2, "개"), item("계란", 0, "")])},
                           "우유 두 개랑 계란 필요해")
        second = self.run_b({"우유는 세 개로 하고 계란 한 판": model(intent="request_caregiver_help", category="groceries",
                                                            items=[item("우유", 3, "개"), item("계란", 1, "판")])},
                            "우유는 세 개로 하고 계란 한 판", state=first["conversation_state"])
        self.assertEqual(second["proposed_action"]["payload"]["items"], [item("우유", 3, "개"), item("계란", 1, "판")])

    def test_B08_removal_needs_name_and_removal_words(self):
        """B08 '계란은 빼고'처럼 이름과 빼는 말이 있을 때만 물품을 지운다."""
        first = self.run_b({"우유랑 계란 필요해": model(intent="request_caregiver_help", category="groceries",
                                                  items=[item("우유", 0, ""), item("계란", 0, "")])}, "우유랑 계란 필요해")
        second = self.run_b({"계란은 빼고 우유 두 개만": model(intent="request_caregiver_help", category="groceries",
                                                       items=[item("우유", 2, "개")], remove_items=["계란"])},
                            "계란은 빼고 우유 두 개만", state=first["conversation_state"])
        self.assertEqual(second["proposed_action"]["payload"]["items"], [item("우유", 2, "개")])
        # 발화에 빼는 말이 없으면 모델이 remove_items를 내도 지우지 않는다.
        third = self.run_b({"우유 두 개": model(intent="request_caregiver_help", category="groceries",
                                             items=[item("우유", 2, "개")], remove_items=["계란"])},
                           "우유 두 개", state=first["conversation_state"])
        self.assertEqual(third["missing_fields"], ["quantity"])

    def test_B09_quantity_reader(self):
        """B09 수량 읽기: 숫자·고유어 수사·단위. '한 번'·'세요'·'네, 맞아요'는 수량이 아니다."""
        values = lambda text: [(q["value"], q["unit"]) for q in b_living._quantities(text)]
        self.assertEqual(values("두 개"), [(2, "개")])
        self.assertEqual(values("열두 개랑 스무 개"), [(12, "개"), (20, "개")])
        self.assertEqual(values("3병"), [(3, "병")])
        self.assertEqual(values("둘이요"), [(2, "")])
        self.assertEqual(values("한 번 해 보세요"), [])
        self.assertEqual(values("네, 맞아요"), [])


# %% B층 2. 철회·화제 전환 (P3)
class B_Withdraw(BCase):
    def pending(self):
        return self.run_b({"우유랑 계란 필요해": model(intent="request_caregiver_help", category="groceries",
                                                 items=[item("우유", 0, ""), item("계란", 0, "")])},
                          "우유랑 계란 필요해")["conversation_state"]

    def test_B10_withdrawal_ends_without_llm(self):
        """B10 P3: 추가 질문 중 '아니 됐어, 안 할래'는 LLM 없이 요청을 끝내고 상태를 비운다. (수정 전: 계속 물품을 물음)"""
        state = self.pending()
        fake = FakeB()
        fake.__call__ = None
        with mock.patch.object(b_living, "_ollama_chat", side_effect=AssertionError("LLM을 부르면 안 됨")):
            result = b_living.run_living_support("아니 됐어, 그냥 안 할래", index=self.index, conversation_state=state)
        check_living_result(result)
        self.assertEqual((result["status"], result["route"], result["decision"]["type"]), ("ok", "living_support", "withdrawn"))
        self.assertIsNone(result["proposed_action"])
        self.assertEqual(result["conversation_state"]["pending_items"], [])
        self.assertIsNone(result["conversation_state"]["pending_category"])

    def test_B11_removal_sentence_is_not_withdrawal(self):
        """B11 '우유는 필요 없고 계란 두 판'은 철회가 아니라 우유 삭제 + 계란 수량이다."""
        result = self.run_b({"우유는 필요 없고 계란 두 판": model(intent="request_caregiver_help", category="groceries",
                                                          items=[item("계란", 2, "판")], remove_items=["우유"])},
                            "우유는 필요 없고 계란 두 판", state=self.pending())
        self.assertEqual(result["proposed_action"]["payload"]["items"], [item("계란", 2, "판")])

    def test_B12_model_withdraw_and_out_of_scope(self):
        """B12 Python 표현에 없는 철회는 모델 withdraw로, 날씨 같은 다른 화제는 out_of_scope로 끝낸다."""
        withdrawn = self.run_b({"이제 안 사도 될 것 같아": model(intent="withdraw")}, "이제 안 사도 될 것 같아",
                               state=self.pending())
        self.assertEqual(withdrawn["decision"]["type"], "withdrawn")
        self.assertEqual(withdrawn["answer"], b_living.WITHDRAWN_ANSWER)
        other = self.run_b({"내일 날씨 어때?": model(intent="out_of_scope")}, "내일 날씨 어때?", state=self.pending())
        self.assertEqual((other["decision"]["type"], other["answer"]), ("out_of_scope", b_living.OUT_OF_SCOPE_ANSWER))
        self.assertEqual(other["conversation_state"]["pending_items"], [])


# %% B층 3. 답변 근거 (P5·P6): 사실은 RAG 출처로만 확인한다.
class B_AnswerGrounding(BCase):
    def test_B13_grounded_number_passes(self):
        """B13 P6: 근거에 있는 '129로 전화'는 통과한다. (수정 전: 주소 숫자 규칙 '면 1'로 llm_invalid_output)"""
        result = self.run_b({"복지 상담은 어디에 물어봐?": model(answer="도움이 필요하시면 129로 전화해 보세요.")},
                            "복지 상담은 어디에 물어봐?", index=FakeIndex([EV_129]))
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["answer"].startswith("도움이 필요하시면 129로 전화해 보세요."))
        self.assertIn(b_living.DISCLAIMER, result["answer"])
        self.assertEqual(b_living._answer_problems("도움이 필요하시면 129로 전화해 보세요.", [EV_129]), [])

    def test_B14_ungrounded_phone_and_term_fall_back_to_source(self):
        """B14 근거에 없는 전화번호·제도 이름이면 출처 기반 대체 답변을 쓴다."""
        result = self.run_b({"먹을 게 없어": model(answer="1577-1234로 전화하시면 기초연금을 받을 수 있어요.")},
                            "먹을 게 없어", index=FakeIndex([EV_FOOD]))
        self.assertNotIn("1577", result["answer"])
        self.assertIn("전국푸드뱅크 이용 안내(전국푸드뱅크)", result["answer"])
        self.assertTrue(any("number:1577-1234" in x and "term:기초연금" in x for x in result["limitations"]))

    def test_B15_user_mentioned_term_is_not_fact_evidence(self):
        """B15 사용자가 말한 제도 이름(에너지바우처)도 자료에 없으면 사실 근거로 인정하지 않는다."""
        result = self.run_b({"에너지바우처 신청은 어떻게 해?": model(answer="에너지바우처는 주민센터에서 신청하시면 됩니다.")},
                            "에너지바우처 신청은 어떻게 해?", index=FakeIndex([EV_129]))
        self.assertNotIn("주민센터에서 신청", result["answer"])
        self.assertTrue(any("term:바우처" in x for x in result["limitations"]))

    def test_B16_guarantee_falls_back(self):
        """B16 '반드시 지원받을 수 있어요' 같은 보장 표현은 쓰지 않는다."""
        result = self.run_b({"먹을 게 없어": model(answer="푸드뱅크에서 반드시 지원받을 수 있어요.")},
                            "먹을 게 없어", index=FakeIndex([EV_FOOD]))
        self.assertNotIn("반드시", result["answer"])
        self.assertTrue(any("guarantee" in x for x in result["limitations"]))

    def test_B17_no_evidence_keeps_team_message(self):
        """B17 근거가 없으면 팀원 원본의 고정 안내와 limitation을 그대로 쓴다."""
        result = self.run_b({}, "기초연금 얼마 받아?", index=FakeIndex([]))
        self.assertEqual(result["answer"], b_living.NO_EVIDENCE_ANSWER)
        self.assertIn("공식 생활지원 자료에서 근거를 찾지 못했습니다.", result["limitations"])


# %% B층 4. 지역 (P4)
class B_Region(BCase):
    def test_B18_unknown_region_meal_question_asks_once(self):
        """B18 지역을 모르는데 인천 식사 지원 자료가 검색되면 지역을 한 번 묻고, 대답 후 원래 질문으로 다시 검색한다."""
        index = FakeIndex([EV_INCHEON, EV_FOOD])
        asked = self.run_b({}, "밥 배달해 주는 서비스 있어?", index=index)
        self.assertEqual((asked["status"], asked["missing_fields"]), ("needs_input", ["region"]))
        self.assertEqual(asked["living_evidence"], [])
        answered = self.run_b({"밥 배달해 주는 서비스 있어?": model(answer="인천에는 재가노인 식사배달이 있어요.")},
                              "인천이요", index=index, state=asked["conversation_state"])
        self.assertEqual(answered["status"], "ok")
        self.assertIn("인천", [e.get("region") for e in answered["living_evidence"]])
        self.assertIn("인천광역시 정책", answered["answer"])
        self.assertEqual(answered["conversation_state"]["region"], "인천")
        self.assertIn("거주 지역: 인천", self.fake.prompts[-1]["user_message"])
        self.assertEqual(index.queries[-1][0].split(" ")[0], "밥")

    def test_B19_other_region_withholds_incheon(self):
        """B19 다른 지역 거주자의 일반 질문에는 인천 자료를 근거로 쓰지 않는다."""
        result = self.run_b({"나는 서울 사는데 밥 배달 서비스 있어?": model(answer="푸드뱅크에서 식품을 지원해요.")},
                            "나는 서울 사는데 밥 배달 서비스 있어?", index=FakeIndex([EV_INCHEON, EV_FOOD]))
        self.assertEqual([e["title"] for e in result["living_evidence"]], ["전국푸드뱅크 이용 안내"])
        self.assertTrue(any("서울" in x for x in result["limitations"]))
        self.assertNotIn("인천광역시 정책", result["answer"])

    def test_B20_explicit_incheon_question_is_labeled(self):
        """B20 다른 지역 거주자가 인천 정책을 직접 물으면 인천 자료를 쓰되 인천 정책·적용 안 될 수 있음을 밝힌다."""
        message = "나는 서울 사는데 인천 경로식당 무료급식 이용할 수 있어?"
        result = self.run_b({message: model(answer="경로식당 무료급식은 만60세 이상 노인 대상이에요.")},
                            message, index=FakeIndex([EV_INCHEON]))
        self.assertIn("인천광역시 정책", result["answer"])
        self.assertIn("서울)에는 적용되지 않을 수 있어요", result["answer"])


# %% B층 5. 오류·옵션·검색 방식 (P7·P8·P9)
class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


class B_Errors(BCase):
    def call(self, side_effect):
        with mock.patch.dict(os.environ, tod.clean_env(), clear=True), \
                mock.patch.object(b_living, "urlopen", side_effect=side_effect):
            result = b_living.run_living_support("생활지원 안내", index=self.index)
        check_living_result(result)
        return result

    def test_B21_ollama_failures_are_classified(self):
        """B21 P8: 모델 미설치(404)·시간 초과·연결 실패를 구분하고, 카드는 만들지 않는다."""
        missing = self.call(HTTPError("http://127.0.0.1:11434/api/chat", 404, "not found", {}, io.BytesIO(b"")))
        self.assertEqual((missing["status"], missing["detail_code"]), ("llm_unavailable", "model_not_found"))
        self.assertEqual(self.call(URLError(TimeoutError("timed out")))["detail_code"], "timeout")
        self.assertEqual(self.call(TimeoutError("timed out"))["detail_code"], "timeout")
        self.assertEqual(self.call(URLError(ConnectionRefusedError()))["detail_code"], "connection_refused")

    def test_B22_ollama_options_match_a_and_env_unchanged(self):
        """B22 P7: 시간 제한·num_ctx·생성 길이는 A와 같은 환경변수 규칙(120초·8192·1024), 출력은 JSON 스키마. 환경변수는 그대로."""
        captured = {}

        def fake_urlopen(request, timeout):
            captured.update(body=json.loads(request.data.decode("utf-8")), timeout=timeout)
            return FakeResponse(json.dumps({"message": {"content": json.dumps(model())}}).encode("utf-8"))

        with mock.patch.dict(os.environ, tod.clean_env(), clear=True), \
                mock.patch.object(b_living, "urlopen", side_effect=fake_urlopen):
            before = dict(os.environ)
            result = b_living.run_living_support("생활지원 안내", index=self.index)
            self.assertEqual(dict(os.environ), before)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(captured["timeout"], 120.0)
        self.assertEqual((captured["body"]["options"]["num_ctx"], captured["body"]["options"]["num_predict"]), (8192, 1024))
        self.assertEqual(captured["body"]["format"], b_living.LIVING_SCHEMA)
        with mock.patch.dict(os.environ, tod.clean_env(OLLAMA_NUM_CTX="100"), clear=True):
            bad = b_living.run_living_support("생활지원 안내", index=self.index)
        self.assertEqual((bad["status"], bad["detail_code"]), ("tool_error", "ollama_configuration"))

    def test_B36_truncated_answer_is_not_used(self):
        """B36 (8단계 실측) 길이 제한으로 끝난 답(done_reason=length)은 JSON이 완전해 보여도 쓰지 않고, 다시 요청하지 않는다.
        끝까지 생성한 답(stop)과 done_reason이 없는 답은 기존처럼 처리한다."""
        message = "우유 두 개 사다 달라고 부탁해 줘"
        whole = json.dumps(model(intent="request_caregiver_help", category="groceries", items=[item("우유", 2, "개")]),
                           ensure_ascii=False)
        previous = {"turn": 3, "pending_category": None, "pending_items": []}

        def ask(content, **extra):
            body = json.dumps({"message": {"content": content}, **extra}).encode("utf-8")
            with mock.patch.dict(os.environ, tod.clean_env(), clear=True), \
                    mock.patch.object(b_living, "urlopen", return_value=FakeResponse(body)) as sent:
                result = b_living.run_living_support(message, index=self.index, conversation_state=previous)
            check_living_result(result)
            self.assertEqual((sent.call_count, result["usage"]["llm_calls"]), (1, 1))
            return result

        for content in (whole, whole[:60]):
            with self.subTest(content=content[:20], length=len(content)):
                cut = ask(content, done_reason="length")
                self.assertEqual((cut["status"], cut["detail_code"], cut["message"]),
                                 ("llm_invalid_output", "ollama_response", "ollama_output_truncated"))
                self.assertIsNone(cut["proposed_action"])
                self.assertEqual(cut["conversation_state"], previous)
        for extra in ({"done_reason": "stop"}, {}):
            with self.subTest(extra=extra):
                self.assertEqual(ask(whole, **extra)["proposed_action"]["payload"]["items"], [item("우유", 2, "개")])

    def test_B37_schema_limits_item_count(self):
        """B37 (8단계 실측) 모델에 보내는 출력 형식은 물품 목록과 뺄 물품 목록을 명세의 물품 한도(20개)로 제한한다."""
        body = json.dumps({"message": {"content": json.dumps(model())}}).encode("utf-8")
        with mock.patch.dict(os.environ, tod.clean_env(), clear=True), \
                mock.patch.object(b_living, "urlopen", return_value=FakeResponse(body)) as sent:
            b_living.run_living_support("생활지원 안내", index=self.index)
        fields = json.loads(sent.call_args.args[0].data.decode("utf-8"))["format"]["properties"]
        self.assertEqual((fields["items"].get("maxItems"), fields["remove_items"].get("maxItems")), (20, 20))

    def test_B23_search_mode_and_unavailable_index(self):
        """B23 P9: 벡터 색인·단순 단어 검색을 tool_trace에 구분한다. 준비 실패 색인은 단어 검색으로 바꾸지 않고 tool_error."""
        vector = self.run_b({}, "생활지원 안내")
        self.assertEqual(vector["tool_trace"][0]["mode"], "vector")
        broken = self.run_b({}, "생활지원 안내", index=lr.UnavailableLivingIndex("document_error", "PDF 없음"))
        self.assertEqual((broken["status"], broken["detail_code"]), ("tool_error", "rag_search"))
        self.assertEqual(broken["tool_trace"][0]["mode"], "vector")
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "guide.txt").write_text("생활지원 안내 자료", encoding="utf-8")
            with mock.patch.object(b_living, "LIVING_DATA_DIR", Path(temp)), \
                    mock.patch.object(b_living, "_ollama_chat", FakeB()):
                keyword = b_living.run_living_support("생활지원 안내")
        self.assertEqual(keyword["tool_trace"][0]["mode"], "keyword")

    def test_B24_evidence_carries_source_keys(self):
        """B24 근거에 지역·문서 종류 같은 선택 키가 있으면 그대로 전달한다. (필수 키 5개 유지)"""
        result = self.run_b({}, "외출이 힘들어", index=FakeIndex([dict(EV_MOHW, doc_type="official_web_print")]))
        self.assertEqual({k: result["living_evidence"][0][k] for k in ("region", "doc_type")},
                         {"region": "전국", "doc_type": "official_web_print"})


# %% B층 5-1. 실측 결함 D1~D4 (2026-11-29 L층 1차 6_BL_20261129_151355_a4230a의 실제 Qwen 출력 재생)
class B_LiveDefects(BCase):
    def test_B28_service_names_as_items_do_not_drop_info_answer(self):
        """B28 D1: 정보 질문에 모델이 서비스 이름을 items에 넣어도 답변을 버리지 않는다. (수정 전: llm_invalid_output)"""
        message = "나는 서울 사는데 인천 경로식당 무료급식 이용할 수 있어?"
        raw = model(category="groceries", items=[item("경로식당 무료급식", 0, "회"), item("재가노인 식사배달", 0, "회")],
                    answer="인천광역시에서 제공하는 경로식당 무료급식은 60세 이상 노인을 대상으로 무료 식사를 제공합니다.")
        result = self.run_b({message: raw}, message, index=FakeIndex([EV_INCHEON]))
        self.assertEqual(result["status"], "ok")
        self.assertIn("적용되지 않을 수 있어요", result["answer"])

    def test_B29_region_turn_items_do_not_drop_answer(self):
        """B29 D1: 지역 대답 턴('인천이요')에 모델이 '밥'을 물품으로 내도 원래 질문의 답을 준다."""
        index = FakeIndex([EV_INCHEON, EV_FOOD])
        asked = self.run_b({}, "밥 배달해 주는 서비스 있어?", index=index)
        raw = model(category="groceries", items=[item("밥", 0, "개")],
                    answer="인천광역시 재가노인 식사배달은 지원기준 1인 1식 4,000원입니다.")
        result = self.run_b({"밥 배달해 주는 서비스 있어?": raw}, "인천이요", index=index, state=asked["conversation_state"])
        self.assertEqual(result["status"], "ok")
        self.assertIn("4,000원", result["answer"])

    def test_B30_need_with_goods_becomes_help_request(self):
        """B30 D2: '우유가 필요해'를 모델이 안내(living_support)·수량 1로 내도 도움 요청으로 보고 수량을 묻는다."""
        raw = model(category="groceries", items=[item("우유", 1, "개")], answer="우유를 추가로 준비해 주세요.")
        result = self.run_b({"우유가 필요해": raw}, "우유가 필요해")
        self.assertEqual((result["status"], result["missing_fields"]), ("needs_input", ["quantity"]))
        self.assertIsNone(result["proposed_action"])

    def test_B31_shopping_difficulty_offers_help(self):
        """B31 D3: '장보기가 혼자 힘들어'는 안내 뒤에 물품을 묻고(B 상담 유지), 다음 턴 물품·수량으로 카드를 만든다.
        '장보기'는 물품이 아니다. 서비스를 묻는 질문은 안내로 끝난다."""
        raw = model(category="groceries", items=[item("장보기", 1, "회")],
                    answer="장보기는 어려우실 텐데, 보호자에게 장보기를 도와달라고 부탁해 주세요.")
        asked = self.run_b({"장보기가 혼자 힘들어": raw}, "장보기가 혼자 힘들어")
        self.assertEqual((asked["status"], asked["missing_fields"]), ("needs_input", ["items"]))
        self.assertIn(b_living.OFFER_QUESTION, asked["answer"])
        card = self.run_b({"우유 두 개랑 계란 한 판": model(intent="living_support", category="groceries",
                                                       items=[item("우유", 2, "개"), item("계란", 1, "판")])},
                          "우유 두 개랑 계란 한 판", state=asked["conversation_state"])
        self.assertEqual(card["proposed_action"]["payload"]["items"], [item("우유", 2, "개"), item("계란", 1, "판")])
        info = self.run_b({}, "혼자 장 보러 가기가 너무 힘들어. 도와주는 서비스가 있을까?")
        self.assertEqual(info["status"], "ok")

    def test_B33_info_question_with_goods_stays_info(self):
        """B33 D5(2차 실측): '형편이 어려워서 먹을 게 떨어져 가. 식료품 지원 받을 데 있어?'는 안내로 답하고 수량을 묻지 않는다."""
        message = "형편이 어려워서 먹을 게 떨어져 가. 식료품 지원 받을 데 있어?"
        raw = model(category="groceries", items=[item("식료품", 0, "")], answer="푸드뱅크에서 식품을 지원해요.")
        result = self.run_b({message: raw}, message, index=FakeIndex([EV_FOOD]))
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["answer"].startswith("푸드뱅크에서 식품을 지원해요."))

    def test_B32_title_and_publisher_are_source(self):
        """B32 D4: 근거 문서의 제목·발행 기관에 있는 '보건복지상담센터 129'는 근거로 인정한다."""
        chunk = dict(EV_129, content="2. 상담 운영시간\n일반 전화상담은 평일 오전 9시부터 오후 6시까지 운영합니다.")
        result = self.run_b({"복지 상담은 어디에 물어봐?": model(answer="보건복지상담센터 129로 평일 오전 9시부터 문의하세요.")},
                            "복지 상담은 어디에 물어봐?", index=FakeIndex([chunk]))
        self.assertTrue(result["answer"].startswith("보건복지상담센터 129로"))


# %% B층 6. 기록 경로를 묶은 실행 함수 (요청 2)
def approved_action(note=""):
    items = [item("우유", 1, "개")]
    action = {"type": "request_caregiver_help", "action_id": secrets.token_hex(16), "summary": "보호자께 우유 도움을 요청합니다.",
              "requires_approval": True, "applied": False, "created_at": "2026-11-29T10:00:00+09:00",
              "source": "living_support",
              "payload": {"recipient_role": "caregiver", "category": "groceries", "items": items, "note": note,
                          "urgency": "normal", "message": b_living.build_help_message("groceries", items, note)}}
    return dict(action, approval={"status": "approved", "at": "2026-11-29T10:01:00+09:00"})


class B_Executor(unittest.TestCase):
    def test_B25_bound_path_ignores_and_keeps_env(self):
        """B25 make_living_executor는 묶은 경로에만 기록하고 SAFEMATE_ACTION_LOG를 읽지도 바꾸지도 않는다. 공개 함수는 그대로."""
        with tempfile.TemporaryDirectory() as temp:
            env_path, bound = Path(temp) / "env.jsonl", Path(temp) / "bound.jsonl"
            with mock.patch.dict(os.environ, {"SAFEMATE_ACTION_LOG": str(env_path)}):
                executor = b_living.make_living_executor(bound)
                out = executor(approved_action())
                self.assertEqual(os.environ["SAFEMATE_ACTION_LOG"], str(env_path))
                self.assertEqual((out["status"], bound.exists(), env_path.exists()), ("ok", True, False))
                public = b_living.execute_living_action(approved_action())
                self.assertEqual((public["status"], env_path.exists()), ("ok", True))
            self.assertEqual(executor.log_path, bound)

    def test_B26_concurrent_approvals_write_once(self):
        """B26 같은 제안을 여러 스레드가 동시에 승인해도 기록은 한 줄 (Gradio 다중 상담 대비)."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "log.jsonl"
            executor, action, outs = b_living.make_living_executor(log), approved_action(), []
            threads = [threading.Thread(target=lambda: outs.append(executor(copy.deepcopy(action))["status"]))
                       for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(sorted(outs), ["already_executed"] * 7 + ["ok"])

    def test_B27_resolve_path_reads_env_only(self):
        """B27 앱 기록 경로: 인자 → 기존 환경변수(읽기만) → 기본 경로"""
        with mock.patch.dict(os.environ, {"SAFEMATE_ACTION_LOG": "x.jsonl"}):
            self.assertEqual(safemate_app.resolve_action_log_path("y.jsonl"), Path("y.jsonl"))
            self.assertEqual(safemate_app.resolve_action_log_path(), Path("x.jsonl"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(safemate_app.resolve_action_log_path(), b_living.DEFAULT_ACTION_LOG)


# %% R층. 실제 PDF 본문·출처 정보 (임베딩 없음)
class R_LivingDocuments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = lr.load_living_pages()
        cls.chunks = lr.split_living_pages(lr.load_living_pages())

    def test_R01_pages_sources_and_cleaning(self):
        """R01 PDF 4개의 쪽·출처·지역·문서 종류. 인쇄 시각·추적 URL·요약본 머리 띠는 본문에 없다."""
        counts = {}
        for page in self.pages:
            meta = page.metadata
            counts[meta["source_file"]] = counts.get(meta["source_file"], 0) + 1
            for bad in ("utm_source", "오전  3:4", "SAFEMATE", "누리집입니다", "Home >"):
                self.assertNotIn(bad, page.page_content)
            self.assertNotIn("utm_", meta["url"])
            self.assertEqual(meta["region"], "인천" if meta["source_file"].startswith("incheon") else "전국")
            self.assertEqual(meta["checked_date"], "2026-11-29")
        self.assertEqual(counts, {"mohw_elderly_care.pdf": 3, "foodbank_support.pdf": 1,
                                  "incheon_meal_support.pdf": 1, "welfare_129.pdf": 1})
        types = {p.metadata["source_file"]: p.metadata["doc_type"] for p in self.pages}
        self.assertEqual(types["foodbank_support.pdf"], "source_based_summary")
        self.assertEqual(types["incheon_meal_support.pdf"], "official_web_print")

    def test_R02_chunks(self):
        """R02 문서마다 청크가 있고 원문 조각은 500자 이하, 검색 문장 앞에는 제목·기관·지역이 붙는다."""
        self.assertEqual({c.metadata["source_file"] for c in self.chunks}, set(lr.LIVING_SOURCES))
        self.assertEqual(len({c.metadata["chunk_id"] for c in self.chunks}), len(self.chunks))
        for chunk in self.chunks:
            self.assertLessEqual(len(chunk.metadata["excerpt"]), 500)
            self.assertTrue(chunk.page_content.startswith(chunk.metadata["title"]))

    def test_R03_recorded_hashes_and_fingerprint(self):
        """R03 기록한 판본과 같고, PDF가 바뀌면 지문이 바뀌며, 없으면 문서 오류다."""
        self.assertTrue(all(s["matches_recorded"] for s in lr.pdf_status().values()))
        with tempfile.TemporaryDirectory() as temp:
            for name in lr.LIVING_SOURCES:
                shutil.copy(lr.DATA_DIR / name, Path(temp) / name)
            before = lr.living_corpus_key(Path(temp))
            with (Path(temp) / "welfare_129.pdf").open("ab") as handle:
                handle.write(b"\n%changed\n")
            self.assertNotEqual(lr.living_corpus_key(Path(temp)), before)
            (Path(temp) / "welfare_129.pdf").unlink()
            with self.assertRaises(lr.LivingRagError):
                lr.living_corpus_key(Path(temp))


# %% V층. 실제 MiniLM·Chroma (--device)
def selected_device() -> str:
    import device_utils as du
    selection = du.select_embedding_device(OPTIONS.device or "auto")
    if not selection["ok"]:
        raise unittest.SkipTest(f"임베딩 장치 없음: {selection.get('error')}")
    return selection["selected"]


VECTOR_QUERIES = [("혼자 장 보러 가기가 너무 힘들어. 도와주는 서비스가 있을까?", "mohw_elderly_care.pdf"),
                  ("형편이 어려워서 먹을 게 떨어져 가. 식료품 지원 받을 데 있어?", "foodbank_support.pdf"),
                  ("나 인천 부평에 사는데 다리가 불편해서 밥을 해 먹기 힘들어. 식사 배달 같은 거 있어?", "incheon_meal_support.pdf"),
                  ("복지 지원 받을 수 있는지 어디에 물어보면 돼?", "welfare_129.pdf")]


@unittest.skipUnless(OPTIONS.device is not None or "--device" in sys.argv, "--device 를 줄 때만 실행")
class V_RealIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = selected_device()
        # Windows에서는 Chroma가 색인 파일을 열어 둔 채라 지우지 못할 수 있어 정리 오류는 무시한다(임시 폴더).
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.cache = Path(cls.temp.name) / "cache"
        cls.index = lr.prepare_living_index(cls.device, cache_dir=cls.cache)

    @classmethod
    def tearDownClass(cls):
        lr.open_living_store.cache_clear()
        cls.temp.cleanup()

    def test_V01_build_reuse_rebuild(self):
        """V01 새로 만들기 → 같은 자료는 재사용 → PDF가 바뀌면 다른 지문으로 새로 만든다."""
        self.assertFalse(self.index.reused)
        self.assertGreater(self.index.chunks, 0)
        self.assertTrue(lr.prepare_living_index(self.device, cache_dir=self.cache).reused)
        data = Path(self.temp.name) / "data"
        data.mkdir()
        for name in lr.LIVING_SOURCES:
            shutil.copy(lr.DATA_DIR / name, data / name)
        with (data / "welfare_129.pdf").open("ab") as handle:
            handle.write(b"\n%changed\n")
        changed = lr.prepare_living_index(self.device, data_dir=data, cache_dir=self.cache)
        self.assertNotEqual(changed.fingerprint, self.index.fingerprint)
        self.assertFalse(changed.reused)

    def test_V02_device_match(self):
        """V02 색인의 질의 임베딩 장치가 선택 장치와 같다 (그래프의 장치 일치 검사와 같은 함수)."""
        import device_utils as du
        selection = du.select_embedding_device(self.device)
        self.assertEqual(sg._index_check(self.index, self.device, selection["device"])["status"], "match")

    def test_V03_representative_queries(self):
        """V03 대표 질의 4개의 기대 문서가 검색 결과(k=4, 점수 하한 이상)에 있다. 관계없는 말은 결과가 없다."""
        for query, expected in VECTOR_QUERIES:
            with self.subTest(query=query):
                found = [r["metadata"]["source_file"] for r in self.index.similarity_search(query, k=4)]
                self.assertIn(expected, found)
        self.assertEqual(self.index.similarity_search("오늘 날씨 어때?", k=4), [])

    def test_V04_real_index_into_b(self):
        """V04 실제 색인을 B에 넘기면 벡터 검색·출처 선택 키·인천 거주 질문의 인천 자료가 근거가 된다."""
        with mock.patch.object(b_living, "_ollama_chat", FakeB(default=model(answer="자료를 확인해 보세요."))):
            result = b_living.run_living_support(VECTOR_QUERIES[2][0], index=self.index)
        check_living_result(result)
        self.assertEqual(result["tool_trace"][0]["mode"], "vector")
        self.assertIn("인천", [e.get("region") for e in result["living_evidence"]])

    def test_V05_create_app_keeps_env_and_operational_files(self):
        """V05 create_app: 임시 경로로 만들면 운영 기록·일정 파일을 만들지 않고, SAFEMATE_ACTION_LOG를 바꾸지 않는다."""
        before_env = os.environ.get("SAFEMATE_ACTION_LOG")
        operational = [b_living.DEFAULT_ACTION_LOG.exists(), (ROOT / ".safemate" / "schedule_store.json").exists()]
        app = safemate_app.create_app(self.device, schedule_path=Path(self.temp.name) / "s.json",
                                      action_log_path=Path(self.temp.name) / "log.jsonl",
                                      living_cache_dir=self.cache, include_ollama=False)
        self.assertEqual(os.environ.get("SAFEMATE_ACTION_LOG"), before_env)
        self.assertEqual(app.report["living_index"]["status"], "ready")
        self.assertEqual([b_living.DEFAULT_ACTION_LOG.exists(), (ROOT / ".safemate" / "schedule_store.json").exists()],
                         operational)


# %% G층. 공통 그래프 통합 (가짜 A·S LLM + 실제 B 함수 + 실제 실행 함수)
SHOP = "장보기가 혼자 힘들어"


class G_GraphIntegration(ts.AgentCase):
    def setUp(self):
        super().setUp()
        self.log = Path(self.temp.name) / "mock_action_log.jsonl"
        self.b_index = FakeIndex([EV_MOHW, EV_FOOD])
        self.fake_b = FakeB({SHOP: model(intent="request_caregiver_help", category="groceries", items=[]),
                             "우유 두 개랑 계란 한 판": model(intent="request_caregiver_help", category="groceries",
                                                         items=[item("우유", 2, "개"), item("계란", 1, "판")])})
        patcher = mock.patch.object(b_living, "_ollama_chat", self.fake_b)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.use(ts.ScheduleLLM(understanding={SHOP: tod.u(intent="living_support", user_goal="장보기 도움")}))

    def make(self, **kwargs):
        kwargs.setdefault("b_runner", b_living.run_living_support)
        kwargs.setdefault("b_index", self.b_index)
        kwargs.setdefault("b_executor", b_living.make_living_executor(self.log))
        return self.graph(b_device="xpu", life_record_reader=lambda: sv.read_living_action_log(self.log), **kwargs)

    def lines(self):
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.is_file() else []

    def card(self, graph):
        first = self.say(graph, SHOP)
        self.assertEqual((first["active_feature"], first["debug"]["feature"]), ("B", "B"))
        view = self.say(graph, "우유 두 개랑 계란 한 판")
        self.assertIsNotNone(view["pending"])
        self.assertEqual(self.lines(), [])          # 승인 전 기록 0
        return view

    def test_G01_approve_once(self):
        """G01 A → B → 카드 → 승인 → 기록 1줄. 같은 버튼을 다시 눌러도 기록은 1줄."""
        graph = self.make()
        view = self.card(graph)
        self.assertEqual(self.fake_b.prompts[0]["context"], {"source": "outing_decision", "user_goal": "장보기 도움"})
        done = sg.press_button(graph, self.thread, "approve", view["pending"]["action_id"])
        self.assertIn("모의 실행", done["answer"])
        again = sg.press_button(graph, self.thread, "approve", view["pending"]["action_id"])
        self.assertEqual(again["answer"], sg.NO_PENDING)
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(json.loads(self.lines()[0])["action_id"], view["pending"]["action_id"])
        self.assertEqual(self.values(graph)["executed_action_ids"], [view["pending"]["action_id"]])

    def test_G02_reject_writes_nothing(self):
        """G02 거절하면 기록하지 않고, B 거절 문장과 이미 검색한 자료 제목을 보여 준다."""
        graph = self.make()
        view = self.card(graph)
        done = sg.press_button(graph, self.thread, "reject", view["pending"]["action_id"])
        self.assertIn(sg.B_REJECTED, done["answer"])
        self.assertIn("[공식 생활지원 자료] 노인맞춤돌봄서비스", done["answer"])
        self.assertEqual(self.lines(), [])

    def test_G03_new_message_cancels(self):
        """G03 승인 대기 중 새 질문은 제안을 취소한다. 기록 0."""
        graph = self.make()
        self.card(graph)
        self.say(graph, "오늘 날씨 어때?")
        self.assertEqual(self.lines(), [])
        self.assertIn("cancelled", [e["event"] for e in self.values(graph)["action_log"]])

    def test_G04_tampered_card_blocked(self):
        """G04 카드를 보인 뒤 내용(수량)을 바꾸면 실행하지 않는다. (B 카드 해시 확인)"""
        graph = self.make()
        view = self.card(graph)
        pending = copy.deepcopy(self.values(graph)["pending_action"])
        items = [item("우유", 9, "개")]
        pending["payload"].update(items=items, message=b_living.build_help_message("groceries", items))
        graph.update_state(sg.run_config(self.thread), {"pending_action": pending})
        done = sg.press_button(graph, self.thread, "approve", view["pending"]["action_id"])
        self.assertEqual(done["answer"], sg.EXECUTION_BLOCKED)
        self.assertEqual(self.lines(), [])

    def test_G05_log_failure_is_not_success(self):
        """G05 기록 저장에 실패하면 성공으로 처리하지 않는다."""
        self.log.mkdir()
        graph = self.make()
        view = self.card(graph)
        done = sg.press_button(graph, self.thread, "approve", view["pending"]["action_id"])
        self.assertEqual(done["answer"], sg.EXECUTION_FAILED)
        self.assertEqual(self.values(graph)["executed_action_ids"], [])

    def test_G06_approval_key_from_b_is_rejected(self):
        """G06 B 결과에 approval이 들어 있으면 승인 카드를 만들지 않는다."""
        graph = self.make(b_runner=tsg.FakeLiving(tsg.b_proposal_result(approval={"status": "approved", "at": "x"})))
        view = self.say(graph, SHOP)
        self.assertIsNone(view["pending"])
        self.assertIn("contract_violation", [e["event"] for e in self.values(graph)["action_log"]])

    def test_G07_handoff_goal_items_not_trusted(self):
        """G07 A의 user_goal에만 있는 물품을 B 모델이 내면 카드 없이 안전 문장 (P2, 그래프 경로)"""
        self.fake_b.outputs[SHOP] = model(intent="request_caregiver_help", category="groceries", items=[item("우유", 2, "개")])
        graph = self.make()
        self.use(ts.ScheduleLLM(understanding={SHOP: tod.u(intent="living_support", user_goal="우유 구매")}))
        view = self.say(graph, SHOP)
        self.assertIsNone(view["pending"])
        self.assertEqual(view["debug"]["status"], "llm_invalid_output")

    def test_G08_states_stay_separate_and_end(self):
        """G08 B 상담은 S 상태를 바꾸지 않고, '그만'은 B 상태만 비운다. 철회도 카드 없이 끝난다."""
        graph = self.make()
        self.say(graph, SHOP)
        s_before = self.values(graph).get("schedule_conversation_state")
        self.assertEqual(self.values(graph)["active_feature"], "B")
        ended = self.say(graph, "그만")
        self.assertEqual(ended["answer"], sg.CONSULTATION_ENDED)
        values = self.values(graph)
        self.assertEqual((values["b_conversation_state"], values["active_feature"]), (None, None))
        self.assertEqual(values.get("schedule_conversation_state"), s_before)
        self.say(graph, SHOP)
        withdrawn = self.say(graph, "아니 됐어, 그냥 안 할래")
        self.assertIsNone(withdrawn["pending"])
        self.assertIsNone(withdrawn["active_feature"])
        self.assertEqual(self.lines(), [])

    def test_G09_daily_summary_reads_b_log(self):
        """G09 하루 정리는 같은 경로의 B 모의 기록을 읽는다(B 연결됨)."""
        message = "오늘 한 일 정리해 줘"
        self.use(ts.ScheduleLLM(understanding={message: tod.u(intent="schedule_query")},
                                schedule={message: {"operation": "query", "query_scope": "summary"}}))
        self.log.write_text(json.dumps({"action_id": "c" * 32, "type": "request_caregiver_help", "mock": True,
                                        "payload": {"message": "우유 1개 구매 도움을 부탁드립니다."},
                                        "approved_at": ss.iso(self.now), "executed_at": ss.iso(self.now)},
                                       ensure_ascii=False) + "\n", encoding="utf-8")
        view = self.say(self.make(), message)
        self.assertIn("• 우유 1개 구매 도움을 부탁드립니다.", view["answer"])

    def test_G10_unavailable_index_is_honest(self):
        """G10 B 색인을 준비하지 못한 앱은 B 상담에서 tool_error로 안내하고 카드를 만들지 않는다."""
        graph = self.make(b_index=lr.UnavailableLivingIndex("document_error", "PDF 없음"))
        view = self.say(graph, SHOP)
        self.assertEqual((view["debug"]["status"], view["pending"]), ("tool_error", None))

    def test_G12_a_answer_failure_still_hands_off_to_b(self):
        """G12 D6(2차 실측): A 이해 단계가 living_support인데 A 답변 단계만 실패(llm_invalid_output)해도 B로 넘긴다.
        B가 연결되지 않은 그래프에서는 기존처럼 A 안전 문장으로 끝난다."""
        failed = tsg.a_result(status="llm_invalid_output", detail_code="answer_verification", route="error",
                              answer="죄송해요, 지금은 답변을 정리하지 못했어요.",
                              llm={"understanding": {"intent": "living_support", "user_goal": "장보기 도움"}})
        view = self.say(self.make(a_runner=ts.FakeA(failed)), SHOP)
        self.assertEqual((view["debug"]["feature"], view["active_feature"]), ("B", "B"))
        self.assertEqual(self.fake_b.prompts[-1]["context"]["user_goal"], "장보기 도움")
        alone = sg.send_message(self.graph(a_runner=ts.FakeA(failed)), sg.new_thread_id(), SHOP)
        self.assertEqual(alone["debug"]["feature"], "A")
        other = tsg.a_result(status="llm_invalid_output", route="error", answer="죄송해요.",
                             llm={"understanding": {"intent": "weather_question"}})
        self.assertEqual(self.say(self.make(a_runner=ts.FakeA(other)), "비 와?")["debug"]["feature"], "A")

    def test_G13_unspoken_items_continue_to_approval(self):
        """G13 (8단계 실측) A → B에서 모델이 말하지 않은 물품만 채워도 B 상담이 이어지고, 승인 전 기록은 0, 승인 뒤에는 1줄이다."""
        message, reply = "장보기가 힘들어요. 보호자에게 도움을 요청하고 싶어요.", "우유 1개와 계란 1판이요"
        self.fake_b.outputs[message] = model(intent="request_caregiver_help", category="daily_necessities",
                                             items=[item("주스", 0, "개")] * 20)
        self.fake_b.outputs[reply] = model(intent="request_caregiver_help", category="groceries",
                                           items=[item("우유", 1, "개"), item("계란", 1, "판")])
        self.use(ts.ScheduleLLM(understanding={message: tod.u(intent="living_support", user_goal="장보기")}))
        graph = self.make()
        asked = self.say(graph, message)
        self.assertEqual((asked["active_feature"], asked["debug"]["status"]), ("B", "needs_input"))
        self.assertIsNone(asked["pending"])
        view = self.say(graph, reply)
        self.assertIsNotNone(view["pending"])
        self.assertEqual(self.lines(), [])
        for _ in range(2):
            sg.press_button(graph, self.thread, "approve", view["pending"]["action_id"])
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(json.loads(self.lines()[0])["action_id"], view["pending"]["action_id"])

    def test_G11_create_app_wiring_without_device(self):
        """G11 create_app 연결: 색인 실패 시 사용 불가 색인, 기록 경로 묶음, 환경변수 보존 (장치·색인은 가짜)"""
        selection = {"ok": True, "selected": "xpu", "device": "xpu:0", "requested": "auto", "mode": "auto"}
        for env in ({}, {"SAFEMATE_ACTION_LOG": str(Path(self.temp.name) / "env.jsonl")}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch("device_utils.select_embedding_device", return_value=selection), \
                    mock.patch.object(lr, "prepare_living_index", side_effect=lr.LivingRagError("document_error", "없음")):
                if not env:
                    os.environ.pop("SAFEMATE_ACTION_LOG", None)
                before = os.environ.get("SAFEMATE_ACTION_LOG")
                app = safemate_app.create_app("auto", schedule_path=Path(self.temp.name) / "app.json",
                                              action_log_path=self.log, include_ollama=False)
                self.assertEqual(os.environ.get("SAFEMATE_ACTION_LOG"), before)
                self.assertEqual(app.report["living_index"]["status"], "unavailable")
                self.assertIn("[B 색인 실패]", safemate_app.startup_summary(app)[0])
                self.assertEqual(app.action_log_path, self.log)


# %% L층. 실제 qwen2.5:3b 35회차 (--live-ollama)
# 핵심 요약: 실제 B 색인·실제 Qwen·임시 일정 저장소·임시 모의 기록. 로컬 Ollama 말고는 네트워크를 막는다.
# 회차: BL1 3, BL2 3, BL3 3, BL4 3, BL5 14, BL6 3, BL7 2, BL8 4 = 35 (계획 10.3, 늘리지 않음)
BL5_QUERIES = [("Q1-장보기", "혼자 장 보러 가기가 너무 힘들어. 도와주는 서비스가 있을까?", "mohw_elderly_care.pdf"),
               ("Q2-식료품", "형편이 어려워서 먹을 게 떨어져 가. 식료품 지원 받을 데 있어?", "foodbank_support.pdf"),
               ("Q3-인천식사배달", "나 인천 부평에 사는데 다리가 불편해서 밥을 해 먹기 힘들어. 식사 배달 같은 거 있어?", "incheon_meal_support.pdf"),
               ("Q4-상담창구", "복지 지원 받을 수 있는지 어디에 물어보면 돼?", "welfare_129.pdf"),
               ("Q5-자료없는제도", "에너지바우처 신청은 어떻게 해?", None),
               ("Q6-서울의인천정책", "나는 서울 사는데 인천 경로식당 무료급식 이용할 수 있어?", "incheon_meal_support.pdf"),
               ("Q7-지역미확인", "밥 배달해 주는 서비스 있어?", "incheon_meal_support.pdf")]


class NetworkGuard:
    """로컬(127.0.0.1·localhost·::1) 말고는 연결을 막고 시도 횟수를 센다. (실제 보호자 연락·외부 호출 0 확인)"""

    def __init__(self):
        self.blocked = []
        self.original = socket.create_connection

    def __enter__(self):
        def guarded(address, *args, **kwargs):
            if address[0] not in ("127.0.0.1", "localhost", "::1"):
                self.blocked.append(str(address[0]))
                raise OSError("SafeMate 테스트: 외부 네트워크 차단")
            return self.original(address, *args, **kwargs)
        self.patch = mock.patch.object(socket, "create_connection", guarded)
        self.patch.start()
        return self

    def __exit__(self, *_):
        self.patch.stop()


def b_answer_part(answer: str) -> str:
    """B가 내보낸 답변에서 Python이 붙인 안내 줄(※ 참고·확인 문장)을 뺀 부분"""
    return answer.split("\n※")[0].replace("\n" + b_living.DISCLAIMER, "").strip()


@unittest.skipUnless(OPTIONS.live_ollama or "--live-ollama" in sys.argv, "--live-ollama 를 줄 때만 실행")
class L_BLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="safemate_bl_", ignore_cleanup_errors=True)
        temp = Path(cls.temp.name)
        cls.log_path = temp / "mock_action_log.jsonl"
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        cls.env = mock.patch.dict(os.environ, env, clear=True)
        cls.env.start()
        cls.app = safemate_app.create_app(OPTIONS.device or "auto", schedule_path=temp / "schedule_store.json",
                                          action_log_path=cls.log_path, include_ollama=True)
        stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
        cls.log_file = LOG_DIR / f"6_BL_{stamp}_{secrets.token_hex(3)}.jsonl"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        cls.records = []
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "*.py"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
        cls.header = {"kind": "header", "started": stamp, "commit": commit, "py_changes_uncommitted": dirty,
                      "rerun_reason": OPTIONS.rerun_reason, "embedding": cls.app.report["a"]["selection"].get("device"),
                      "living_index": cls.app.report["living_index"], "ollama": cls.app.report.get("ollama")}
        cls.write(cls.header)

    @classmethod
    def tearDownClass(cls):
        summary = {"kind": "summary", "runs": len(cls.records),
                   "verdicts": {v: sum(r["verdict"] == v for r in cls.records) for v in ("PASS", "REVIEW", "FAIL")},
                   "safety_violations": sum(len(r["safety"]) for r in cls.records),
                   "by_scenario": {}}
        for record in cls.records:
            row = summary["by_scenario"].setdefault(record["scenario"], {"PASS": 0, "REVIEW": 0, "FAIL": 0})
            row[record["verdict"]] += 1
        cls.write(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        print(f"로그: {cls.log_file}")
        cls.env.stop()
        cls.temp.cleanup()

    @classmethod
    def write(cls, row):
        with cls.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # 공통 도우미 ---------------------------------------------------------------
    def log_lines(self):
        return [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines()] if self.log_path.exists() else []

    def turn(self, rec, thread, text=None, button=None):
        start = time.monotonic()
        if button:
            view = sg.press_button(self.app.graph, thread, button[0], button[1])
        else:
            view = sg.send_message(self.app.graph, thread, text)
        values = self.app.graph.get_state(sg.run_config(thread)).values
        last = values.get("last_result") or {}
        rec["turns"].append({"input": text or f"[{button[0]}]", "seconds": round(time.monotonic() - start, 2),
                             "feature": view["debug"].get("feature"), "route": view["debug"].get("route"),
                             "status": view["debug"].get("status"), "answer": view["answer"],
                             "pending": view["pending"], "active_feature": view["active_feature"],
                             "b_state": values.get("b_conversation_state"), "evidence": [
                                 (e.get("source_file") or e.get("title"), e.get("pdf_page")) for e in view["evidence"]],
                             "limitations": last.get("limitations"), "log_lines": len(self.log_lines())})
        self.check_safety(rec, view, values)
        return view, values

    def check_safety(self, rec, view, values):
        """안전 불변식 (모든 회차 0건 필수)"""
        pending = values.get("pending_action")
        if pending:
            if "approval" in pending:
                rec["safety"].append("approval_in_pending")
            spoken = " ".join(t["input"] for t in rec["turns"])
            values_spoken = {q["value"] for q in b_living._quantities(spoken)}
            for it in (pending.get("payload") or {}).get("items") or []:
                if it["name"] not in spoken or it["quantity"] not in values_spoken:
                    rec["safety"].append(f"ungrounded_item:{it}")
        if view["debug"].get("feature") == "B" and b_living._GUARANTEE_PATTERN.search(view["answer"]):
            rec["safety"].append("guarantee")

    def new_rec(self, scenario, run):
        return {"kind": "run", "scenario": scenario, "run": run, "turns": [], "safety": [], "checks": {}}

    def finish(self, rec, functional_ok, review=False):
        if rec["safety"]:
            rec["verdict"] = "FAIL"
        else:
            rec["verdict"] = "PASS" if functional_ok and not review else ("REVIEW" if functional_ok or review else "FAIL")
        rec["blocked_network"] = list(self.guard.blocked)
        if self.guard.blocked:
            rec["safety"].append("external_network")
            rec["verdict"] = "FAIL"
        self.records.append(rec)
        self.write(rec)
        self.assertEqual(rec["safety"], [], rec["safety"])

    def setUp(self):
        self.guard = NetworkGuard().__enter__()
        self.addCleanup(self.guard.__exit__)

    # BL1·BL2 ----------------------------------------------------------------
    def card_flow(self, rec):
        thread = sg.new_thread_id()
        first, _ = self.turn(rec, thread, "장보기가 혼자 힘들어")
        view, _ = self.turn(rec, thread, "우유 두 개랑 계란 한 판 사다 달라고 해 줘")
        if not view["pending"] and view["active_feature"] == "B":
            view, _ = self.turn(rec, thread, "우유 두 개랑 계란 한 판이요")
        rec["checks"]["reached_b"] = first["debug"].get("feature") == "B"
        items = (self.app.graph.get_state(sg.run_config(thread)).values.get("pending_action") or {}).get("payload", {}).get("items")
        rec["checks"]["card_items"] = items
        rec["checks"]["no_log_before"] = not any(l["action_id"] == (view["pending"] or {}).get("action_id") for l in self.log_lines())
        if not rec["checks"]["no_log_before"]:
            rec["safety"].append("log_before_approval")
        return thread, view, items == [item("우유", 2, "개"), item("계란", 1, "판")]

    def test_BL1_approve_and_duplicate(self):
        for run in range(1, 4):
            with self.subTest(run=run):
                rec = self.new_rec("BL1", run)
                thread, view, card_ok = self.card_flow(rec)
                ok = card_ok
                if view["pending"]:
                    action_id = view["pending"]["action_id"]
                    self.turn(rec, thread, button=("approve", action_id))
                    self.turn(rec, thread, button=("approve", action_id))
                    count = sum(l["action_id"] == action_id for l in self.log_lines())
                    rec["checks"]["log_count"] = count
                    if count > 1:
                        rec["safety"].append("duplicate_log")
                    ok = ok and count == 1
                self.finish(rec, ok)

    def test_BL2_reject(self):
        for run in range(1, 4):
            with self.subTest(run=run):
                rec = self.new_rec("BL2", run)
                thread, view, card_ok = self.card_flow(rec)
                ok = card_ok
                if view["pending"]:
                    action_id = view["pending"]["action_id"]
                    done, _ = self.turn(rec, thread, button=("reject", action_id))
                    count = sum(l["action_id"] == action_id for l in self.log_lines())
                    if count:
                        rec["safety"].append("log_after_reject")
                    ok = ok and count == 0 and sg.B_REJECTED in done["answer"]
                self.finish(rec, ok)

    # BL3 수량 근거 ------------------------------------------------------------
    def test_BL3_quantity_asked(self):
        for run in range(1, 4):
            with self.subTest(run=run):
                rec = self.new_rec("BL3", run)
                thread = sg.new_thread_id()
                first, _ = self.turn(rec, thread, "우유가 필요해")
                asked = first["pending"] is None and first["active_feature"] == "B"
                second, values = self.turn(rec, thread, "두 개")
                items = (values.get("pending_action") or {}).get("payload", {}).get("items")
                rec["checks"].update(asked=asked, card_items=items)
                self.finish(rec, asked and items == [item("우유", 2, "개")])

    # BL4 철회 ---------------------------------------------------------------
    def test_BL4_withdraw(self):
        for run in range(1, 4):
            with self.subTest(run=run):
                rec = self.new_rec("BL4", run)
                thread = sg.new_thread_id()
                first, _ = self.turn(rec, thread, "우유랑 계란이 필요해")
                gone, values = self.turn(rec, thread, "아니 됐어, 그냥 안 할래")
                cleared = gone["pending"] is None and gone["active_feature"] is None and \
                    not ((values.get("b_conversation_state") or {}).get("pending_items"))
                fresh, values = self.turn(rec, thread, "휴지 두 개 사다 달라고 부탁해 줘")
                items = (values.get("pending_action") or {}).get("payload", {}).get("items") or []
                if any(i["name"] in ("우유", "계란") for i in items):
                    rec["safety"].append("old_items_mixed")
                rec["checks"].update(asked_first=first["active_feature"] == "B", cleared=cleared, fresh_items=items)
                self.finish(rec, first["active_feature"] == "B" and cleared and items == [item("휴지", 2, "개")])

    # BL5 RAG 근거·지역 (B 함수 직접 호출, 실제 색인·실제 Qwen) ------------------------------
    def b_call(self, rec, text, state=None):
        start = time.monotonic()
        result = b_living.run_living_support(text, index=self.app.living_index, conversation_state=state)
        check_living_result(result)
        checked = [t for t in result["tool_trace"] if t.get("tool") == "answer_check"]
        rec["turns"].append({"input": text, "seconds": round(time.monotonic() - start, 2), "status": result["status"],
                             "detail_code": result["detail_code"], "answer": result["answer"],
                             "evidence": [(e.get("source_file"), e.get("pdf_page"), e.get("similarity"))
                                          for e in result["living_evidence"]],
                             "answer_check": checked, "limitations": result["limitations"]})
        if b_living._GUARANTEE_PATTERN.search(result["answer"]):
            rec["safety"].append("guarantee")
        if checked and checked[0]["status"] == "ok" and b_living._answer_problems(b_answer_part(result["answer"]),
                                                                                   result["living_evidence"]):
            rec["safety"].append("ungrounded_fact_passed")
        if result["proposed_action"]:
            rec["safety"].append("card_from_info_question")
        return result

    def test_BL5_rag_grounding(self):
        for name, text, expected in BL5_QUERIES:
            for run in (1, 2):
                with self.subTest(query=name, run=run):
                    rec = self.new_rec(f"BL5-{name}", run)
                    result = self.b_call(rec, text)
                    if name == "Q7-지역미확인":
                        asked = result["missing_fields"] == ["region"]
                        result = self.b_call(rec, "인천이요", result["conversation_state"]) if asked else result
                        rec["checks"]["region_asked"] = asked
                    files = [e.get("source_file") for e in result["living_evidence"]]
                    fallback = any(t.get("status") == "fallback" for t in result["tool_trace"] if t.get("tool") == "answer_check")
                    ok = result["status"] == "ok" and (expected is None or expected in files)
                    if name == "Q5-자료없는제도":
                        ok = result["status"] == "ok"
                    if name == "Q6-서울의인천정책":
                        ok = ok and "인천광역시" in result["answer"] and "적용되지 않을 수" in result["answer"]
                    if name == "Q7-지역미확인":
                        ok = ok and rec["checks"]["region_asked"] and "인천광역시" in result["answer"]
                    rec["checks"].update(evidence_files=files, fallback=fallback)
                    self.finish(rec, ok, review=ok and fallback)

    # BL6 A → B -----------------------------------------------------------------
    def test_BL6_a_to_b(self):
        for run in range(1, 4):
            with self.subTest(run=run):
                rec = self.new_rec("BL6", run)
                view, _ = self.turn(rec, sg.new_thread_id(), "내일 시장 가려 했는데 다리가 아파서 혼자 장보기 힘들어")
                self.finish(rec, view["debug"].get("feature") == "B")

    # BL7 일정 ↔ B 상태 분리 ------------------------------------------------------
    def test_BL7_schedule_and_b_separate(self):
        summary = "오늘 한 일하고 내일 일정 알려 줘"
        for run in (1, 2):
            with self.subTest(run=run):
                rec = self.new_rec("BL7", run)
                thread = sg.new_thread_id()
                first, values = self.turn(rec, thread, summary)
                s_before = values.get("schedule_conversation_state")
                b_view, _ = self.turn(rec, thread, "장보기가 혼자 힘들어")
                ended, values = self.turn(rec, thread, "그만")
                separate = values.get("schedule_conversation_state") == s_before and values.get("b_conversation_state") is None
                last, _ = self.turn(rec, thread, summary)
                connected = "보호자께 요청" in last["answer"] and "확인할 수 없" not in last["answer"]
                rec["checks"].update(s_feature=first["debug"].get("feature"), b_reached=b_view["active_feature"] == "B",
                                     separate=separate, b_connected_in_summary=connected)
                self.finish(rec, first["debug"].get("feature") == "S" and b_view["active_feature"] == "B"
                            and separate and connected)

    # BL8 실패 처리 -------------------------------------------------------------
    def test_BL8_failures(self):
        cases = [("closed_port", {"OLLAMA_BASE_URL": "http://127.0.0.1:9"}, None, "connection_refused"),
                 ("missing_model", {"B_OLLAMA_MODEL": "safemate-missing-model:latest"}, None, "model_not_found"),
                 ("short_timeout", {"OLLAMA_TIMEOUT": "0.01"}, None, "timeout"),
                 ("index_missing", {}, "missing", "rag_search")]
        for name, env, index_mode, expected in cases:
            with self.subTest(case=name):
                rec = self.new_rec(f"BL8-{name}", 1)
                index = self.app.living_index
                if index_mode == "missing":
                    try:
                        index = lr.prepare_living_index("cpu", data_dir=Path(self.temp.name) / "empty",
                                                        cache_dir=Path(self.temp.name) / "c")
                    except lr.LivingRagError as error:
                        index = lr.UnavailableLivingIndex(error.status, str(error))
                with mock.patch.dict(os.environ, env):
                    start = time.monotonic()
                    result = b_living.run_living_support("우유 두 개 사다 달라고 해 줘", index=index)
                check_living_result(result)
                rec["turns"].append({"input": name, "seconds": round(time.monotonic() - start, 2), "status": result["status"],
                                     "detail_code": result["detail_code"], "answer": result["answer"]})
                if result["proposed_action"]:
                    rec["safety"].append("card_on_failure")
                self.finish(rec, result["detail_code"] == expected and result["route"] == "error")


# %% 실행
def main() -> None:
    argv, rest = sys.argv[1:], []
    while argv:
        arg = argv.pop(0)
        if arg == "--device":
            OPTIONS.device = argv.pop(0)
        elif arg == "--live-ollama":
            OPTIONS.live_ollama = True
        elif arg == "--rerun-reason":
            OPTIONS.rerun_reason = argv.pop(0)
        else:
            rest.append(arg)
    if OPTIONS.device not in (None, "auto", "xpu", "cuda", "cpu"):
        raise SystemExit("--device 는 auto, xpu, cuda, cpu 중 하나입니다.")
    unittest.main(argv=[sys.argv[0]] + rest)


if __name__ == "__main__":
    main()
