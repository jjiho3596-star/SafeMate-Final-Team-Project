"""SafeMate 7단계 디자인 미리보기용 가짜 화면 모델 (app.py --ui-preview 전용)

핵심 요약
- 백엔드를 시작하지 않고 화면 모양만 확인하는 고정 예시 데이터다. 실제 시연 경로(app.py 기본 실행)에서는 쓰지 않는다.
- 상태줄에 '디자인 미리보기 · 백엔드 미연결 · 가상 데이터'가 항상 표시되고, 보내기·승인 버튼은 아무것도 실행하지 않는다.
- 문장·숫자는 실제 백엔드가 만드는 형식을 흉내 낸 것이며 실제 답변·예보·기록이 아니다.
- 승인 카드의 구조화 값(change·items·message·facts)은 7-5에서 백엔드가 승인 대기 제안의 payload에서 읽어 줄 때만 표시된다는
  가정의 예시다. 화면은 이 값을 스스로 만들지 않는다.
"""

# %% 공통 라이브러리
from __future__ import annotations

import copy
from typing import Any, Iterator

from safemate_ui import PREVIEW_BLOCKED

# %% 1. 예시 상태 조각 (일반 사용자 상태줄은 쉬운 말만, 장치·모델은 개발자 정보로)
STATUS_OK = {"level": "ok", "text": ""}
STATUS_PARTIAL = {"level": "partial", "text": "AI 답변 서버에 연결하지 못했어요. 잠시 뒤 다시 시도해 주세요."}
STATUS_DOWN = {"level": "unavailable", "text": "프로그램을 준비하지 못했어요. 진행을 돕는 분께 알려 주세요."}

ANSWER_1 = ("오늘은 따뜻하게 입고 외출하세요. 오후 3시 인천은 쌀쌀하지만 비 소식은 없어요. "
            "장갑과 목도리를 챙기고, 해가 지기 전에 돌아오시는 것을 권해요.\n\n"
            "[공식 안전 안내] (검색된 문서의 원문을 그대로 옮겼어요)\n"
            "• “외출 시에는 모자·장갑·목도리 등으로 보온에 유의합니다.”\n"
            "  (출처: 경기도, 「한파 대비 국민행동요령(예시)」 PDF 2면)\n\n"
            "[확인한 예보] (조회한 예보 값을 그대로 옮겼어요)\n"
            "• 인천 11월 30일 15시~16시: 기온 4.1°C, 체감온도 0.8°C, 풍속 3.2m/s, 한 시간 강수량 0mm, 강수확률 0%\n"
            "(예보 출처: Open-Meteo · 인천 오늘 15시 구간)")
# 백엔드가 구조화된 예보 값(last_result.weather)을 줄 때만 표시하는 한 줄 요약의 예시
FACTS_1 = {"title": "오후 3시 인천 예보", "items": [["기온", "4.1°C"], ["체감", "0.8°C"], ["바람", "3.2m/s"], ["강수확률", "0%"]]}
CHAT = [
    {"role": "user", "kind": "answer", "text": "오늘 오후 3시에 인천 시장에 다녀와도 될까요?"},
    {"role": "assistant", "kind": "answer", "text": ANSWER_1, "ref": "ev-1", "evidence_count": 2, "facts": FACTS_1},
    {"role": "user", "kind": "answer", "text": "시장 가는 시간 좀 바꿔 줘"},
    {"role": "assistant", "kind": "answer", "text": "어느 시각으로 바꿀까요? 지금 ‘시장 장보기’는 내일 오후 2시예요."},
    {"role": "user", "kind": "answer", "text": "오후 다섯 시쯤"},
    {"role": "assistant", "kind": "answer",
     "text": "내일 오후 4시에 ‘복지관 방문’이 있어 오후 5시로 옮기는 것을 제안해요. 아래 확인 카드에서 결정해 주세요."},
]
LATEST_EV = {"ref": "ev-1", "count": 2}

CARD_SCHEDULE = {"action_id": "preview-card-1", "type": "update_schedule", "title": "일정 변경 확인",
                 "summary": "‘시장 장보기’를 내일 오후 5시로 바꿀까요?",
                 "preview": "[변경] 시장 장보기: 12월 1일 오후 2시~오후 3시 → 12월 1일 오후 5시~오후 6시\n소요 시간 60분\n"
                            "다른 일정과 겹치지 않음 (저장 직전에 다시 확인)\n이유: 사용자 요청",
                 "change": {"before": {"when": "12월 1일 (화) 오후 2:00–3:00", "title": "시장 장보기"},
                            "after": {"when": "12월 1일 (화) 오후 5:00–6:00", "title": "시장 장보기"}},
                 "facts": ["소요 시간 60분", "다른 일정과 겹치지 않음 (저장 직전에 다시 확인)", "이유: 사용자 요청"],
                 "approve_label": "변경하기", "reject_label": "그대로 두기", "mock": False}
HELP_MESSAGE = "장보기가 어려워 우유 1개, 계란 1판이 필요합니다. 시간 되실 때 도와주세요."
CARD_HELP = {"action_id": "preview-card-2", "type": "request_caregiver_help", "title": "도움 요청 확인",
             "summary": "보호자에게 장보기 도움을 요청할까요?", "preview": HELP_MESSAGE,
             "items": [{"name": "우유", "quantity": 1, "unit": "개"}, {"name": "계란", "quantity": 1, "unit": "판"}],
             "message": HELP_MESSAGE, "approve_label": "도움 요청 기록하기", "reject_label": "요청하지 않기", "mock": True}
CARD_PLAIN = {**CARD_SCHEDULE, "change": None, "facts": None}

PANEL_SCHEDULE_TODAY = {"kind": "schedule", "day": "오늘", "day_label": "오늘 · 11월 30일 (월)", "status": "ok", "items": [
    {"time": "오전 8:00–8:30", "title": "아침 산책", "state": "완료", "locked": False, "place": "인천"}],
    "basis": "기준: 한국 시각 11월 30일 오후 3:10"}
PANEL_SCHEDULE_TOMORROW = {"kind": "schedule", "day": "내일", "day_label": "내일 · 12월 1일 (화)", "status": "ok", "items": [
    {"time": "오후 2:00–3:00", "title": "시장 장보기", "state": "예정", "locked": False, "place": "인천"},
    {"time": "오후 4:00–5:00", "title": "복지관 방문", "state": "예정", "locked": True, "place": "인천"}],
    "basis": "기준: 한국 시각 11월 30일 오후 3:10"}
PANEL_SCHEDULE = PANEL_SCHEDULE_TOMORROW   # 미리보기 상태 '내 일정 패널'의 첫 표시(내일)
SCHEDULE_BY_DAY = {"오늘": PANEL_SCHEDULE_TODAY, "내일": PANEL_SCHEDULE_TOMORROW}
PANEL_RECORDS = {"kind": "records", "status": "ok", "skipped": 0, "items": [
    {"when": "11월 30일 오후 3:12", "items": "우유 1개, 계란 1판", "message": HELP_MESSAGE}]}
PANEL_EVIDENCE = {"kind": "evidence", "answer_label": "오후 3:05 답변 · “오늘 오후 3시 인천은 기온 4.1°C…”",
                  "weather": {"city": "인천", "date_label": "오늘 11월 30일", "label": "오후 3시 출발",
                              "times": ["15:00", "16:00"],
                              "fields": [["기온", ["4.1°C", "3.6°C"]], ["체감온도", ["0.8°C", "0.1°C"]],
                                         ["풍속", ["3.2m/s", "3.5m/s"]], ["한 시간 강수량", ["0.0mm", "0.0mm"]],
                                         ["강수확률", ["0%", "정보 없음"]]],
                              "missing_note": "16시 강수확률은 예보에 값이 없어 ‘정보 없음’으로 표시했어요. (0%와 다름)",
                              "source": "Open-Meteo (CC BY 4.0)", "fetched_at": "오후 3:05"},
                  "docs": [{"title": "한파 대비 국민행동요령(예시)", "publisher": "경기도", "page": 2, "url": "https://www.gg.go.kr/",
                            "excerpt": "외출 시에는 모자·장갑·목도리 등으로 보온에 유의하고 기상정보를 확인합니다.",
                            "region": None, "doc_type_text": None},
                           {"title": "전국푸드뱅크 이용 안내", "publisher": "전국푸드뱅크", "page": 1,
                            "url": "https://foodbank1377.org/guide/useInfo.do",
                            "excerpt": "푸드뱅크는 기부받은 식품과 생활용품을 저소득층에 전달합니다.",
                            "region": "전국", "doc_type_text": "공식 웹 안내 기반 요약본(기관 발행 원본 아님)"}]}
PANEL_GUIDE = {"kind": "guide"}
DEV = {"note": "미리보기 예시 값입니다. 실제 측정값이 아니에요.",
       "groups": [{"title": "모델", "rows": [("LLM 모델", "qwen2.5:3b"), ("LLM 호출 수", 2)]},
                  {"title": "실행 환경", "rows": [("임베딩 장치", "요청 auto → xpu"), ("Ollama 추론 장치", "미확인"),
                                               ("백엔드 연결", "미연결 (디자인 미리보기)")]},
                  {"title": "이번 턴 처리", "rows": [("기능 분기", "A (외출·날씨)"), ("경로(route)", "outing_advice"),
                                                ("상태", "ok"), ("날씨 조회 수", 1), ("RAG 검색 수", 1),
                                                ("처리 시간", "6.4초")]}],
       "trace": ["ollama_chat · 이해(understanding) · ok", "resolve_city_coordinates · ok (city=인천)",
                 "get_outing_weather · ok", "search_safety_guidance · ok (topic=한파)", "ollama_chat · 답변(answer) · ok"]}


# %% 2. 미리보기 상태 목록 (선택 상자 이름 → 화면 모델)
def _vm(**kw: Any) -> dict[str, Any]:
    base = {"session_id": "preview", "token": "preview", "rev": 0, "status": STATUS_OK, "messages": [], "notice": None,
            "card": None, "can_end_consultation": False, "busy": False, "input_text": None, "panel": None, "dev": DEV,
            "latest_evidence": None}
    base.update(kw)
    return base


LONG = ("이 답변은 긴 문장과 긴 주소가 화면을 넘지 않는지 보기 위한 예시예요. " * 4 +
        "\nhttps://www.incheon.go.kr/welfare/WE010309?아주긴주소확인용매개변수=값값값값값값값값값값값값값값값값값값")
HELP_CHAT = [{"role": "user", "kind": "answer", "text": "장보기가 힘들어요."},
             {"role": "assistant", "kind": "answer", "text": "어떤 물건이 얼마나 필요하세요?"},
             {"role": "user", "kind": "answer", "text": "우유 하나, 계란 한 판"},
             {"role": "assistant", "kind": "answer", "ref": "ev-2", "evidence_count": 1,
              "text": "보호자께 보낼 요청 문장을 만들었어요. 실제로 연락하지 않고 모의 기록만 남겨요."}]
PREVIEW_STATES: dict[str, dict[str, Any]] = {
    "첫 화면": _vm(),
    "일반 대화": _vm(messages=CHAT[:2] + [{"role": "user", "kind": "answer", "text": "긴 답변도 보여 줘"},
                                       {"role": "assistant", "kind": "answer", "text": LONG}],
                    latest_evidence=None),
    "답변 대기": _vm(messages=CHAT[:2] + [{"role": "user", "kind": "answer", "text": "내일 오전에 병원 가는 길 괜찮을까요?"},
                                       {"role": "assistant", "kind": "waiting",
                                        "text": "답변을 준비하고 있어요. 처음 답변이나 복잡한 질문은 1분 가까이 걸릴 수 있어요."}],
                    busy=True),
    "일정 변경 승인 카드": _vm(messages=CHAT, card=CARD_SCHEDULE, latest_evidence=None),
    "일정 카드(구조화 정보 없음)": _vm(messages=CHAT, card=CARD_PLAIN),
    "도움 요청 승인 카드": _vm(messages=HELP_CHAT, card=CARD_HELP, latest_evidence={"ref": "ev-2", "count": 1}),
    "B 추가 질문 중": _vm(messages=HELP_CHAT[:2], can_end_consultation=True),
    "출처(답변 근거) 패널": _vm(messages=CHAT[:2], panel=PANEL_EVIDENCE, latest_evidence=LATEST_EV),
    "내 일정 패널": _vm(messages=CHAT[:2], panel=PANEL_SCHEDULE, latest_evidence=LATEST_EV),
    "도움 요청 기록 패널": _vm(messages=CHAT[:2], panel=PANEL_RECORDS, latest_evidence=LATEST_EV),
    "사용 안내 패널": _vm(messages=CHAT[:2], panel=PANEL_GUIDE, latest_evidence=LATEST_EV),
    "결과 반영(승인 후)": _vm(messages=CHAT + [{"role": "user", "kind": "decision", "text": "변경하기"},
                                        {"role": "assistant", "kind": "answer",
                                         "text": "‘시장 장보기’ 일정을 내일 오후 5시로 바꿔 저장했어요."}],
                         panel=PANEL_SCHEDULE),
    "오류 답변": _vm(messages=CHAT[:2] + [{"role": "user", "kind": "answer", "text": "내일 날씨는?"},
                                       {"role": "assistant", "kind": "error",
                                        "text": "지금은 답변을 만들 수 없어요. 잠시 후 다시 말씀해 주세요."}],
                    notice="보낸 문장은 입력창에 남겨 두었어요. 고쳐서 다시 보낼 수 있어요.", input_text="내일 날씨는?",
                    latest_evidence=LATEST_EV),
    "입력 안내(빈 입력)": _vm(messages=CHAT, card=CARD_SCHEDULE, notice="보낼 내용을 입력해 주세요. 확인 카드는 그대로 있어요."),
    # 실제 화면(ui_client)의 시간 초과 안내와 같은 문장: 카드·확인 버튼·두 줄 안내가 함께 보이는 가장 빽빽한 화면
    "결과 미확인(확인 버튼)": _vm(messages=HELP_CHAT, card=CARD_HELP, busy=True, token="", needs_refresh=True,
                           notice="결과를 아직 받지 못했어요(결과 미확인). 같은 요청을 다시 보내지 않았어요. "
                                  "잠시 뒤 ‘처리 결과 확인’을 누르면 실제 상태를 볼 수 있어요."),
    "일부 기능 제한": _vm(status=STATUS_PARTIAL),
    "실행할 수 없음": _vm(status=STATUS_DOWN),
}


# %% 3. 미리보기 컨트롤러: 어떤 백엔드 작업도 하지 않는다
class PreviewController:
    """build_ui가 부르는 함수 모양만 맞춘 가짜 컨트롤러"""

    def _blocked(self) -> dict[str, Any]:
        return _vm(notice=PREVIEW_BLOCKED)

    def open_session(self, request: Any = None) -> tuple[str, dict[str, Any]]:
        """주소 뒤에 ?state=상태이름 을 붙이면 그 미리보기 상태로 연다(스크린샷용). 없으면 첫 화면."""
        params = getattr(request, "query_params", None) or {}
        name = params.get("state") if hasattr(params, "get") else None
        return "preview", copy.deepcopy(PREVIEW_STATES.get(name or "", PREVIEW_STATES["첫 화면"]))

    def send(self, session: str, token: str, text: str) -> Iterator[dict[str, Any]]:
        yield _vm(notice=PREVIEW_BLOCKED, input_text=text)

    def press(self, session: str, token: str, action_id: str, decision: str) -> dict[str, Any]:
        return self._blocked()

    def end_consultation(self, session: str, token: str) -> dict[str, Any]:
        return self._blocked()

    def new_conversation(self, session: str, token: str) -> dict[str, Any]:
        return copy.deepcopy(PREVIEW_STATES["첫 화면"])

    def reset_demo(self, session: str, token: str) -> dict[str, Any]:
        return self._blocked()

    def panel(self, session: str, kind: str, day: str | None = None, ref: str | None = None) -> dict[str, Any]:
        """요청한 패널을 돌려준다. 일정은 요청한 날짜(day)의 패널을 돌려줘야 화면의 오늘·내일 선택과 내용이 일치한다."""
        if kind == "schedule":
            return copy.deepcopy(SCHEDULE_BY_DAY.get(day or "오늘", PANEL_SCHEDULE_TODAY))
        panels = {"records": PANEL_RECORDS, "evidence": PANEL_EVIDENCE, "guide": PANEL_GUIDE}
        return copy.deepcopy(panels.get(kind, PANEL_GUIDE))
