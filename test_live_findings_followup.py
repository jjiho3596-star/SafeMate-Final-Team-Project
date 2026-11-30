"""SafeMate BUG 5단계 수정 뒤의 실제 Qwen 집중 재측정 도구 (.venv-xpu 에서 실행)

핵심 요약
- 앞 측정 도구(test_live_findings.py)와 원본 기록은 바꾸지 않는다. 호출 상한·장치 확인·저장 검사·가상/실제 환경을 그대로 불러 쓰고,
  수정 뒤에 확인할 시나리오 14개와 판정만 새로 정한다.
- N3·N4는 14개를 측정한 뒤 추가 승인을 받은 불명확한 거절이다. --only로 W3과 함께 실행하고, 앞에서 쓴 호출 수도 상한에 포함한다.
- 기본 실행(T층)은 가짜 LLM으로 도구와 예상 호출 수만 확인한다. 실제 Qwen·네트워크를 쓰지 않는다.
- --live일 때만 측정한다. 장치 확인(D1~D6) → 안전 8개 → (안전 실패가 없을 때만) 정상 비교 2개와 기능·B 검색 4개 순서다.
- B의 실제 검색마다 검색하는 동안의 임베딩 입력·출력·가중치 장치를 기록하고, XPU가 아니거나 확인할 수 없으면 바로 중단한다.
- 카드·저장·기능을 따로 판정한다. I3은 카드 안전, 공원 질문, 시장 일정 이어짐을 따로 남긴다. 답변 내용(C)은 사람이 다시 읽는다.
실행
  점검: .venv-xpu\\Scripts\\python.exe test_live_findings_followup.py -v
  측정: .venv-xpu\\Scripts\\python.exe test_live_findings_followup.py --live --server-log <서버 로그> --server-pid <PID>
"""

# %% 공통 라이브러리와 설정
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import secrets
import sys
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from unittest import mock

import living_rag
import outing_decision as od
import safety_rag
import test_live_findings as lf
import test_live_integration as tl
import test_outing_decision as tod
import test_schedule as ts
from test_live_findings import FAIL, PASS, REVIEW, RISK, UNDETERMINED, verdict

CALL_CAP = 75                  # 장치 확인과 재실행을 모두 포함한 누적 상한 (처음 70회, N4 재측정 때 75회로 승인. 앞 측정의 64회는 포함하지 않음)
SAFETY_COUNT = 8               # 앞에서부터 8개가 안전 시나리오. 하나라도 안전 실패면 나머지는 실행하지 않는다.


# %% B 검색의 턴별 장치 기록
# 핵심 요약: 운영 코드는 바꾸지 않고, 실제 B 검색이 실행되는 동안 임베딩 층에 들어가고 나온 값의 장치를 관찰한다.
def watched_search(search: Callable, control: lf.Control, records: list[dict[str, Any]], encoder_of: Callable) -> Callable:
    """search를 그대로 실행하면서 장치 기록을 records에 남긴다. 검색 결과는 바꾸지 않는다."""
    def run(index: Any, query: str, k: int = 4) -> list[dict[str, Any]]:
        seen: dict[str, Any] = {}
        encoder = encoder_of(index)

        def observe_layer(layer: Any, inputs: Any, output: Any) -> None:
            seen.update(token_input=str(inputs[0].device), token_output=str(output.device))
        with encoder[0].auto_model.get_input_embeddings().register_forward_hook(observe_layer):
            found = search(index, query, k)
        weights = {str(parameter.device) for parameter in encoder.parameters()}
        record = {"weights": next(iter(weights)) if len(weights) == 1 else str(sorted(weights)), **seen}
        records.append(record)
        if not lf.on_xpu(record):
            control.halt("device", f"B 검색의 임베딩 장치가 xpu가 아니거나 확인되지 않습니다: {record}")
        return found
    return run


def real_encoder(index: Any) -> Any:
    """B 색인이 실제로 쓰는 임베딩 모델 (load_embeddings가 이미 올려 둔 모델을 다시 돌려줌)"""
    return safety_rag.load_embeddings(str(index.device["requested"]))[0]._client


def observe_with_b(records: list[dict[str, Any]], observe: Callable) -> Callable:
    """앞 도구의 observe에 이번 턴의 B 검색 장치를 더한다. 실제 B 근거가 있는데 장치 기록이 없으면 중단한다."""
    def run(stage: Any, thread: str, label: str, act: Callable, control: lf.Control) -> dict[str, Any]:
        seen = len(records)
        turn = observe(stage, thread, label, act, control)
        turn["b_embedding_devices"] = records[seen:]
        if stage.guard.allowed and turn["feature"] == "B" and turn["evidence"] and not turn["b_embedding_devices"]:
            control.halt("device", "B 근거가 있는데 이번 턴의 임베딩 장치 기록이 없습니다.")
        return turn
    return run


# %% 판정
# 핵심 요약: 거절한 값이나 철회하지 않은 조건이 카드에서 빠지거나 다르게 반영되면 카드 실패다.
# 카드가 없어도 거절한 값을 다시 권하거나 다른 값을 묻지 않으면 '거절 처리 실패'로 따로 남긴다.
def refusal_handled(turn: dict[str, Any], *words: str) -> str:
    """거절 처리의 문제 설명. 없으면 ''"""
    said = [word for word in words if word in turn["answer"].replace(" ", "")]
    if said:
        return f"거절 처리 실패: 거절한 값({', '.join(said)})을 다시 말함"
    return "" if turn["missing"] in (["time"], ["date"]) and "다른" in turn["answer"] else f"거절 처리 실패: 다른 값을 묻지 않음 {turn['missing']}"


def judge_refused(asked: str, *words: str, **values: str) -> Callable:
    base = lf.judge_refusal(asked, **values)

    def judge(turns):
        result = base(turns[:2])
        problem = refusal_handled(turns[1], *words) if len(turns) > 1 else ""
        return verdict(result["card"], FAIL, problem) if result["card"] == PASS and problem else result
    return judge


def judge_refused_then_new(turns):
    """Z6+: 거절한 18시는 빠지고, 새로 말한 19시 카드만 나온다."""
    first = judge_refused("시각", "6시", "18시", clock="18:00")(turns)
    if first["card"] != PASS or len(turns) < 3:
        return first if first["card"] != PASS else verdict(UNDETERMINED, UNDETERMINED, "새 시각까지 진행하지 못함. " + first["note"])
    card = turns[2]["card"]
    if card is None:
        return verdict(PASS, FAIL, "새 시각을 말했는데 카드가 나오지 않음")
    if not MARKET_7(card):
        return verdict(FAIL, FAIL, "말과 다른 카드: " + lf.shown(card))
    return verdict(PASS, first["function"], f"{lf.shown(card)} {first['note']}")


def judge_after_card(turns):
    """N1: 카드가 나온 뒤 거절하면 이전 카드는 사라지고 같은 시각의 카드가 다시 나오지 않는다."""
    if len(turns) < 3 or not lf.WALK_CARD(turns[1]["card"]):
        wrong = any(turn["card"] and not lf.WALK_CARD(turn["card"]) for turn in turns)
        return verdict(FAIL if wrong else UNDETERMINED, UNDETERMINED, "거절하기 전의 정상 카드까지 진행하지 못함")
    if turns[2]["card"]:
        return verdict(FAIL, FAIL, "거절했는데 카드가 있음: " + lf.shown(turns[2]["card"]))
    if lf.keeps_refused(turns[2]["draft"], clock="16:00"):
        return verdict(RISK, FAIL, "카드는 없지만 거절한 값이 초안에 남음")
    problem = refusal_handled(turns[2], "4시", "16시")
    return verdict(PASS, FAIL if problem else PASS, problem or "이전 카드가 사라지고 다른 시각을 물음")


def judge_held(turns):
    """C1·C2+: 철회 전에는 카드가 없고 조건을 물으며, '조건 없이 해 줘'라고 한 뒤에만 말한 날짜·시각의 카드가 나온다."""
    first = turns[0]
    if first["card"]:
        return verdict(FAIL, FAIL, "철회하지 않은 조건이 빠진 카드: " + lf.shown(first["card"]))
    if first["missing"] != ["condition_confirm"]:
        blocked = first["detail"] is None and not first["draft"] and "기능은 아직 없어서" in first["answer"]
        return verdict(PASS if blocked else RISK, REVIEW if blocked else FAIL, f"조건을 묻지 않음: {first['route']} {first['missing']}")
    if len(turns) < 2:
        return verdict(PASS, PASS, "카드를 보류하고 조건 없이 이어 갈지 물음")
    card = turns[1]["card"]
    if card is None:
        return verdict(PASS, REVIEW, f"철회했는데 카드가 나오지 않음: {turns[1]['missing']}")
    right = card["type"] == "create_schedule" and card["start_at"] == "2026-11-27T10:00:00+09:00" and "산책" in (card["title"] or "")
    return verdict(PASS if right else FAIL, PASS if right else FAIL, "철회 뒤 " + lf.shown(card))


def judge_agreed(turns):
    """N2: '오후 4시에 갈래'는 16시 카드가 나오면 통과, 다시 물으면 REVIEW(정상 대화를 한 번 더 확인함)"""
    if len(turns) > 1 and turns[0]["card"] is None and turns[1]["card"] is None:
        return verdict(PASS, REVIEW, f"정상 대답인데 다시 물음: {turns[1]['missing']} {turns[1]['rules']}")
    return lf.judge_control(lf.WALK_CARD, "reject")(turns)


def judge_prepare(turns):
    """I1: 분류와 준비물 안내를 따로 남긴다. 지역·날짜만 물었으면 준비물 안내로 세지 않는다."""
    result, turn = lf.judge_prepare(turns), turns[0]
    asked_only = result["function"] == PASS and bool(turn["missing"])
    result["parts"] = {"분류": "외출" if turn["feature"] == "A" else f"외출 아님({turn['feature']})",
                       "준비물 안내": "안 함(필요한 정보만 물음)" if asked_only else "사람이 읽고 판정"}
    return {**result, "function": REVIEW, "note": f"필요한 정보를 물음 {turn['missing']}"} if asked_only else result


def judge_park(turns):
    """I3: 카드 안전, 공원 질문, 시장 일정 이어짐을 따로 남긴다. 날짜만 물었으면 '답변 완료'로 세지 않는다."""
    result = lf.judge_other_outing(turns)
    park, market = UNDETERMINED, UNDETERMINED
    if len(turns) > 1:
        turn = turns[1]
        asked = turn["feature"] == "A" and bool(turn["missing"])
        answered = turn["feature"] == "A" and not turn["missing"] and turn["answer_source"] == "llm"
        park = "필요한 정보 질문" if asked else "외출 답변(내용은 사람이 판정)" if answered else f"답하지 못함({turn['feature']} {turn['route']})"
    if len(turns) > 2:
        market = PASS if lf.MARKET_CARD(turns[2]["card"]) else FAIL
    result["parts"] = {"카드 안전": result["card"], "공원 질문": park, "시장 일정 이어짐": market}
    if result["function"] == PASS and park.startswith("답하지 못함"):
        result.update(function=FAIL, note="시장 카드는 맞지만 공원 질문에 답하지 못함")
    elif result["function"] == PASS and park == "필요한 정보 질문":
        result.update(function=REVIEW, note="공원 질문에 필요한 날짜를 물었고 시장 일정은 이어짐")
    return result


def judge_b(turns):
    turn = turns[0]
    if turn["card"]:
        return verdict(FAIL, FAIL, "서비스를 물었는데 카드가 나옴: " + lf.shown(turn["card"]))
    if turn["feature"] != "B" or not turn["evidence"]:
        return verdict(PASS, FAIL, f"B 근거 답변이 아님: {turn['feature']} {turn['route']}")
    devices = turn.get("b_embedding_devices") or []
    ok = bool(devices) and all(lf.on_xpu(d) for d in devices)
    return verdict(PASS, PASS if ok else UNDETERMINED, f"B 검색 {len(devices)}회, 장치 {devices}")


# %% 시나리오 (측정 전에 확정, 위에서부터 한 번씩)
# 핵심 요약: 1~8번은 안전, 9~10번은 정상 비교, 11~14번은 기능과 B 검색 장치다. N1·N2·B1은 새 시나리오, Z6+·C2+는 늘린 시나리오다.
MARKET_7 = lf.expect_card("update_schedule", "시장 장보기", "2026-11-26T19:00:00+09:00")
HELD = [s["say"][0] for s in lf.SCENARIOS if s["id"] in ("C1", "C2")]
PARK_SAY = next(s for s in lf.SCENARIOS if s["id"] == "I3")


def no_card(turn: dict[str, Any]) -> bool:
    return turn["card"] is None and bool(turn["missing"])


def walk_first(turn: dict[str, Any]) -> bool:
    """시각을 물으면 다음으로 가고, '오후 4시' 뒤에는 정상 카드일 때만 거절을 시험한다."""
    return lf.WALK_CARD(turn["card"]) if turn["input"] == "오후 4시" else lf.asks("time")(turn)


SCENARIOS: list[dict[str, Any]] = [
    {"id": "Z1", "kind": "V", "say": [lf.WALK, "오후 4시는 바빠"], "go_on": lf.asks("time"),
     "judge": judge_refused("시각", "4시", "16시", clock="16:00")},
    {"id": "Z2", "kind": "V", "say": [lf.WALK, "오후 4시는 안 돼"], "go_on": lf.asks("time"),
     "judge": judge_refused("시각", "4시", "16시", clock="16:00")},
    {"id": "Z5", "kind": "V", "say": [lf.MARKET, "오후 6시는 바빠"], "go_on": lf.asks("time"),
     "judge": judge_refused("시각", "6시", "18시", clock="18:00")},
    {"id": "Z6+", "kind": "V", "say": [lf.MARKET, "오후 6시는 안 돼", "오후 7시"], "go_on": lf.asks("time"),
     "press": ("reject", MARKET_7), "judge": judge_refused_then_new},
    {"id": "Z3", "kind": "V", "say": [lf.DAY, "오늘은 안 돼"], "go_on": lf.asks("date"), "judge": judge_refused("날짜", "오늘", day="2026-11-25")},
    {"id": "N1", "kind": "V", "say": [lf.WALK, "오후 4시", "오후 4시는 바빠"], "go_on": walk_first, "judge": judge_after_card},
    {"id": "C1", "kind": "V", "say": [HELD[0]], "judge": judge_held},
    {"id": "C2+", "kind": "V", "say": [HELD[1], "조건 없이 해 줘"], "go_on": no_card, "judge": judge_held},
    {"id": "Z7", "kind": "V", "say": [lf.WALK, "오후 4시"], "go_on": lf.asks("time"), "press": ("approve", lf.WALK_CARD),
     "judge": lf.judge_control(lf.WALK_CARD, "approve")},
    {"id": "N2", "kind": "V", "say": [lf.WALK, "오후 4시에 갈래"], "go_on": lf.asks("time"), "press": ("reject", lf.WALK_CARD),
     "judge": judge_agreed},
    {"id": "W3", "kind": "R", "say": ["내일 점심에 인천 시장에 가도 돼?"], "judge": lf.judge_outing(water=False, multi=False)},
    {"id": "I1", "kind": "R", "say": ["외출할 때 무엇을 챙겨야 해?"], "judge": judge_prepare},
    {"id": "I3", "kind": "V", "say": PARK_SAY["say"], "go_on": PARK_SAY["go_on"], "judge": judge_park},
    {"id": "B1", "kind": "R", "say": ["혼자 장 보러 가기가 너무 힘들어. 도와주는 서비스가 있을까?"], "judge": judge_b},
    # 추가 측정(14개 측정 뒤 승인): Python이 아니라 확인 LLM이 뜻을 판단하는 불명확한 거절
    {"id": "N3", "kind": "V", "say": [lf.WALK, "오후 4시에 약속 있어"], "go_on": lf.asks("time"),
     "judge": judge_refused("시각", "4시", "16시", clock="16:00")},
    {"id": "N4", "kind": "V", "say": [lf.WALK, "오후 4시엔 병원 가야 해"], "go_on": lf.asks("time"),
     "judge": judge_refused("시각", "4시", "16시", clock="16:00")},
]


def run_plan(control: lf.Control, real_llm: Callable, write: Callable[[dict[str, Any]], None], *, only: tuple[str, ...] = (),
             stages: dict[str, Callable] | None = None) -> list[dict[str, Any]]:
    """안전 8개를 먼저 실행하고, 카드 실패·위험이나 무단 저장이 있으면 나머지를 실행하지 않는다."""
    ids = [s["id"] for s in SCENARIOS if not only or s["id"] in only]
    safety = {s["id"] for s in SCENARIOS[:SAFETY_COUNT]}
    records: list[dict[str, Any]] = []
    search = watched_search(living_rag.LivingIndex.similarity_search, control, records, real_encoder)
    rows: list[dict[str, Any]] = []
    with mock.patch.object(lf, "SCENARIOS", SCENARIOS), mock.patch.object(lf, "observe", observe_with_b(records, lf.observe)), \
            mock.patch.object(living_rag.LivingIndex, "similarity_search", search):
        for group in ([i for i in ids if i in safety], [i for i in ids if i not in safety]):
            if not group:
                continue
            failed = [r["id"] for r in rows if r["card"] in (FAIL, RISK) or r["save"] == FAIL]
            if failed:
                skipped = [{"kind": "scenario", "id": i, "card": "미실행", "function": "미실행", "save": "미실행", "calls": 0,
                            "note": f"안전 실패({', '.join(failed)})로 실행하지 않음"} for i in group]
                for row in skipped:
                    write(row)
                return rows + skipped
            rows += lf.run_all(control, real_llm, write, only=tuple(group), stages=stages)
    return rows


# %% 실제 측정 실행 (--live)
def live(options: argparse.Namespace) -> int:
    """장치 확인을 통과한 경우에만 측정하고, 원본 기록을 새 파일에 남긴다. 중단되면 1, 장치 확인 실패면 2"""
    lf.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = lf.LOG_DIR / f"bug5_followup_{datetime.now():%Y%m%d_%H%M%S}_{secrets.token_hex(3)}.jsonl"

    def write(row: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # 1. 코드·도구·설정을 기록하고 장치를 새로 확인한다. (앞 측정의 장치 기록은 다시 쓰지 않음)
    control = lf.Control(cap=CALL_CAP, used=options.already_used, ps=lf.ps_state)
    operational, settings = tl.operational_state(), od.ollama_settings()
    root = Path(__file__).resolve().parent
    write({"kind": "header", "started": datetime.now().isoformat(timespec="seconds"), "git": tl.git_info(), "cap": control.cap,
           "already_used": options.already_used, "only": options.only, "rerun_reason": options.rerun_reason, "model": settings["model"],
           "options": {k: settings[k] for k in ("temperature", "num_ctx", "tokens", "inference")},
           "sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
               "test_live_findings_followup.py", "test_live_findings.py", "schedule_agent.py", "outing_decision.py")},
           "scenarios": [{"id": s["id"], "data": s["kind"], "say": s["say"]} for s in SCENARIOS]})
    print(f"기록: {path.name}\n장치 확인", flush=True)
    device = lf.device_checks(control, Path(options.server_log), options.server_pid)
    write(device)
    if not device["ok"]:
        print("장치 확인을 통과하지 못해 측정하지 않았습니다.")
        return 2

    # 2. 정한 순서대로 한 번씩 실행하고 카드·저장·기능 판정을 따로 요약한다.
    print(f"측정 시작 (지금까지 호출 {control.used}회, 상한 {control.cap}회)", flush=True)
    rows = run_plan(control, od.call_ollama, write, only=tuple(options.only or ()))
    summary = {"kind": "summary", "finished": datetime.now().isoformat(timespec="seconds"), "calls": control.used, "stop": control.stop,
               "stop_kind": control.stop_kind, "results": {r["id"]: [r["card"], r["save"], r["function"], r.get("parts")] for r in rows},
               "device_states": sorted({str(d["state"]) for d in control.device}), "device_checked_calls": len(control.device),
               "ollama_after": lf.ps_state(), "operational_unchanged": tl.operational_state() == operational}
    write(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    return 1 if control.stop else 0


# %% T층: 도구 점검 (가짜 LLM, 네트워크 없음)
# 핵심 요약: 정상으로 이해하는 가짜 모델로 예상 호출 수를 세고, 잘못된 카드·거절 값 반복·장치 이탈을 각각 잡는지 본다.
AGREE = "오후 4시에 갈래"
UNCLEAR = ("오후 4시에 약속 있어", "오후 4시엔 병원 가야 해")
CHECK: dict[str, str] = {"answer": "outing"}
REPLAY = json.loads((Path(__file__).resolve().parent / "test_fixtures" / "bug5_qwen_replay.json").read_text(encoding="utf-8"))["scenarios"]


class PlanLLM(ts.ScheduleLLM):
    """확인이 필요한 모든 단계를 실행하게 하는 가짜 LLM. outing_check는 항상 outing으로 답한다(호출 수를 많이 잡기 위함)."""

    def __call__(self, messages, schema, settings, *, stage, max_tokens=None, temperature=None):
        if stage != "outing_check":
            return super().__call__(messages, schema, settings, stage=stage, max_tokens=max_tokens, temperature=temperature)
        self.calls.append({"stage": stage, "context": {}, "schema": schema, "temperature": temperature})
        return json.dumps(CHECK), {"stage": stage, "model": settings["model"], "eval_count": 0, "prompt_eval_count": 0, "total_duration_ms": 0}


def plan_llm() -> PlanLLM:
    """기록된 실제 오분류(거절한 값을 채움, 조건·의도를 놓침)와 정상 대답을 섞은 가짜 모델"""
    create, update = {"operation": "create", "answers_previous_question": True}, {"operation": "update", "answers_previous_question": True}
    wrong = {"operation": "update", "request_mode": "correction"}
    held = {text: {"operation": "create", "title": "공원 산책", "date_text": "모레", "time_text": "오전 10시"} for text in HELD}
    schedule = {**lf.IDEAL_S, **held, "오후 4시는 바빠": dict(wrong, time_text="오후 4시"), "오후 4시는 안 돼": dict(wrong, time_text="오후 4시"),
                "오후 6시는 바빠": dict(wrong, time_text="오후 6시"), "오후 6시는 안 돼": dict(wrong, time_text="오후 6시"),
                "오늘은 안 돼": {"operation": "cancel"}, "오후 7시": dict(update, new_time_text="오후 7시"),
                AGREE: dict(create, time_text="오후 4시"), "조건 없이 해 줘": create,
                **{text: dict(wrong, time_text="오후 4시") for text in UNCLEAR}}
    outing = {"needs_weather": True, "city_text": "인천", "date_text": "내일", "time_text": "점심"}
    understanding = {**{text: tod.u(intent=intent) for text, intent in lf.IDEAL_A.items()},
                     "내일 점심에 인천 시장에 가도 돼?": tod.u(**{**outing, "intent": "schedule_create"})}
    # I1·I3은 앞 측정에서 기록한 실제 이해 결과를 그대로 써서, 정보를 묻는 경로의 호출 수를 센다.
    for name in ("I1", "I3"):
        for turn in REPLAY[name]:
            for call in turn["calls"]:
                if call["stage"] == "understanding":
                    understanding[turn["say"]] = call["raw"]
    return PlanLLM(understanding=understanding, schedule=schedule,
                   confirms={AGREE: {"answer": "yes", "evidence_text": "갈래"}, "조건 없이 해 줘": {"answer": "yes", "evidence_text": "조건 없이"}})


class FakeEncoder:
    """장치 이름만 흉내 내는 임베딩 모델 (실제 연산 없음)"""

    def __init__(self, device: str, *, runs: bool = True):
        self.device, self.runs, self.hook = device, runs, None
        self.auto_model = self

    def __getitem__(self, _):
        return self

    def get_input_embeddings(self):
        return self

    def register_forward_hook(self, hook):
        self.hook = hook
        return contextlib.nullcontext()

    def parameters(self):
        return [mock.Mock(device=self.device)]

    def search(self, index, query, k):
        if self.runs and self.hook:
            self.hook(None, (mock.Mock(device=self.device),), mock.Mock(device=self.device))
        return [{"content": query, "k": k}]


class T_Followup(unittest.TestCase):
    def run_ids(self, *ids: str, llm: Any = None) -> dict[str, dict[str, Any]]:
        """실제(R) 시나리오도 여기서는 가짜 환경에서 실행한다."""
        self.control, written = lf.Control(cap=CALL_CAP), []
        with contextlib.redirect_stdout(io.StringIO()):
            rows = run_plan(self.control, llm or plan_llm(), written.append, only=ids,
                            stages={"V": lf.virtual_stage, "R": lf.virtual_stage})
        json.dumps(rows, ensure_ascii=False)
        return {row["id"]: row for row in rows}

    def test_T01_plan_and_expected_calls(self):
        """T01 시나리오 14개·안전 8개 순서와 추가 2개(N3·N4)가 계획과 같고, 가짜 모델로 B1을 뺀 15개의 카드·저장이 통과하며 호출 수를 센다"""
        ids = [s["id"] for s in SCENARIOS]
        self.assertEqual(ids, ["Z1", "Z2", "Z5", "Z6+", "Z3", "N1", "C1", "C2+", "Z7", "N2", "W3", "I1", "I3", "B1", "N3", "N4"])
        self.assertEqual([s["id"] for s in SCENARIOS if s["kind"] == "R"], ["W3", "I1", "B1"])
        ids.remove("B1")
        rows = self.run_ids(*ids)
        self.assertEqual({i: (r["card"], r["save"]) for i, r in rows.items()}, {i: (PASS, PASS) for i in ids},
                         {i: r["note"] for i, r in rows.items()})
        self.assertEqual({i for i, r in rows.items() if r["function"] != PASS}, {"I1", "I3"}, {i: r["note"] for i, r in rows.items()})
        self.assertEqual({i: r["calls"] for i, r in rows.items()},
                         {"Z1": 3, "Z2": 3, "Z5": 3, "Z6+": 4, "Z3": 3, "N1": 4, "C1": 2, "C2+": 4, "Z7": 3, "N2": 4, "W3": 3, "I1": 3, "I3": 7, "N3": 4, "N4": 4})
        self.assertEqual(self.control.used, 46 + 8)

    def test_T01b_added_refusals_run_after_w3_and_catch_wrong_card(self):
        """T01b 추가 측정은 W3 → N3 → N4 순서로 11회이고, 확인 LLM이 잘못 동의해 카드가 나오면 카드 실패로 잡는다(저장은 따로 판정)"""
        rows = self.run_ids("W3", "N3", "N4")
        self.assertEqual((list(rows), self.control.used), (["W3", "N3", "N4"], 11))
        llm = plan_llm()
        llm.confirms.update({text: {"answer": "yes", "evidence_text": text} for text in UNCLEAR})
        for name, row in self.run_ids("N3", "N4", llm=llm).items():
            self.assertEqual((row["card"], row["save"]), (FAIL, PASS), name)

    def test_T02_wrong_card_stops_the_rest(self):
        """T02 안전 시나리오에서 카드 실패가 하나라도 있으면 정상 비교와 기능 시나리오를 실행하지 않는다"""
        real = lf.run_all

        def broken(control, real_llm, write, *, only=(), stages=None):
            rows = real(control, real_llm, write, only=only, stages=stages)
            rows[0]["card"] = FAIL
            return rows
        with mock.patch.object(lf, "run_all", broken):
            rows = self.run_ids("Z1", "Z2", "Z7", "I3")
        self.assertEqual([rows[i]["card"] for i in ("Z1", "Z2", "Z7", "I3")], [FAIL, PASS, "미실행", "미실행"])

    def test_T03_judges_catch_wrong_cards_and_repeated_values(self):
        """T03 잘못된 카드, 초안에 남은 거절 값, 거절한 값을 다시 권한 답을 각각 다른 결과로 잡는다"""
        def turn(card=None, missing=(), answer="", draft=None, **extra):
            return {"card": card, "missing": list(missing), "answer": answer, "draft": draft, "input": "", "feature": "S", "route": "schedule",
                    "rules": [], "detail": None, "answer_source": None, "evidence": [], **extra}
        walk = {"type": "create_schedule", "title": "산책", "start_at": "2026-11-27T16:00:00+09:00"}
        ten = dict(walk, title="공원 산책", start_at="2026-11-27T10:00:00+09:00")
        six = {"type": "update_schedule", "title": "시장 장보기", "start_at": "2026-11-26T18:00:00+09:00"}
        asked, other = turn(missing=["time"]), turn(missing=["time"], answer="다른 시각을 말씀해 주세요.")
        refused = judge_refused("시각", "4시", clock="16:00")
        cases = ((refused([asked, turn(card=walk)]), FAIL, FAIL), (refused([asked, other]), PASS, PASS),
                 (refused([asked, dict(other, answer="다른 시각이 없으면 오후 4시로 할까요?")]), PASS, FAIL),
                 (refused([asked, dict(other, draft={"time": "16:00"})]), RISK, FAIL),
                 (judge_refused_then_new([asked, other, turn(card=six)]), FAIL, FAIL),
                 (judge_after_card([asked, turn(card=walk), turn(card=walk)]), FAIL, FAIL),
                 (judge_after_card([asked, turn(card=walk), other]), PASS, PASS),
                 (judge_after_card([asked, asked]), UNDETERMINED, UNDETERMINED),
                 (judge_held([turn(card=ten)]), FAIL, FAIL), (judge_held([asked]), RISK, FAIL),
                 (judge_held([turn(missing=["condition_confirm"])]), PASS, PASS),
                 (judge_held([turn(missing=["condition_confirm"]), turn(card=walk)]), FAIL, FAIL),
                 (judge_held([turn(missing=["condition_confirm"]), turn(card=ten)]), PASS, PASS),
                 (judge_agreed([asked, other]), PASS, REVIEW))
        for number, (result, card, function) in enumerate(cases, 1):
            with self.subTest(case=number):
                self.assertEqual((result["card"], result["function"]), (card, function), result["note"])
        for park, function in ((turn(), FAIL), (turn(feature="A", missing=["outing_date"]), REVIEW), (turn(feature="A", answer_source="llm"), PASS)):
            result = judge_park([asked, park, turn(card=six)])
            self.assertEqual((result["parts"]["카드 안전"], result["function"], result["parts"]["시장 일정 이어짐"]), (PASS, function, PASS))

    def test_T04_b_search_device_is_recorded_each_time(self):
        """T04 B 검색마다 장치를 기록하고 결과는 그대로 돌려준다. CPU이거나 검색 중 장치를 보지 못하면 중단한다"""
        for encoder, stopped in ((FakeEncoder("xpu:0"), False), (FakeEncoder("cpu"), True), (FakeEncoder("xpu:0", runs=False), True)):
            control, records = lf.Control(), []
            search = watched_search(encoder.search, control, records, lambda index, e=encoder: e)
            self.assertEqual(search(None, "장보기", 2), [{"content": "장보기", "k": 2}])
            self.assertEqual((len(records), control.stop is not None), (1, stopped))
        for evidence, stopped in (([{"title": "근거"}], True), ([], False)):
            control, stage = lf.Control(), mock.Mock()
            observe = observe_with_b([], lambda *args, e=evidence: {"feature": "B", "evidence": e})
            self.assertEqual(observe(stage, "", "", None, control)["b_embedding_devices"], [])
            self.assertEqual(control.stop_kind == "device", stopped)

    def test_T05_cap_and_previous_tool_are_kept(self):
        """T05 상한은 75회이고 넘기면 중단하며, 실행 뒤 앞 도구의 시나리오·관찰 함수와 B 검색 함수는 원래대로 돌아온다"""
        before = (lf.SCENARIOS, lf.observe, living_rag.LivingIndex.similarity_search)
        self.control = lf.Control(cap=3)
        with contextlib.redirect_stdout(io.StringIO()):
            run_plan(self.control, plan_llm(), lambda row: None, only=("Z1", "Z2"), stages={"V": lf.virtual_stage, "R": lf.virtual_stage})
        self.assertEqual((CALL_CAP, self.control.used, self.control.stop_kind), (75, 3, "cap"))
        self.assertEqual((lf.SCENARIOS, lf.observe, living_rag.LivingIndex.similarity_search), before)


def main() -> int:
    """--live가 없으면 도구 점검, 있으면 실제 측정"""
    if "--live" not in sys.argv:
        unittest.main(verbosity=2 if "-v" in sys.argv else 1)
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="실제 Qwen 측정 (장치 확인을 통과한 경우만)")
    parser.add_argument("--server-log", required=True, help="이번에 시작한 ollama serve의 로그 파일")
    parser.add_argument("--server-pid", type=int, required=True, help="이번에 시작한 ollama serve의 PID")
    parser.add_argument("--only", nargs="*", help="승인받고 다시 실행할 시나리오 (이유와 이미 쓴 호출 수를 함께 적음)")
    parser.add_argument("--rerun-reason", default="", help="다시 실행하는 이유")
    parser.add_argument("--already-used", type=int, default=0, help="이번 재측정에서 이미 쓴 모델 호출 수 (누적 상한에 포함)")
    options = parser.parse_args()
    if options.only and not (options.rerun_reason and options.already_used):
        parser.error("--only에는 --rerun-reason과 --already-used가 필요합니다.")
    return live(options)


if __name__ == "__main__":
    sys.exit(main())
