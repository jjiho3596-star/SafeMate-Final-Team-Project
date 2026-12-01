"""SafeMate 7단계 PC 웹 화면 (Gradio Blocks)

핵심 요약
- 화면 프로세스(.venv-ui)에서만 실행한다. 백엔드 모듈(safemate_graph 등)을 import하지 않는다.
- 화면은 '컨트롤러'가 돌려준 화면 모델(view model, JSON으로 주고받을 수 있는 dict)만 그린다.
  실제 실행 경로의 컨트롤러는 백엔드 프로세스와 파이프로 통신하고(7-5), --ui-preview는 가짜 예시 데이터만 쓴다.
- 판정에 쓰는 값(화면 토큰·카드 action_id)은 브라우저가 들고 있는 숨은 Textbox에 넣는다.
  (gr.State는 처리 시점 값이 읽히고, 숨은 컴포넌트는 클릭 시점 값이 전달됨을 7-4 S1에서 확인)
- 답변·카드·패널의 모든 동적 문자열은 html.escape로 이스케이프한 뒤, 화면이 정한 고정 틀(HTML)에만 넣는다.
  채팅은 마크다운 렌더를 끄고(S3) 글자 그대로 보여 준다.
- 승인 카드는 백엔드가 구조화된 값(변경 전후 일정, 물품 목록, 보호자 문장)을 준 경우에만 항목으로 나눠 보여 주고,
  화면에서 일정·물품을 추측해 만들지 않는다. 구조화 값이 없으면 백엔드 preview 원문을 그대로 보여 준다.

화면 모델 주요 키 (docs/7단계_UI_설계명세서.md에 정리 예정)
  session_id, token, rev, status{level,text}, messages[{role,kind,text,ref,evidence_count}], latest_evidence{ref,count},
  notice, card{action_id,type,title,summary,preview,approve_label,reject_label,mock,change,items,message,facts},
  can_end_consultation, busy(처리 중·결과 미확인 → 변경 버튼 잠금), needs_refresh('처리 결과 확인' 버튼 표시),
  generation(새 대화·초기화마다 증가), input_text(None이면 입력창 유지), panel{kind,...} 또는 None, dev{rows,trace}
"""

# %% 공통 라이브러리와 설정값
# 핵심 요약: 화면에 쓰는 고정 문장·대표 질문·글씨 크기 선택지를 한곳에 모은다.
from __future__ import annotations

import hmac
import html
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

import gradio as gr

ROOT = Path(__file__).resolve().parent
CSS_PATH = ROOT / "assets" / "style.css"

SUGGESTIONS = ("오늘 날씨가 어때요?", "오늘 일정을 알려 주세요.", "장보기가 힘들어요.", "일정을 바꾸고 싶어요.")
FONT_CHOICES = ("기본", "크게", "더 크게")
FONT_JS = """(v) => {
  const map = {"기본": "base", "크게": "large", "더 크게": "xlarge"};
  document.documentElement.dataset.smSize = map[v] || "base";
  return v;
}"""
# 패널을 닫으면 '닫기' 버튼이 사라져 키보드 포커스가 페이지 처음으로 돌아간다. 사라지기 전에 지금 선택된 메뉴로 옮긴다.
CLOSE_FOCUS_JS = """() => {
  const active = document.querySelector("#sm-sidebar button.sm-nav-active");
  if (active) active.focus();
  return [];
}"""
PANEL_TITLES = {"schedule": "내 일정", "records": "도움 요청 기록", "evidence": "답변 근거", "guide": "사용 안내"}
NAV_KEYS = ("chat", "schedule", "records", "guide")
INPUT_PLACEHOLDER = "질문을 입력하세요 · Enter 보내기 · Shift+Enter 줄바꿈"
MAX_MESSAGE_LENGTH = 600   # 백엔드 공통 입력 계약과 같은 값 (백엔드도 다시 검사)
PREVIEW_BLOCKED = "디자인 미리보기에서는 질문을 보내거나 승인하지 않아요. 화면 모양만 확인할 수 있어요."


# %% 1. 안전한 문자열 도우미
# 핵심 요약: 백엔드가 준 문자열은 모두 이스케이프한다. 링크는 http(s)만 허용한다.
def esc(value: Any) -> str:
    """None은 빈 문자열, 그 밖은 문자열로 바꾼 뒤 HTML 이스케이프"""
    return "" if value is None else html.escape(str(value), quote=True)


def safe_url(value: Any) -> str | None:
    """http·https 주소만 돌려준다. 그 밖(javascript:, file: 등)은 None"""
    if not isinstance(value, str):
        return None
    parsed = urlparse(value.strip())
    return value.strip() if parsed.scheme in ("http", "https") and parsed.netloc else None


def link(url: Any, text: Any = None) -> str:
    """새 창으로 여는 안전한 링크. 허용하지 않는 주소는 글자만 보여 준다."""
    ok = safe_url(url)
    label = esc(text if text is not None else url)
    return f'<a href="{esc(ok)}" target="_blank" rel="noopener noreferrer">{label}</a>' if ok else label


# %% 2. 상태줄·안내
# 핵심 요약: 일반 사용자에게는 쉬운 상태만 보여 준다. 장치·모델 이름은 개발자 정보로 보낸다.
#            미리보기에서는 실제 연결 상태가 아니므로 '사용 가능'을 표시하지 않는다.
STATUS_MARKS = {"starting": ("○", "준비 중"), "ok": ("●", "사용 가능"), "partial": ("▲", "일부 기능 제한"),
                "unavailable": ("■", "실행할 수 없어요")}


def render_status(status: dict[str, Any] | None, preview: bool = False) -> str:
    """상단 상태줄 HTML (role=status, aria-live=polite)"""
    status = status or {"level": "starting", "text": "준비하고 있어요."}
    level = status.get("level") if status.get("level") in STATUS_MARKS else "starting"
    mark, word = STATUS_MARKS[level]
    text = status.get("text") or ""
    line = (f'<div class="sm-status sm-status-{level}"><span class="sm-status-mark" aria-hidden="true">{mark}</span>'
            f'<span><b>{word}</b>{" · " + esc(text) if text else ""}</span></div>')
    if preview:
        badge = ('<div class="sm-status sm-status-preview"><span class="sm-status-mark" aria-hidden="true">◇</span>'
                 '<span><b>디자인 미리보기</b> · 백엔드 미연결 · 가상 데이터. 질문·승인은 실행되지 않아요.</span></div>')
        # 미리보기에서 '사용 가능'은 실제 연결이 아니므로 숨기고, 제한·실행 불가 화면은 '예시'로만 보여 준다.
        sample = "" if level in ("ok", "starting") else line.replace('class="sm-status ', 'class="sm-status sm-status-sample ')
        return f'<div role="status" aria-live="polite">{badge}{sample}</div>'
    return f'<div role="status" aria-live="polite">{line}</div>'


def render_notice(notice: str | None) -> str:
    return f'<div class="sm-notice" role="status" aria-live="polite">{esc(notice)}</div>' if notice else ""


# %% 3. 채팅 메시지
# 핵심 요약: 사용자 말은 연한 베이지 말풍선, SafeMate 답변은 이름표가 붙은 본문.
#            틀(div·class)은 화면이 정하고, 그 안의 글자는 모두 이스케이프한다. 근거가 있으면 개수를 알려 준다.
#            긴 답변은 백엔드(Python)가 조립한 고정 형식만 나눠 보여 준다. (마크다운·HTML 해석 없음, 글자 그대로)
#              - 빈 줄(\n\n)로 나뉜 덩어리 = 문단, '• '로 시작하는 줄 = 목록
#              - '[공식 안전 안내] …'·'[확인한 예보] …'처럼 대괄호 이름표로 시작하는 덩어리 = 구역(이름표를 제목으로)
#            문장을 바꾸거나 빼지 않는다. 구조화된 예보 요약(facts)은 백엔드가 값을 준 경우에만 보여 준다.
SECTION_RE = re.compile(r"^\[([^\[\]\n]{1,30})\]\s*(.*)$")


def _lines_html(lines: list[str]) -> str:
    """줄 목록 → 문단·목록 HTML. '• '로 시작하면 목록 항목, 들여쓴 '(출처 …)' 줄은 바로 앞 항목의 보조 줄"""
    out: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if items:
            out.append('<ul class="sm-ans-list">' + "".join(items) + "</ul>")
            items.clear()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("• "):
            items.append(f'<li>{esc(line.lstrip()[2:])}</li>')
        elif items and raw.startswith((" ", "\t")):
            items[-1] = items[-1][:-5] + f'<span class="sm-ans-sub">{esc(line.strip())}</span></li>'
        else:
            flush()
            out.append(f'<p class="sm-ans-p">{esc(line)}</p>')
    flush()
    return "".join(out)


def _facts_html(facts: dict[str, Any] | None) -> str:
    """백엔드가 준 구조화 예보 요약(제목 + [항목, 값] 목록)을 한 줄 요약으로. 없으면 빈 문자열"""
    if not isinstance(facts, dict) or not facts.get("items"):
        return ""
    cells = "".join(f'<span class="sm-fact"><span class="sm-fact-k">{esc(k)}</span> '
                    f'<span class="sm-fact-v">{esc(v)}</span></span>' for k, v in facts["items"])
    return (f'<div class="sm-ans-facts"><div class="sm-ans-facts-title">{esc(facts.get("title"))}</div>'
            f'<div class="sm-ans-facts-row">{cells}</div></div>')


def _answer_html(text: str, facts: dict[str, Any] | None = None) -> str:
    blocks = [b for b in text.split("\n\n") if b.strip()]
    if len(blocks) <= 1 and "• " not in text and not SECTION_RE.match(text.strip()):
        return f'<div class="sm-msg-text">{esc(text)}</div>'          # 짧은 대화는 그대로 자연스러운 문장
    main: list[str] = []
    sections: list[str] = []
    for block in blocks:
        lines = block.split("\n")
        head = SECTION_RE.match(lines[0].strip())
        if not head:
            (sections if sections else main).append(f'<div class="sm-ans-block">{_lines_html(lines)}</div>')
            continue
        title, note = head.group(1), head.group(2)
        note_html = ' <span class="sm-ans-sec-note">' + esc(note) + "</span>" if note else ""
        body = f'<div class="sm-ans-sec-title">{esc(title)}{note_html}</div>{_lines_html(lines[1:])}'
        if title == "확인한 예보" and _facts_html(facts):
            body = (f'<details class="sm-ans-raw"><summary>예보 원문 보기</summary>{body}</details>')
        sections.append(f'<div class="sm-ans-sec">{body}</div>')
    return (f'<div class="sm-msg-text sm-ans">{"".join(main)}{_facts_html(facts)}{"".join(sections)}</div>')


def _ai_html(who: str, text: str, extra_class: str = "", evidence: int = 0,
             facts: dict[str, Any] | None = None, structured: bool = False) -> str:
    ev = (f'<div class="sm-msg-ev"><span class="sm-msg-ev-link">답변 근거 보기 ({int(evidence)})</span></div>'
          if evidence else "")
    body = _answer_html(text, facts) if structured else f'<div class="sm-msg-text">{esc(text)}</div>'
    return (f'<div class="sm-msg sm-msg-ai {extra_class}"><div class="sm-msg-who">{esc(who)}</div>'
            f'{body}{ev}</div>')


def chat_value(messages: Iterable[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Gradio Chatbot(messages 형식) 값. 화면 모델 messages와 순서가 1:1이다(선택 이벤트의 index로 근거를 찾음)."""
    rows: list[dict[str, str]] = []
    for item in messages or []:
        kind, text = item.get("kind") or "answer", str(item.get("text") or "")
        if kind == "decision":
            rows.append({"role": "user", "content": f'<div class="sm-msg sm-msg-user sm-msg-decision">'
                                                    f'‘{esc(text)}’를 눌렀어요.</div>'})
        elif item.get("role") == "user":
            rows.append({"role": "user", "content": f'<div class="sm-msg sm-msg-user">{esc(text)}</div>'})
        elif kind == "error":
            rows.append({"role": "assistant", "content": _ai_html("SafeMate · 오류", text, "sm-msg-error")})
        elif kind == "notice":
            rows.append({"role": "assistant", "content": _ai_html("SafeMate · 안내", text, "sm-msg-notice")})
        elif kind == "waiting":
            rows.append({"role": "assistant",
                         "content": _ai_html("SafeMate", text or "답변을 준비하고 있어요.", "sm-msg-waiting")})
        else:
            rows.append({"role": "assistant",
                         "content": _ai_html("SafeMate", text, evidence=int(item.get("evidence_count") or 0),
                                             facts=item.get("facts"), structured=True)})
    return rows


# %% 4. 승인 카드
# 핵심 요약: 구조화된 값이 있으면 '지금 → 바꾼 뒤', 물품 목록, 보호자에게 보낼 문장으로 나눠 보여 준다.
#            없으면 preview 원문을 그대로 보여 준다. 원문은 항상 '전체 내용 보기'로 확인할 수 있다.
def _card_change(change: dict[str, Any]) -> str:
    def side(label: str, item: dict[str, Any] | None, cls: str) -> str:
        if not item:
            return ""
        return (f'<div class="sm-change-side {cls}"><div class="sm-change-label">{esc(label)}</div>'
                f'<div class="sm-change-when">{esc(item.get("when"))}</div>'
                f'<div class="sm-change-title">{esc(item.get("title"))}</div></div>')
    before, after = change.get("before"), change.get("after")
    arrow = '<div class="sm-change-arrow" aria-hidden="true">→</div>' if before and after else ""
    return (f'<div class="sm-change">{side(change.get("before_label") or "지금", before, "sm-change-before")}{arrow}'
            f'{side(change.get("after_label") or "바꾼 뒤", after, "sm-change-after")}</div>')


def _card_items(items: list[dict[str, Any]]) -> str:
    """물품 목록: 이름·수량을 한 줄에 나열한다(백엔드 값 그대로, 추측하지 않음)."""
    cells = "".join(f'<li><span class="sm-item-name">{esc(it.get("name"))}</span> '
                    f'<span class="sm-item-qty">{esc(it.get("quantity"))}{esc(it.get("unit"))}</span></li>' for it in items)
    return f'<div class="sm-card-label">요청할 물품</div><ul class="sm-card-items">{cells}</ul>'


def render_card(card: dict[str, Any] | None) -> dict[str, str]:
    """카드를 세 부분으로 나눈다. head(제목·요약, 고정) · body(세부 내용, 길면 카드 안에서 스크롤) · foot(모의 기록·안내, 고정)
    → 내용이 길어도 '실제 연락 없음' 안내와 승인·거절 버튼은 항상 보인다."""
    if not card:
        return {"head": "", "body": "", "foot": ""}
    head = (f'<p class="sm-card-title">{esc(card.get("title") or "확인이 필요해요")}</p>'
            f'<p class="sm-card-summary">{esc(card.get("summary"))}</p>')
    parts: list[str] = []
    structured = False
    # 승인 전에 실제로 보내질 문장을 먼저 확인하도록 보호자 문장을 맨 위에 둔다.
    if card.get("message"):
        parts.append(f'<div class="sm-card-label">보호자에게 보낼 문장</div>'
                     f'<blockquote class="sm-card-message">{esc(card["message"])}</blockquote>')
        structured = True
    if isinstance(card.get("items"), list) and card["items"]:
        parts.append(_card_items(card["items"]))
        structured = True
    if isinstance(card.get("change"), dict):
        parts.append(_card_change(card["change"]))
        structured = True
    if card.get("facts"):
        parts.append('<ul class="sm-card-facts">' + "".join(f"<li>{esc(f)}</li>" for f in card["facts"]) + "</ul>")
    # 원문이 이미 보여 준 보호자 문장과 같으면(도움 요청) 중복이므로 '전체 내용 보기'를 생략한다.
    preview = str(card.get("preview") or "")
    if structured and preview.strip() and preview.strip() != str(card.get("message") or "").strip():
        parts.append(f'<details class="sm-card-raw"><summary>전체 내용 보기</summary>'
                     f'<div class="sm-card-preview">{esc(card.get("preview"))}</div></details>')
    elif not structured:
        parts.append(f'<div class="sm-card-preview">{esc(card.get("preview"))}</div>')
    # 모의 기록 안내와 '버튼을 눌러야 바뀜' 안내를 한 덩어리로 묶어 낮은 화면에서도 버튼 바로 위에 보이게 한다.
    hint = "버튼을 눌러야 바뀌어요. 다른 질문을 보내면 이 제안은 취소돼요."
    foot = (f'<p class="sm-card-mock"><b>실제로 보호자에게 연락하지 않아요. 승인하면 모의 기록만 남아요.</b> '
            f'<span class="sm-card-hint">{hint}</span></p>' if card.get("mock")
            else f'<p class="sm-card-hint">{hint}</p>')
    label = esc(card.get("title") or "확인")
    return {"head": f'<div role="region" aria-label="{label}">{head}</div>', "body": "".join(parts), "foot": foot}


# %% 5. 오른쪽 정보 패널
# 핵심 요약: 일정 없음과 읽기 실패, 근거 없음, 기록 없음을 서로 다른 문장으로 보여 준다.
def _schedule_html(panel: dict[str, Any]) -> str:
    status = panel.get("status")
    head = f'<p class="sm-panel-sub">{esc(panel.get("day_label"))}</p>' if panel.get("day_label") else ""
    if status == "error":
        body = f'<p class="sm-error">일정 파일을 읽지 못했어요. {esc(panel.get("message"))}</p>'
    elif not panel.get("items"):
        body = '<p class="sm-empty">이 날의 일정이 없어요.</p>'
    else:
        rows = []
        for it in panel["items"]:
            state = it.get("state")
            cls = " sm-tag-done" if state == "완료" else " sm-tag-cancel" if state == "취소됨" else ""
            tags = [f'<span class="sm-tag{cls}">{esc(state)}</span>']
            if it.get("locked"):
                tags.append('<span class="sm-tag">변경 제한</span>')
            rows.append(f'<li><div class="sm-item-time">{esc(it.get("time"))}</div>'
                        f'<div class="sm-item-title">{esc(it.get("title"))}</div>'
                        f'<div class="sm-item-meta">{"".join(tags)} {esc(it.get("place"))}</div></li>')
        body = f'<ul class="sm-list">{"".join(rows)}</ul>'
    basis = f'<p class="sm-basis">{esc(panel.get("basis"))}</p>' if panel.get("basis") else ""
    return head + body + basis + '<p class="sm-basis">일정을 바꾸려면 대화창에 말씀해 주세요. 승인해야 저장돼요.</p>'


def _records_html(panel: dict[str, Any]) -> str:
    status = panel.get("status")
    note = '<p class="sm-basis">실제로 보호자에게 연락하지 않았어요. 승인한 요청만 모의 기록으로 남습니다.</p>'
    if status == "error":
        return f'<p class="sm-error">기록 파일을 읽지 못했어요. {esc(panel.get("message"))}</p>' + note
    if not panel.get("items"):
        return '<p class="sm-empty">아직 승인한 도움 요청이 없어요.</p>' + note
    rows = [f'<li><div class="sm-item-time">{esc(it.get("when"))}</div>'
            f'<div class="sm-item-title">{esc(it.get("items") or "물품 정보 없음")}</div>'
            f'<div class="sm-item-meta"><span class="sm-tag">모의 기록</span> 실제 연락 없음</div>'
            f'<div class="sm-excerpt">{esc(it.get("message"))}</div></li>' for it in panel["items"]]
    skipped = f'<p class="sm-basis">형식이 맞지 않아 건너뛴 줄 {int(panel["skipped"])}개</p>' if panel.get("skipped") else ""
    return f'<ul class="sm-list">{"".join(rows)}</ul>' + skipped + note


def _weather_html(weather: dict[str, Any] | None) -> str:
    if not weather:
        return ""
    head = (f'<h4>확인한 예보</h4><p class="sm-panel-sub">{esc(weather.get("city"))} · {esc(weather.get("date_label"))} '
            f'{esc(weather.get("label"))}</p>')
    if weather.get("status") == "error":
        return head + f'<p class="sm-error">예보를 조회하지 못했어요. {esc(weather.get("message"))}</p>'
    # 좁은 패널에 맞게 열은 시각, 행은 예보 항목으로 놓는다. 값이 없으면 백엔드가 '정보 없음'을 넣는다(0과 구분).
    times = weather.get("times") or []
    rows = "".join('<tr><th scope="row">' + esc(label) + "</th>" + "".join(f"<td>{esc(v)}</td>" for v in values)
                   + "</tr>" for label, values in weather.get("fields") or [])
    heads = "".join('<th scope="col">' + esc(t) + "</th>" for t in times)
    table = (f'<table class="sm-table"><thead><tr><th scope="col">항목</th>{heads}</tr></thead>'
             f'<tbody>{rows}</tbody></table>')
    missing = f'<p class="sm-basis">{esc(weather.get("missing_note"))}</p>' if weather.get("missing_note") else ""
    src = f'<p class="sm-basis">출처: {esc(weather.get("source"))} · 조회 {esc(weather.get("fetched_at"))}</p>'
    return head + table + missing + src


def _evidence_html(panel: dict[str, Any]) -> str:
    out = f'<p class="sm-basis">대상 답변: {esc(panel.get("answer_label"))}</p>' if panel.get("answer_label") else ""
    out += _weather_html(panel.get("weather"))
    docs = panel.get("docs") or []
    out += "<h4>공식 자료</h4>"
    if not docs:
        return out + '<p class="sm-empty">이 답변에 사용한 공식 자료가 없어요.</p>'
    rows = []
    for d in docs:
        meta = [esc(d.get("publisher"))]
        if d.get("page"):
            meta.append(f'{esc(d["page"])}쪽')
        if d.get("region"):
            meta.append(f'적용 지역 {esc(d["region"])}')
        if d.get("doc_type_text"):
            meta.append(esc(d["doc_type_text"]))
        rows.append(f'<li><div class="sm-item-title"><b>{esc(d.get("title"))}</b></div>'
                    f'<div class="sm-item-meta">{" · ".join(m for m in meta if m)}</div>'
                    f'<div class="sm-item-meta">{link(d.get("url"))}</div>'
                    f'<div class="sm-excerpt">{esc(d.get("excerpt"))}</div></li>')
    return out + f'<ul class="sm-list">{"".join(rows)}</ul>'


GUIDE_ESSENTIALS = ("<ul class=\"sm-guide-must\"><li><b>응급 상황</b>은 119에 바로 연락하세요. 이 서비스는 응급 대응을 하지 않아요.</li>"
                    "<li><b>개인정보</b>(이름·주소·연락처)는 입력하지 마세요.</li>"
                    "<li>도움 요청은 <b>실제로 연락하지 않고</b> 모의 기록만 남겨요.</li></ul>")
GUIDE_SECTIONS = (
    ("이렇게 물어보세요", "날씨, 외출, 일정, 생활에 필요한 도움을 평소 말하듯 한 문장으로 입력하세요. "
                        "예: “오늘 오후에 시장 가도 될까요?”, “내일 일정 알려 주세요.”"),
    ("일정 변경과 승인 방법", "“시장 가는 시간 바꿔 줘”처럼 말하면 확인 카드가 나와요. 카드의 버튼을 눌러야 저장되고, "
                          "‘응’이라고 쓰는 것만으로는 바뀌지 않아요. 다른 질문을 보내면 카드는 취소돼요. "
                          "일정 상담 중에는 ‘그만’이라고 말하면 상담을 끝낼 수 있어요."),
    ("보호자 도움 요청", "“장보기가 힘들어요”처럼 말하면 필요한 물건을 묻고, 보호자에게 보낼 문장을 보여 줘요. "
                      "승인해도 실제로 연락하지 않고 ‘도움 요청 기록’에 모의 기록만 남아요."),
    ("답변 근거 확인 방법", "근거가 있는 답변 아래의 ‘답변 근거 보기’를 누르면 오른쪽에 공식 자료와 확인한 예보가 열려요."),
    ("서비스 한계와 개인정보", "날씨·안전 안내는 공식 자료를 바탕으로 한 참고 정보예요. 건강 문제는 의료진과 상의하세요. "
                          "답변이 1분 가까이 걸릴 수 있어요. 이 서비스는 가상 데이터로 동작하는 시연용이에요."),
)
GUIDE_HTML = (f'<div class="sm-guide">{GUIDE_ESSENTIALS}'
              + "".join(f'<details class="sm-guide-item"{" open" if i == 0 else ""}><summary>{esc(t)}</summary>'
                        f'<p>{esc(b)}</p></details>' for i, (t, b) in enumerate(GUIDE_SECTIONS))
              + "</div>")


def render_panel(panel: dict[str, Any] | None) -> str:
    if not panel:
        return ""
    kind = panel.get("kind")
    body = {"schedule": _schedule_html, "records": _records_html, "evidence": _evidence_html}.get(kind)
    inner = body(panel) if body else GUIDE_HTML
    return f'<div class="sm-panel">{inner}</div>'


def render_dev(dev: dict[str, Any] | None) -> str:
    """개발자 정보: 백엔드가 화이트리스트로 고른 값만 온다. 없는 값은 '미확인'. groups = [{title, rows}]"""
    if not dev:
        return '<div class="sm-panel sm-dev"><p class="sm-empty">아직 기록된 턴이 없어요.</p></div>'
    groups = dev.get("groups") or [{"title": "기록", "rows": dev.get("rows") or []}]
    html_groups = []
    for g in groups:
        rows = "".join('<tr><th scope="row">' + esc(k) + "</th><td>" + esc(v if v not in (None, "") else "미확인")
                       + "</td></tr>" for k, v in g.get("rows") or [])
        html_groups.append(f'<h4>{esc(g.get("title"))}</h4><table class="sm-table sm-kv"><tbody>{rows}</tbody></table>')
    trace = "".join(f"<li>{esc(line)}</li>" for line in dev.get("trace") or []) or "<li>도구 호출 기록 없음</li>"
    note = f'<p class="sm-basis">{esc(dev.get("note"))}</p>' if dev.get("note") else ""
    return (f'<div class="sm-panel sm-dev">{note}{"".join(html_groups)}'
            f'<h4>도구 호출 순서 (tool_trace)</h4><ol class="sm-trace">{trace}</ol></div>')


# %% 6. 테마
# 핵심 요약: 외부 글꼴을 내려받지 않는 시스템 글꼴, 베이지 배경, 강조색 하나. 그림자는 없앤다.
THEME_VALUES = {
    "body_background_fill": "#FAF9F5", "body_text_color": "#262420", "body_text_color_subdued": "#625E56",
    "background_fill_primary": "#FFFFFF", "background_fill_secondary": "#F0EDE6",
    "border_color_primary": "#DDD8CE", "border_color_accent": "#92543C",
    "block_background_fill": "transparent", "block_border_width": "0px", "block_shadow": "none",
    "block_label_background_fill": "transparent", "block_label_text_color": "#625E56", "block_title_text_color": "#262420",
    "button_primary_background_fill": "#92543C", "button_primary_background_fill_hover": "#7A4430",
    "button_primary_text_color": "#FFFFFF", "button_primary_text_color_hover": "#FFFFFF",
    "button_primary_border_color": "#92543C", "button_primary_border_color_hover": "#7A4430",
    "button_secondary_background_fill": "#FFFFFF", "button_secondary_background_fill_hover": "#F0EDE6",
    "button_secondary_text_color": "#262420", "button_secondary_text_color_hover": "#262420",
    "button_secondary_border_color": "#8C8578", "button_secondary_border_color_hover": "#625E56",
    "button_border_width": "1px",
    "input_background_fill": "#FFFFFF", "input_background_fill_focus": "#FFFFFF", "input_border_color": "#8C8578",
    "input_border_color_focus": "#92543C", "input_placeholder_color": "#625E56",
    "input_shadow": "none", "input_shadow_focus": "none", "button_large_radius": "6px", "input_radius": "6px",
    "color_accent": "#92543C", "color_accent_soft": "#F6EEE9", "link_text_color": "#92543C",
    "link_text_color_hover": "#7A4430", "link_text_color_visited": "#7A4430",
    "checkbox_label_background_fill": "#FFFFFF", "checkbox_label_background_fill_hover": "#F0EDE6",
    "checkbox_label_background_fill_selected": "#F6EEE9", "checkbox_label_text_color": "#262420",
    "checkbox_label_text_color_selected": "#262420", "checkbox_label_border_color": "#8C8578",
    "checkbox_label_border_color_selected": "#92543C", "checkbox_label_border_width": "1px",
    "checkbox_label_shadow": "none", "checkbox_background_color": "#FFFFFF", "checkbox_border_color": "#8C8578",
    "checkbox_background_color_selected": "#92543C", "checkbox_border_color_selected": "#92543C",
    "panel_background_fill": "transparent", "panel_border_color": "#DDD8CE",
    "code_background_fill": "#FAF9F5", "table_border_color": "#DDD8CE",
}


def build_theme() -> gr.themes.Base:
    """라이트 모드만 지원한다. 브라우저가 다크 모드여도 같은 색이 나오도록 *_dark 값도 라이트 값으로 맞춘다."""
    fonts = ["Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "system-ui", "sans-serif"]
    theme = gr.themes.Base(font=fonts, font_mono=["Consolas", "D2Coding", "monospace"])
    values = {key: value for key, value in THEME_VALUES.items() if hasattr(theme, key)}
    values.update({f"{key}_dark": value for key, value in values.items() if hasattr(theme, f"{key}_dark")})
    return theme.set(**values)


# %% 6-1. (8단계) 프로그램 종료 확인
# 핵심 요약: 화면은 실행기의 정상 종료를 요청만 한다. 프로세스를 직접 끝내지 않는다.
# Gradio의 출처 검사는 다른 사이트가 응답을 읽는 것만 막고 함수 실행은 막지 않으므로, 여기서 주소와 일회용 확인값을 검사한다.
# 백엔드가 멈춰도 종료할 수 있어야 해서 백엔드의 세션 토큰이 아니라 화면 프로세스의 확인값을 쓴다.
STOP_CODE_SECONDS = 120.0    # 확인값을 쓸 수 있는 시간
STOP_DELAY = 1.0             # 종료 안내가 브라우저에 전달된 뒤 화면 서버를 닫도록 기다리는 시간
STOP_ASK = ('<h2 id="sm-stop-title">SafeMate를 종료할까요?</h2>'
            '<ul><li>열려 있는 <b>모든 SafeMate 탭</b>에서 사용할 수 없게 돼요.</li>'
            '<li>지금 대화는 다시 볼 수 없어요. 승인하지 않은 카드는 저장되지 않아요. 이미 저장한 기록 파일은 지우지 않아요.</li>'
            '<li>처리 중인 작업이 있으면 최대 120초까지 기다려요. 그래도 끝나지 않으면 저장됐는지 확인하지 못할 수 있어요.</li></ul>')
# 화면 서버가 먼저 닫혀 결과를 알 수 없으므로 '종료했어요'라고 쓰지 않는다. 결과는 상태 창이 알린다.
STOP_STARTED = ('<h2 id="sm-stop-title">SafeMate를 종료하고 있어요</h2>'
                '<ul><li>처리 중인 작업이 있으면 최대 120초까지 기다려요. <b>이 탭은 닫아도 돼요.</b></li>'
                '<li>문제가 있으면 SafeMate 상태 창에 안내가 남아요. 그때는 안내를 읽은 뒤 창을 닫아 주세요.</li>'
                '<li>다시 사용하려면 바탕화면의 SafeMate를 실행해 주세요.</li></ul>')
STOP_REFUSED = ('<h2 id="sm-stop-title">SafeMate를 종료하지 않았어요</h2>'
                '<ul><li>확인 시간이 지났거나 요청을 확인하지 못했어요. [계속 사용하기]를 누른 뒤 다시 시도해 주세요.</li>'
                '<li>계속되면 SafeMate 상태 창의 [종료]를 눌러 주세요.</li></ul>')
# 확인 화면이 열려 있는 동안 뒤쪽 화면을 쓸 수 없게 하고(inert), 실수로 종료하지 않게 [계속 사용하기]에 초점을 둔다.
STOP_OPEN_JS = """() => {
  const box = document.querySelector("#sm-stop-box"), app = document.querySelector("#sm-app");
  if (!box) return [];
  box.setAttribute("role", "alertdialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-labelledby", "sm-stop-title");
  if (app) app.inert = true;
  const keep = document.querySelector("#sm-stop-no");
  if (keep) keep.focus(); else { box.tabIndex = -1; box.focus(); }
  return [];
}"""
STOP_CLOSE_JS = """() => {
  const app = document.querySelector("#sm-app"), open = document.querySelector("#sm-nav-stop");
  if (app) app.inert = false;
  if (open) open.focus();
  return [];
}"""


class StopGate:
    """확인 화면을 연 탭에서 일회용 확인값으로 확인했을 때만 종료를 한 번 요청한다. 값은 이 프로세스의 메모리에만 둔다."""

    def __init__(self, on_stop: Callable[[], None], port: Callable[[], int | None]):
        self.on_stop, self.port = on_stop, port
        self.codes: dict[str, tuple[str, float]] = {}      # 화면(session_hash) → (확인값, 만료 시각)
        self.started = False
        self.lock = threading.Lock()

    def trusted(self, request: gr.Request) -> bool:
        """이 화면의 실제 주소에서 보낸 요청인지. 헤더의 포트는 바꿀 수 있으므로 실제로 연 포트와 비교한다."""
        port, host = self.port(), request.headers.get("host")
        return bool(port) and host in (f"127.0.0.1:{port}", f"localhost:{port}") and \
            request.headers.get("origin") == f"http://{host}"

    def open(self, request: gr.Request) -> str | None:
        """새 확인값. 주소를 확인하지 못했거나 이미 종료 중이면 None"""
        page = request.session_hash
        if not page or not self.trusted(request):
            return None
        with self.lock:
            if self.started:
                return None
            now = time.monotonic()
            self.codes = {key: value for key, value in self.codes.items() if value[1] > now}
            code = secrets.token_hex(16)
            self.codes[page] = (code, now + STOP_CODE_SECONDS)
            return code

    def cancel(self, page: str | None) -> None:
        """취소하거나 화면을 닫으면 그 화면의 확인값을 버린다."""
        with self.lock:
            self.codes.pop(page or "", None)

    def confirm(self, request: gr.Request, code: Any) -> bool:
        """확인값은 맞든 틀리든 한 번만 쓴다. 맞으면 안내가 전달될 시간을 두고 종료를 요청한다."""
        if not self.trusted(request) or not isinstance(code, str):
            return False
        with self.lock:
            saved, until = self.codes.pop(request.session_hash or "", ("", 0.0))
            if self.started or not saved or time.monotonic() >= until or \
                    not hmac.compare_digest(saved.encode(), code.encode("utf-8", "replace")):
                return False
            self.started = True
            self.codes.clear()
        timer = threading.Timer(STOP_DELAY, self.on_stop)
        timer.daemon = True
        timer.start()
        return True


# %% 7. 화면 조립
# 핵심 요약: 사이드바 | 대화 | 정보 패널. 이벤트는 컨트롤러 함수만 부르고, 결과 화면 모델을 render_all로 그린다.
def build_ui(controller: Any, *, preview: bool = False,
             preview_states: dict[str, dict[str, Any]] | None = None,
             on_stop: Callable[[], None] | None = None) -> gr.Blocks:
    """controller: open_session·send·press·end_consultation·new_conversation·reset_demo·panel (7-5에서 close_session 등 추가)
    on_stop: (8단계) 실행기의 정상 종료 요청. 없으면(app.py 직접 실행·미리보기) '프로그램 종료' 버튼을 만들지 않는다."""
    with gr.Blocks(analytics_enabled=False, title="SafeMate", fill_height=True, fill_width=True) as demo:
        # 1. 판정·세션 값: 세션 id는 gr.State(문자열만), 토큰·카드 id는 클릭 시점 값이 전달되는 숨은 Textbox
        sid = gr.State("")
        panel_kind = gr.State("")
        panel_gen = gr.State(0)          # 열려 있는 패널을 읽은 대화 세대(generation)
        gen_state = gr.State(0)          # 화면에 마지막으로 그린 대화 세대. 다르면 이전 대화의 패널이므로 닫는다.
        messages_state = gr.State([])   # 화면에 그린 메시지의 참조값(ref) 목록. 답변을 눌렀을 때 근거를 찾는 데만 쓴다.
        token = gr.Textbox(visible=False, elem_id="sm-token")
        card_id = gr.Textbox(visible=False, elem_id="sm-card-id")

        with gr.Row(elem_id="sm-app", equal_height=False):
            # 2. 왼쪽 사이드바: 새 대화(구분된 버튼) → 탐색 메뉴 → 글씨 크기(한 줄 세그먼트)
            with gr.Column(elem_id="sm-sidebar", scale=0, min_width=0):
                gr.HTML('<div class="sm-brand"><div class="sm-brand-name">SafeMate</div>'
                        '<div class="sm-brand-sub">생활안전 도우미 · 시연용</div></div>')
                nav_new = gr.Button("새 대화", elem_id="sm-nav-new", elem_classes=["sm-new"])
                nav = {"chat": gr.Button("대화하기", elem_id="sm-nav-chat", elem_classes=["sm-nav", "sm-nav-active"]),
                       "schedule": gr.Button("내 일정", elem_id="sm-nav-schedule", elem_classes=["sm-nav"]),
                       "records": gr.Button("도움 요청 기록", elem_id="sm-nav-records", elem_classes=["sm-nav"]),
                       "guide": gr.Button("사용 안내", elem_id="sm-nav-guide", elem_classes=["sm-nav"])}
                gr.HTML('<div class="sm-side-label" id="sm-font-label">글씨 크기</div>')
                font = gr.Radio(list(FONT_CHOICES), value="기본", show_label=False, container=False,
                                label="글씨 크기", elem_id="sm-font")
                if preview:
                    state_pick = gr.Dropdown(list((preview_states or {}).keys()),
                                             value=next(iter(preview_states or {"": 0})), label="미리보기 화면 선택",
                                             elem_id="sm-preview-pick", interactive=True)
                if on_stop:
                    nav_stop = gr.Button("프로그램 종료", elem_id="sm-nav-stop", elem_classes=["sm-nav", "sm-stop"])

            # 3. 가운데 대화 영역: 상태줄 → (첫 화면 | 대화) → 근거 바로가기 → 승인 카드 → 입력창
            with gr.Column(elem_id="sm-main", scale=1, min_width=0):
                status_html = gr.HTML(render_status(None, preview), elem_id="sm-status")
                with gr.Column(elem_id="sm-welcome", visible=True) as welcome:
                    gr.HTML('<h1 class="sm-welcome-title">무엇을 도와드릴까요?</h1>'
                            '<p class="sm-welcome-text">날씨와 외출, 일정, 생활 도움을 물어보세요. '
                            '아래 질문을 누르면 입력창에 들어가요. 고친 뒤 보내셔도 돼요.<br>이름·주소·연락처 같은 개인정보는 입력하지 마세요.</p>')
                    suggest_buttons = [gr.Button(q, elem_classes=["sm-suggest"], elem_id=f"sm-suggest-{i}")
                                       for i, q in enumerate(SUGGESTIONS, start=1)]
                chat = gr.Chatbot(visible=False, elem_id="sm-chat", label="대화 내용", show_label=False,
                                  render_markdown=False, sanitize_html=True, latex_delimiters=[], buttons=[],
                                  feedback_options=None, allow_tags=False, group_consecutive_messages=False,
                                  autoscroll=True, height="100%", layout="panel")
                with gr.Row(elem_id="sm-chat-tools"):
                    evidence_latest = gr.Button("최근 답변의 근거 보기", visible=False, elem_id="sm-evidence-latest",
                                                size="sm", scale=0)
                    end_btn = gr.Button("상담 끝내기", visible=False, elem_id="sm-end", size="sm", scale=0)
                    refresh_btn = gr.Button("처리 결과 확인", visible=False, elem_id="sm-refresh", size="sm", scale=0)
                with gr.Column(elem_id="sm-card-box", visible=False) as card_box:
                    card_head = gr.HTML(elem_id="sm-card-head")
                    card_html = gr.HTML(elem_id="sm-card-body")
                    card_foot = gr.HTML(elem_id="sm-card-foot")
                    with gr.Row(elem_id="sm-card-actions"):
                        approve_btn = gr.Button("승인하기", variant="primary", elem_id="sm-approve", scale=0)
                        reject_btn = gr.Button("거절하기", variant="secondary", elem_id="sm-reject", scale=0)
                notice_html = gr.HTML(elem_id="sm-notice")
                with gr.Row(elem_id="sm-composer"):
                    msg = gr.Textbox(lines=1, max_lines=5, show_label=False, label="메시지 입력",
                                     placeholder=INPUT_PLACEHOLDER, container=False, elem_id="sm-input",
                                     autofocus=True, scale=1)
                    send_btn = gr.Button("보내기", variant="primary", elem_id="sm-send", scale=0)

            # 4. 오른쪽 정보 패널 (기본 닫힘, 대화와 따로 스크롤)
            with gr.Column(elem_id="sm-panel", visible=False, scale=0, min_width=0) as panel_col:
                with gr.Row(elem_id="sm-panel-head"):
                    panel_title = gr.HTML('<h2 class="sm-panel-title">정보</h2>')
                    panel_close = gr.Button("닫기", elem_id="sm-panel-close", size="sm", scale=0)
                sched_day = gr.Radio(["오늘", "내일"], value="오늘", show_label=False, container=False, label="날짜",
                                     visible=False, elem_id="sm-sched-day")
                panel_html = gr.HTML(elem_id="sm-panel-body")
                with gr.Column(visible=False, elem_id="sm-guide-extra") as guide_extra:
                    with gr.Accordion("개발자 정보 (발표용)", open=False, elem_id="sm-dev"):
                        dev_html = gr.HTML(render_dev(None))
                    with gr.Accordion("시연 초기화", open=False, elem_id="sm-reset"):
                        gr.HTML('<p class="sm-panel">이 화면의 가상 일정과 도움 요청 기록을 처음 상태로 되돌리고 '
                                '새 대화를 시작해요. 다른 사용자·운영 파일은 바뀌지 않아요.</p>')
                        reset_ask = gr.Button("초기화하기", elem_id="sm-reset-ask", size="sm")
                        with gr.Row(visible=False, elem_id="sm-reset-confirm") as reset_confirm:
                            reset_yes = gr.Button("정말 초기화", variant="primary", elem_id="sm-reset-yes", size="sm")
                            reset_no = gr.Button("취소", elem_id="sm-reset-no", size="sm")

        # 4-1. (8단계) 종료 확인 화면: 전체를 덮고, 확인값은 이 화면의 숨은 칸에만 넣는다.
        if on_stop:
            stop_code = gr.Textbox(visible=False, elem_id="sm-stop-code")
            with gr.Column(elem_id="sm-stop-box", visible=False) as stop_box:
                with gr.Column(elem_id="sm-stop-dialog"):
                    stop_text = gr.HTML(STOP_ASK, elem_id="sm-stop-text")
                    with gr.Row(elem_id="sm-stop-actions"):
                        stop_no = gr.Button("계속 사용하기", variant="primary", elem_id="sm-stop-no")
                        stop_yes = gr.Button("프로그램 종료", elem_id="sm-stop-yes")

        # 5. 그리기: 화면 모델 → 컴포넌트 갱신값
        all_out = [token, card_id, status_html, welcome, chat, messages_state, evidence_latest, end_btn, card_box,
                   card_head, card_html, card_foot, approve_btn, reject_btn, notice_html, msg, send_btn, dev_html,
                   gen_state, refresh_btn, nav_new, reset_ask, reset_yes]
        panel_out = [panel_kind, panel_gen, panel_col, panel_title, sched_day, panel_html, guide_extra, *nav.values()]

        def nav_updates(active: str) -> dict:
            return {btn: gr.Button(elem_classes=["sm-nav", "sm-nav-active"] if key == active else ["sm-nav"])
                    for key, btn in nav.items()}

        def render_all(vm: dict[str, Any]) -> dict:
            card = vm.get("card")
            messages = vm.get("messages") or []
            busy = bool(vm.get("busy"))
            unavailable = (vm.get("status") or {}).get("level") == "unavailable"   # 실행 불가면 입력·버튼 모두 비활성
            locked = busy or unavailable       # 처리 중·결과 미확인·실행 불가: 변경 버튼을 모두 잠근다(컨트롤러도 다시 막음)
            latest = vm.get("latest_evidence") or {}
            text = vm.get("input_text")
            parts = render_card(card)
            return {token: vm.get("token") or "", card_id: (card or {}).get("action_id") or "",
                    status_html: render_status(vm.get("status"), preview),
                    welcome: gr.Column(visible=not messages),
                    # 카드가 떠 있으면 대화 최소 높이를 줄여 카드·버튼·입력창이 먼저 보이게 한다.
                    chat: gr.Chatbot(value=chat_value(messages), visible=bool(messages),
                                     elem_classes=["sm-chat-with-card"] if card else []),
                    messages_state: [m.get("ref") for m in messages],
                    evidence_latest: gr.Button(f"최근 답변의 근거 보기 ({int(latest.get('count') or 0)}개)",
                                               visible=bool(latest.get("count")) and not card),
                    end_btn: gr.Button(visible=bool(vm.get("can_end_consultation")), interactive=not locked),
                    card_box: gr.Column(visible=bool(card)), card_head: parts["head"], card_html: parts["body"],
                    card_foot: parts["foot"],
                    approve_btn: gr.Button((card or {}).get("approve_label") or "승인하기", interactive=not locked),
                    reject_btn: gr.Button((card or {}).get("reject_label") or "거절하기", interactive=not locked),
                    notice_html: render_notice(vm.get("notice")),
                    msg: gr.Textbox(interactive=not unavailable) if text is None else
                    gr.Textbox(value=text, interactive=not unavailable),
                    send_btn: gr.Button(interactive=not locked), nav_new: gr.Button(interactive=not locked),
                    reset_ask: gr.Button(interactive=not locked), reset_yes: gr.Button(interactive=not locked),
                    dev_html: render_dev(vm.get("dev")),
                    gen_state: int(vm.get("generation") or 0),
                    # 화면 대기 한도를 넘겨 결과를 받지 못한 경우에만 보인다(백엔드의 현재 상태를 다시 읽음, 재전송 아님).
                    refresh_btn: gr.Button(visible=bool(vm.get("needs_refresh")))}

        def keep_panel() -> dict:
            return {k: gr.skip() for k in panel_out}

        def render_panel_out(panel: dict[str, Any] | None, *, set_day: bool = False) -> dict:
            """패널을 그린다. 다시 읽어도 화면보다 오래된 응답(stale)이면 아무것도 바꾸지 않는다.
            날짜 선택 버튼의 값은 사용자가 누른 그대로 둔다. (늦은 응답이 사용자의 새 선택을 되돌리지 않게, 미리보기만 예외)"""
            if panel and panel.get("stale"):
                return keep_panel()
            kind = (panel or {}).get("kind") or ""
            day_value = {"value": (panel or {}).get("day") or "오늘"} if set_day else {}
            out = {panel_kind: kind, panel_gen: int((panel or {}).get("generation") or 0),
                   panel_col: gr.Column(visible=bool(panel)),
                   panel_title: f'<h2 class="sm-panel-title">{esc(PANEL_TITLES.get(kind, "정보"))}</h2>',
                   sched_day: gr.Radio(visible=kind == "schedule", **day_value),
                   panel_html: render_panel(panel), guide_extra: gr.Column(visible=kind == "guide")}
            out.update(nav_updates(kind if kind in NAV_KEYS else "chat"))
            return out

        # 6. 이벤트 연결: 줄(concurrency_id)마다 맡는 일이 다르다.
        #    - sm-change(1개씩): 변경 작업. 대화 화면만 바꾸고 패널은 직접 바꾸지 않는다.
        #    - sm-panel(1개씩, 누른 순서대로): 패널을 바꾸는 모든 동작(열기·날짜·근거·닫기·변경 뒤 다시 읽기).
        #      순서가 바뀌지 않으므로 늦은 응답이 나중 동작(닫기·다른 날짜)을 덮지 못하고, 변경 뒤의 다시 읽기가 항상 나중에 온다.
        #    - sm-check: '처리 결과 확인'. 다른 화면의 긴 변경 작업에 막히지 않는다.
        change = {"concurrency_id": "sm-change", "concurrency_limit": 1, "trigger_mode": "once",
                  "api_visibility": "private"}
        panel_lane = {"concurrency_id": "sm-panel", "concurrency_limit": 1, "trigger_mode": "multiple",
                      "api_visibility": "private"}
        # 날짜 선택은 always_last: 앞 요청을 기다리는 동안 여러 번 눌러도 마지막 선택은 반드시 처리한다.
        day_lane = {**panel_lane, "trigger_mode": "always_last"}
        check = {"concurrency_id": "sm-check", "concurrency_limit": 2, "trigger_mode": "once",
                 "api_visibility": "private"}
        local = {"queue": False, "api_visibility": "private", "show_progress": "hidden"}

        # 화면(탭)을 닫거나 새로고침하면 그 화면의 세션에 바로 '닫힘'을 알린다(실제 정리는 백엔드가 유예 시간 뒤).
        # gr.State의 delete_callback은 탭을 닫고 1시간 뒤에야 불려 쓰지 않는다(Gradio 6.32.0에서 확인).
        close_session = getattr(controller, "close_session", None)
        page_sessions: dict[str, str] = {}      # Gradio 화면 식별값(session_hash) → 세션 id ("" = 여는 중)

        stop_gate = StopGate(on_stop, lambda: getattr(demo, "server_port", None)) if on_stop else None

        def on_unload(request: gr.Request) -> None:
            if stop_gate:
                stop_gate.cancel(request.session_hash)
            session = page_sessions.pop(request.session_hash or "", "")
            if session and callable(close_session):
                close_session(session)

        def on_load(request: gr.Request):
            page = request.session_hash or ""
            page_sessions[page] = ""
            session, vm = controller.open_session(request)
            if page in page_sessions:
                page_sessions[page] = session
            elif session and callable(close_session):
                close_session(session)          # 세션을 여는 동안 화면이 이미 닫힘
            shown = {sid: session, **render_all(vm)}
            return {**shown, **render_panel_out(vm.get("panel"), set_day=True)} if preview else shown

        demo.load(on_load, None, [sid, *all_out, *(panel_out if preview else [])], **change)
        demo.unload(on_unload)

        for button, question in zip(suggest_buttons, SUGGESTIONS):
            button.click(lambda q=question: q, None, msg, **local)

        def on_send(session: str, tok: str, text: str):
            yield from (render_all(vm) for vm in controller.send(session, tok, text))

        def sync_panel(session: str, kind: str, opened_gen: int, current_gen: int, day: str):
            """변경 작업·결과 확인이 끝난 뒤, '지금' 열려 있는 패널을 실제 상태에 맞춘다. (State는 처리 시점 값)
            이전 대화의 패널이면 닫고, 일정·기록이면 저장소를 다시 읽고, 그 밖이면 그대로 둔다."""
            if not kind:
                return keep_panel()
            if preview or opened_gen != current_gen:
                return render_panel_out(None)
            return render_panel_out(controller.panel(session, kind, day=day)) if kind in ("schedule", "records") \
                else keep_panel()

        def then_sync(event: Any) -> None:
            event.then(sync_panel, [sid, panel_kind, panel_gen, gen_state, sched_day], panel_out,
                       show_progress="hidden", **panel_lane)

        def on_press(decision: str) -> Callable:
            return lambda session, tok, action: render_all(controller.press(session, tok, action, decision))

        gr.on([msg.submit, send_btn.click], on_send, [sid, token, msg], all_out, **change)
        approved = approve_btn.click(on_press("approve"), [sid, token, card_id], all_out, **change)
        rejected = reject_btn.click(on_press("reject"), [sid, token, card_id], all_out, **change)
        end_btn.click(lambda s, t: render_all(controller.end_consultation(s, t)), [sid, token], all_out, **change)
        renewed = nav_new.click(lambda s, t: render_all(controller.new_conversation(s, t)), [sid, token], all_out,
                                **change)
        then_sync(renewed)
        if not preview:
            then_sync(approved)
            then_sync(rejected)
        if hasattr(controller, "session_view"):
            then_sync(refresh_btn.click(lambda s: render_all(controller.session_view(s)), sid, all_out, **check))

        def open_panel(kind: str) -> Callable:
            return lambda session, day: render_panel_out(controller.panel(session, kind, day=day))

        def change_day(session: str, day: str, kind: str):
            # 순서를 기다리는 사이 패널이 닫혔거나 다른 패널로 바뀌었으면 다시 열지 않는다.
            return render_panel_out(controller.panel(session, "schedule", day=day)) if kind == "schedule" else keep_panel()

        def open_evidence_for(session: str, refs: list, evt: gr.SelectData):
            # 답변 말풍선을 누르면 그 답변의 근거(참조값 ref)를 연다. 근거가 없는 답변이면 패널을 바꾸지 않는다.
            index = evt.index if isinstance(evt.index, int) else (evt.index or [None])[0]
            ref = refs[index] if isinstance(index, int) and 0 <= index < len(refs or []) else None
            return render_panel_out(controller.panel(session, "evidence", ref=ref)) if ref else keep_panel()

        for kind in ("schedule", "records", "guide"):
            nav[kind].click(open_panel(kind), [sid, sched_day], panel_out, **panel_lane)
        sched_day.input(change_day, [sid, sched_day, panel_kind], panel_out, **day_lane)
        evidence_latest.click(open_panel("evidence"), [sid, sched_day], panel_out, **panel_lane)
        chat.select(open_evidence_for, [sid, messages_state], panel_out, **panel_lane)
        for closer in (nav["chat"], panel_close):     # 닫기도 같은 줄에서: 먼저 누른 열기의 늦은 응답보다 항상 나중에 반영
            closer.click(lambda: render_panel_out(None), None, panel_out, show_progress="hidden",
                         js=CLOSE_FOCUS_JS if closer is panel_close else None, **panel_lane)
        font.input(None, font, None, js=FONT_JS, **local)
        reset_ask.click(lambda: gr.Row(visible=True), None, reset_confirm, **local)
        reset_no.click(lambda: gr.Row(visible=False), None, reset_confirm, **local)
        then_sync(reset_yes.click(lambda s, t: {**render_all(controller.reset_demo(s, t)),
                                                reset_confirm: gr.Row(visible=False)},
                                  [sid, token], [*all_out, reset_confirm], **change))

        # 6-2. (8단계) 프로그램 종료: 긴 답변이나 가득 찬 대기열에 막히지 않게 대기열을 거치지 않는다.
        #      처리 중·결과 미확인·실행 불가여도 종료할 수 있도록 render_all의 잠금 대상에 넣지 않는다.
        if stop_gate:
            gate = stop_gate
            stop_lane = {**local, "trigger_mode": "once"}
            stop_out = [stop_code, stop_text, stop_no, stop_yes]

            def stop_view(text: str, code: str = "") -> dict:
                asking, started = text == STOP_ASK, text == STOP_STARTED
                return {stop_code: code, stop_text: text, stop_no: gr.Button(visible=not started),
                        stop_yes: gr.Button(visible=asking)}

            def ask_stop(request: gr.Request):
                code = gate.open(request)
                text = STOP_ASK if code else STOP_STARTED if gate.started else STOP_REFUSED
                return {stop_box: gr.Column(visible=True), **stop_view(text, code or "")}

            def keep_using(request: gr.Request):
                gate.cancel(request.session_hash)
                return {stop_box: gr.Column(visible=False), stop_code: ""}

            def confirm_stop(code: str, request: gr.Request):
                # 이미 종료 중이면(연속 클릭·다른 탭) 종료를 다시 요청하지 않고 같은 안내만 보여 준다.
                return stop_view(STOP_STARTED if gate.confirm(request, code) or gate.started else STOP_REFUSED)

            asked = nav_stop.click(ask_stop, None, [stop_box, *stop_out], **stop_lane)
            asked.then(None, None, None, js=STOP_OPEN_JS, **local)
            kept = stop_no.click(keep_using, None, [stop_box, stop_code], **stop_lane)
            kept.then(None, None, None, js=STOP_CLOSE_JS, **local)
            confirmed = stop_yes.click(confirm_stop, stop_code, stop_out, **stop_lane)
            confirmed.then(None, None, None, js=STOP_OPEN_JS, **local)

        # 7. 디자인 미리보기: 고른 상태의 가짜 화면 모델을 그린다(백엔드 호출 없음)
        if preview and preview_states:
            def pick(name: str):
                vm = {"input_text": "", **preview_states[name]}
                vm["input_text"] = vm["input_text"] or ""
                return {**render_all(vm), **render_panel_out(vm.get("panel"), set_day=True)}
            state_pick.input(pick, state_pick, [*all_out, *panel_out], **local)

    demo.queue(default_concurrency_limit=1, max_size=16)
    return demo


# %% 8. 실행
# 핵심 요약: 127.0.0.1 전용, 공유 링크 없음, 파일 제공 경로 없음, 하단 API 링크 숨김.
def launch(demo: gr.Blocks, *, port: int = 7860, blocked: Iterable[Path] = (), block: bool = True) -> None:
    # block=False(8단계 실행기): 서버를 시작한 뒤 기다리지 않고 돌아온다. 나머지 설정은 같다.
    # quiet: 터미널에 나오는 Gradio 기본 안내(공개 링크 만들기 권유)를 끈다. 주소는 app.py가 안내한다.
    demo.launch(server_name="127.0.0.1", server_port=port, share=False, ssr_mode=False, inbrowser=False, quiet=True,
                footer_links=[], max_file_size="1mb", blocked_paths=[str(p) for p in blocked],
                theme=build_theme(), css_paths=[CSS_PATH], prevent_thread_lock=not block)
