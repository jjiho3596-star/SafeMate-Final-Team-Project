"""B기능 생활지원 상담과 승인 후 모의 실행."""

from __future__ import annotations

import json
import os
import re
import socket
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


_ROOT = Path(__file__).resolve().parent
LIVING_DATA_DIR = _ROOT / "data" / "living"
LIVING_CHROMA_DIR = _ROOT / ".safemate" / "living_chroma"
DEFAULT_ACTION_LOG = _ROOT / ".safemate" / "mock_action_log.jsonl"

_KST = timezone(timedelta(hours=9))
_LOG_LOCK = threading.Lock()
_ALLOWED_CATEGORIES = {"groceries", "daily_necessities", "other"}
_ALLOWED_URGENCY = {"normal", "soon"}
_PERSONAL_DATA_PATTERN = re.compile(
    r"(?:\b\d{2,3}[- ]?\d{3,4}[- ]?\d{4}\b|"
    r"\b\d{6}[- ]?[1-4]\d{6}\b|"
    r"(?:시|도|구|군|동|읍|면|로|길)\s*\d)"
)
_TOKEN_PATTERN = re.compile(r"[가-힣A-Za-z0-9]+")


class _OllamaInvalidResponseError(Exception):
    pass


def _now_iso() -> str:
    return datetime.now(_KST).isoformat(timespec="seconds")


def _base_result(
    *,
    status: str,
    detail_code: str | None,
    message: str,
    route: str,
    answer: str,
    conversation_state: dict,
    missing_fields: list[str] | None = None,
    clarification: dict | None = None,
    proposed_action: dict | None = None,
    usage: dict | None = None,
    tool_trace: list[dict] | None = None,
    limitations: list[str] | None = None,
    living_evidence: list[dict] | None = None,
) -> dict:
    return {
        "status": status,
        "detail_code": detail_code,
        "message": message,
        "route": route,
        "answer": answer or "죄송해요. 지금은 생활지원 답변을 준비하지 못했어요.",
        "conversation_state": conversation_state,
        "missing_fields": missing_fields or [],
        "clarification": clarification,
        "requires_user_confirmation": proposed_action is not None,
        "proposed_action": proposed_action,
        "usage": usage or {"llm_calls": 0},
        "tool_trace": tool_trace or [],
        "limitations": limitations or [],
        "living_evidence": living_evidence or [],
    }


def _error_result(
    status: str,
    detail_code: str,
    message: str,
    conversation_state: dict,
    *,
    tool_trace: list[dict] | None = None,
    living_evidence: list[dict] | None = None,
    llm_calls: int = 0,
) -> dict:
    return _base_result(
        status=status,
        detail_code=detail_code,
        message=message,
        route="error",
        answer="죄송해요. 지금은 생활지원 답변을 준비하지 못했어요.",
        conversation_state=conversation_state,
        usage={"llm_calls": llm_calls},
        tool_trace=tool_trace,
        living_evidence=living_evidence,
    )


def _request_parts(request: dict | str) -> tuple[str, dict | None]:
    if isinstance(request, str):
        user_message = request.strip()
        context = None
    elif isinstance(request, dict):
        user_message = request.get("user_message")
        context = request.get("context")
        if not isinstance(user_message, str):
            raise ValueError("user_message_must_be_string")
        if context is not None and not isinstance(context, dict):
            raise ValueError("context_must_be_dict")
        if context is not None:
            try:
                json.dumps(context, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("context_must_be_json_serializable") from exc
        user_message = user_message.strip()
    else:
        raise ValueError("request_must_be_string_or_dict")
    if not user_message:
        raise ValueError("empty_user_message")
    if len(user_message) > 600:
        raise ValueError("user_message_too_long")
    return user_message, context


def _local_ollama_config() -> tuple[str, str]:
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    parsed = urlparse(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("ollama_must_be_local")
    model = (
        os.environ.get("B_OLLAMA_MODEL")
        or os.environ.get("OLLAMA_MODEL")
        or "qwen2.5:3b"
    )
    return base_url, model


# %% (6단계) Ollama 생성 옵션
# 핵심 요약: A(outing_decision)와 같은 환경변수 규칙으로 시간 제한·문맥 길이·생성 길이를 정한다.
# 문맥 길이(num_ctx)가 A와 다르면 A↔B를 오갈 때마다 Ollama가 모델을 다시 올리고, 30초 고정 시간 제한은
# Colab 콜드 스타트(모델 적재 약 58초)를 견디지 못했다. 환경변수는 읽기만 하고 바꾸지 않는다.
def _ollama_options() -> dict:
    """{"timeout", "num_ctx", "num_predict"}. 범위를 벗어나면 ValueError(설정 오류)."""
    timeout = float(os.environ.get("OLLAMA_TIMEOUT", "120"))
    num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
    num_predict = int(os.environ.get("OLLAMA_MAX_TOKENS", "1024"))
    if not (0 < timeout <= 1800 and 2048 <= num_ctx <= 131072 and 128 <= num_predict <= 4096):
        raise ValueError("ollama_options_invalid")
    return {"timeout": timeout, "num_ctx": num_ctx, "num_predict": num_predict}


# 모델 출력 형식 (Ollama 구조화 출력). A처럼 null을 쓰지 않고, 모르는 수량은 0으로 받아 Python이 None으로 바꾼다.
# (8단계 실측) 목록 길이를 정하지 않으면 모델이 같은 물품을 생성 한도까지 반복해 답이 잘렸다. 명세의 물품 한도(20개)로 제한한다.
_MAX_ITEMS = 20
_INTENTS = ("living_support", "request_caregiver_help", "withdraw", "out_of_scope")
LIVING_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(_INTENTS)},
        "category": {"type": "string", "enum": sorted(_ALLOWED_CATEGORIES)},
        "items": {"type": "array", "maxItems": _MAX_ITEMS, "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "quantity": {"type": "integer"}, "unit": {"type": "string"}},
            "required": ["name", "quantity", "unit"], "additionalProperties": False}},
        "remove_items": {"type": "array", "maxItems": _MAX_ITEMS, "items": {"type": "string"}},
        "urgency": {"type": "string", "enum": sorted(_ALLOWED_URGENCY)},
        "answer": {"type": "string"},
    },
    "required": ["intent", "category", "items", "remove_items", "urgency", "answer"],
    "additionalProperties": False,
}


def _ollama_chat(system_prompt: str, user_prompt: str) -> str:
    base_url, model = _local_ollama_config()
    options = _ollama_options()
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "format": LIVING_SCHEMA,
            "options": {"temperature": 0, "num_ctx": options["num_ctx"], "num_predict": options["num_predict"]},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        base_url + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=options["timeout"]) as response:
        try:
            response_body = response.read().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _OllamaInvalidResponseError("ollama_response_not_utf8") from exc
    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise _OllamaInvalidResponseError("ollama_response_not_json") from exc
    if not isinstance(payload, dict):
        raise _OllamaInvalidResponseError("ollama_response_not_object")
    # (8단계 실측) HTTP 200이어도 길이 제한으로 잘린 답은 쓰지 않는다. JSON이 완전해 보여도 끝까지 생성한 답이 아니다. (A와 같은 기준)
    if payload.get("done_reason") == "length":
        raise _OllamaInvalidResponseError("ollama_output_truncated")
    response_message = payload.get("message")
    if not isinstance(response_message, dict):
        raise _OllamaInvalidResponseError("ollama_message_not_object")
    content = response_message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise _OllamaInvalidResponseError("ollama_empty_response")
    return content


def _document_values(document: Any) -> dict | None:
    if isinstance(document, dict):
        content = document.get("content", document.get("page_content"))
        metadata = document.get("metadata", document)
    else:
        content = getattr(document, "page_content", None)
        metadata = getattr(document, "metadata", {})
    if not isinstance(content, str) or not content.strip():
        return None
    metadata = metadata if isinstance(metadata, dict) else {}
    page = metadata.get("pdf_page")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        page = None
    values = {
        "content": content,
        "title": _optional_string(metadata.get("title", metadata.get("source_name"))),
        "publisher": _optional_string(metadata.get("publisher")),
        "url": _optional_string(metadata.get("url")),
        "pdf_page": page,
    }
    # (6단계) 출처 확인용 선택 키: 자료에 실제로 있을 때만 넣는다. (필수 키 5개는 그대로)
    for key in ("region", "doc_type", "checked_date", "source_file", "chunk_id"):
        if _optional_string(metadata.get(key)):
            values[key] = metadata[key]
    similarity = metadata.get("similarity")
    if isinstance(similarity, (int, float)) and not isinstance(similarity, bool):
        values["similarity"] = float(similarity)
    return values


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _load_pdf_documents(path: Path) -> list[dict]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("living_pdf_support_requires_pypdf") from exc

    reader = PdfReader(str(path))
    metadata = reader.metadata or {}
    title = _optional_string(metadata.get("/Title")) or path.stem
    publisher = _optional_string(metadata.get("/Publisher"))
    url = _optional_string(metadata.get("/URL"))
    documents = []
    for page_number, page in enumerate(reader.pages, start=1):
        content = page.extract_text()
        if not isinstance(content, str) or not content.strip():
            continue
        documents.append(
            {
                "content": content,
                "title": title,
                "publisher": publisher,
                "url": url,
                "pdf_page": page_number,
            }
        )
    return documents


def _load_local_documents() -> list[dict]:
    documents: list[dict] = []
    if not LIVING_DATA_DIR.exists():
        return documents
    for path in sorted(LIVING_DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".txt", ".md", ".json", ".pdf"}:
            continue
        if suffix == ".pdf":
            documents.extend(_load_pdf_documents(path))
            continue
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise OSError(f"living_document_read_failed:{path.name}") from exc
        if suffix == ".json":
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"living_document_invalid_json:{path.name}") from exc
            entries = parsed if isinstance(parsed, list) else [parsed]
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                normalized = _document_values(entry)
                if normalized:
                    documents.append(normalized)
        elif raw.strip():
            documents.append(
                {
                    "content": raw,
                    "title": path.stem,
                    "publisher": None,
                    "url": None,
                    "pdf_page": None,
                }
            )
    return documents


def _search_living_evidence(query: str, index: Any) -> list[dict]:
    """Search the B-only index, or local living documents when no index is supplied.

    A persistent index passed here should be prepared from LIVING_DATA_DIR and stored
    under LIVING_CHROMA_DIR by the application at startup.
    """
    if index is None:
        documents = _load_local_documents()
        tokens = set(_TOKEN_PATTERN.findall(query.lower()))
        ranked = []
        for document in documents:
            content_tokens = set(_TOKEN_PATTERN.findall(document["content"].lower()))
            score = len(tokens & content_tokens)
            if score:
                ranked.append((score, document))
        ranked.sort(key=lambda result: result[0], reverse=True)
        return [document for _, document in ranked[:4]]

    if callable(getattr(index, "similarity_search", None)):
        results = index.similarity_search(query, k=4)
    elif callable(getattr(index, "search", None)):
        results = index.search(query)
    else:
        raise TypeError("index_must_support_similarity_search_or_search")
    if not isinstance(results, (list, tuple)):
        raise TypeError("living_search_result_must_be_a_list")
    evidence = []
    for result in results:
        normalized = _document_values(result)
        if normalized:
            evidence.append(normalized)
    return evidence[:4]


def _clean_state(state: dict | None) -> dict:
    if state is None:
        return {"turn": 0, "pending_category": None, "pending_items": []}
    if not isinstance(state, dict):
        raise ValueError("conversation_state_must_be_dict")
    turn = state.get("turn", 0)
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        raise ValueError("conversation_state_turn_invalid")
    pending_category = state.get("pending_category")
    if not isinstance(pending_category, str) or pending_category not in _ALLOWED_CATEGORIES:
        pending_category = None
    pending_items = state.get("pending_items", [])
    if not isinstance(pending_items, list):
        pending_items = []
    safe_items = []
    for item in pending_items[:20]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        quantity = item.get("quantity")
        unit = item.get("unit", "")
        if (
            isinstance(name, str)
            and 1 <= len(name.strip()) <= 40
            and (quantity is None or (isinstance(quantity, int) and not isinstance(quantity, bool) and 1 <= quantity <= 99))
            and isinstance(unit, str)
            and len(unit) <= 10
            and not _PERSONAL_DATA_PATTERN.search(unit)
            and not _PERSONAL_DATA_PATTERN.search(name)
        ):
            safe_items.append({"name": name.strip(), "quantity": quantity, "unit": unit})
    cleaned = {"turn": turn, "pending_category": pending_category, "pending_items": safe_items}
    # (6단계) 선택 키: 확인한 거주 지역(시·도 이름만), 지역 질문 중인지와 그때의 원래 질문.
    # 값이 있을 때만 넣는다. (상세 주소는 받지도 저장하지도 않는다)
    region = state.get("region")
    if isinstance(region, str) and region in _REGION_NAMES:
        cleaned["region"] = region
    if state.get("pending_question") == "region":
        query = state.get("pending_query")
        if isinstance(query, str) and 0 < len(query) <= 600:
            cleaned["pending_question"] = "region"
            cleaned["pending_query"] = query
    if state.get("region_asked") is True:
        cleaned["region_asked"] = True
    return cleaned


def _normalize_items(value: Any) -> list[dict]:
    if not isinstance(value, list):
        raise ValueError("items_must_be_list")
    if len(value) > 20:
        raise ValueError("too_many_items")
    items = []
    for raw_item in value:
        if not isinstance(raw_item, dict):
            raise ValueError("item_must_be_object")
        if set(raw_item) - {"name", "quantity", "unit"}:
            raise ValueError("item_contains_unsupported_fields")
        name = raw_item.get("name")
        quantity = raw_item.get("quantity")
        unit = raw_item.get("unit", "")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
            raise ValueError("item_name_invalid")
        if _PERSONAL_DATA_PATTERN.search(name):
            raise ValueError("personal_data_not_allowed")
        if quantity is not None and (
            not isinstance(quantity, int)
            or isinstance(quantity, bool)
            or not 1 <= quantity <= 99
        ):
            raise ValueError("item_quantity_invalid")
        if not isinstance(unit, str) or len(unit) > 10:
            raise ValueError("item_unit_invalid")
        if _PERSONAL_DATA_PATTERN.search(unit):
            raise ValueError("personal_data_not_allowed")
        items.append({"name": name.strip(), "quantity": quantity, "unit": unit})
    return items


def _merge_items(previous: list[dict], current: list[dict]) -> list[dict]:
    if not current:
        return previous
    merged = [dict(item) for item in previous]
    for item in current:
        match = next(
            (existing for existing in merged if existing["name"] == item["name"]),
            None,
        )
        if match is None:
            merged.append(dict(item))
        elif item["quantity"] is not None:
            match.update(item)
    return merged[:20]


def build_help_message(
    category: str,
    items: list[dict],
    note: str = "",
) -> str:
    if not isinstance(category, str) or category not in _ALLOWED_CATEGORIES:
        raise ValueError("category_invalid")
    normalized_items = _normalize_items(items)
    if not normalized_items:
        raise ValueError("items_invalid")
    if any(item["quantity"] is None for item in normalized_items):
        raise ValueError("item_quantity_missing")
    if not isinstance(note, str) or len(note) > 200:
        raise ValueError("note_invalid")
    if _PERSONAL_DATA_PATTERN.search(note):
        raise ValueError("personal_data_not_allowed")

    need = {
        "groceries": "장보기",
        "daily_necessities": "생필품 구매",
        "other": "생활",
    }[category]
    listed = ", ".join(
        f"{item['name']} {item['quantity']}{item['unit']}"
        for item in normalized_items
    )
    message = (
        f"어르신께서 {need}에 어려움을 겪고 계십니다. "
        f"필요한 물품은 {listed}입니다. 구매에 도움을 부탁드립니다."
    )
    if note:
        message += f" 참고: {note}"
    if len(message) > 300:
        raise ValueError("message_too_long")
    return message


def _parse_model_output(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("model_output_not_string")
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("model_output_not_json") from exc
    if not isinstance(result, dict):
        raise ValueError("model_output_not_object")
    return result


# %% (6단계) 물품·수량 근거 확인
# 핵심 요약: LLM이 정리한 수량은 사용자가 이번 발화에서 그 물품 가까이에 직접 말한 수량과 같을 때만 인정한다.
# 근거가 없거나 다르면 수량을 비워(None) 다시 묻는다. "1개"처럼 임의로 채우지 않는다. (명세 2.4 payload.message 규칙)
_NATIVE_NUMBERS = {"하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "석": 3, "넷": 4, "네": 4, "넉": 4,
                   "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
# (8단계 실측) '쌀 1포대'가 카드에 '쌀 1'로 나와 포대·자루·다발·송이를 추가했다.
# 한 글자 단위(포·갑·컵·매)는 '한 매장'처럼 다른 낱말을 수량으로 읽을 수 있어 추가하지 않는다.
_COUNTERS = ("포대|자루|다발|송이|개입|개|병|팩|봉지|봉|판|통|박스|상자|묶음|단|포기|마리|캔|줄|롤|장|권|켤레|벌|세트|인분|알|모|근|"
             "킬로그램|킬로|kg|그램|g|리터|L|ml")
_NUMBER_WORD = r"(?:(?:열|스물|스무)?(?:하나|다섯|여섯|일곱|여덟|아홉|둘|셋|넷|한|두|세|석|네|넉)|열|스물|스무)"
# 숫자는 단위가 없어도, 고유어 수사는 단위가 붙거나 홀로 쓰인 형태(하나·둘·셋…)일 때만 수량으로 본다.
# ('한 번', '세요', '네, 맞아요' 같은 말을 수량으로 읽지 않기 위함)
_QUANTITY_PATTERN = re.compile(
    rf"(?<![\d가-힣])(?P<num>\d{{1,2}}|{_NUMBER_WORD})\s*(?P<unit>{_COUNTERS})?(?![\d])")
_STANDALONE = {"하나", "둘", "셋", "넷", "다섯", "여섯", "일곱", "여덟", "아홉", "열", "스물"}
_EACH_PATTERN = re.compile(r"씩|각각|모두|전부|다\s")
_REMOVE_PATTERN = re.compile(r"빼|필요\s*없|안\s*사|제외|말고")
_WITHDRAW_PATTERN = re.compile(
    r"됐어|됐습니다|됐다|괜찮아|괜찮습니다|필요\s*없|안\s*할래|안\s*해도|안\s*할게|그만|취소|하지\s*마|없던\s*걸로|"
    r"나중에|다음에|요청\s*안|부탁\s*안|안\s*부탁|안\s*시킬|그냥\s*둬")


def _number_value(word: str) -> int | None:
    """'두'→2, '열두'→12, '스무'→20, '3'→3. 읽을 수 없으면 None."""
    if word.isdigit():
        return int(word)
    base = 0
    for prefix, value in (("스물", 20), ("스무", 20), ("열", 10)):
        if word.startswith(prefix):
            base, word = value, word[len(prefix):]
            break
    if not word:
        return base or None
    unit = _NATIVE_NUMBERS.get(word)
    return base + unit if unit else None


def _quantities(text: str) -> list[dict]:
    """발화의 수량 표현 목록 [{"value", "unit", "start", "end"}]"""
    found = []
    for match in _QUANTITY_PATTERN.finditer(text):
        word, unit = match.group("num"), match.group("unit") or ""
        if not word.isdigit() and not unit:
            # 단위 없는 고유어는 홀로 쓰인 형태이고 뒤에 한글 낱말이 바로 붙지 않을 때만 인정한다. (예: "둘이요"는 인정)
            tail = text[match.end():match.end() + 2]
            if word not in _STANDALONE or (tail[:1] and re.match(r"[가-힣]", tail[:1]) and not tail.startswith(("이", "요", "만", "씩", "랑", "하", "과", "와", "도"))):
                continue
        value = _number_value(word)
        if value is not None and 1 <= value <= 99:
            found.append({"value": value, "unit": unit, "start": match.start(), "end": match.end()})
    return found


def _ground_items(items: list[dict], user_message: str, previous: list[dict]) -> list[dict]:
    """LLM 물품 목록의 수량·단위를 이번 발화의 근거로 다시 정한다. 이름 근거 확인은 호출 전에 끝나 있다."""
    names = [item["name"] for item in items] + [item["name"] for item in previous]
    spoken = _quantities(user_message)
    confirmed = {item["name"]: item for item in previous if item["quantity"] is not None}
    waiting = [item["name"] for item in previous if item["quantity"] is None]
    grounded = []
    for item in items:
        name, quantity = item["name"], item["quantity"]
        position = user_message.find(name)
        text_value: dict | None = None
        if position >= 0:
            # 1. 이름을 말했으면, 이름 뒤부터 다음 물품 이름 전까지(최대 15자)의 첫 수량만 그 물품의 수량이다.
            end = position + len(name)
            stop = min([user_message.find(other, end) for other in names if other != name and user_message.find(other, end) >= 0]
                       + [end + 15])
            text_value = next((q for q in spoken if end <= q["start"] < stop), None)
        elif name in waiting and len(spoken) == 1 and (len(waiting) == 1 or _EACH_PATTERN.search(user_message)):
            # 2. "두 개"처럼 수량만 답한 경우: 수량을 묻던 물품이 하나뿐이거나 '씩·각각'이 있을 때만 인정한다.
            text_value = spoken[0]
        elif name in confirmed:
            # 3. 이번에 말하지 않은 물품은 이전 턴에 확인한 값을 그대로 쓴다. (LLM이 바꾼 값은 쓰지 않음)
            grounded.append(dict(confirmed[name]))
            continue
        if text_value is not None and quantity == text_value["value"]:
            grounded.append({"name": name, "quantity": quantity, "unit": text_value["unit"]})
        else:
            # 근거가 없거나 LLM 값과 다르면 수량을 비운다. (이전에 확인한 값이 있으면 병합 단계에서 유지됨)
            grounded.append({"name": name, "quantity": None, "unit": ""})
    return grounded


def _removed_names(requested: Any, user_message: str, current: list[dict]) -> set[str]:
    """LLM의 remove_items 중, 이름과 '빼·필요 없' 같은 말이 이번 발화에 실제로 있는 것만 지운다."""
    if not isinstance(requested, list) or not _REMOVE_PATTERN.search(user_message):
        return set()
    known = {item["name"] for item in current}
    return {name for name in requested if isinstance(name, str) and name in known and name in user_message}


# %% (6단계) 지역 확인
# 핵심 요약: 시·도 이름(인천은 구·군 이름 포함)만 찾는다. 인천광역시 자료는 인천 거주가 확인됐거나 사용자가 인천을 직접 물었을 때만
# 답변 근거로 쓴다. 상세 주소는 찾지도 저장하지도 않는다.
_REGION_WORDS = {
    "서울": "서울", "부산": "부산", "대구": "대구", "인천": "인천", "광주": "광주", "대전": "대전", "울산": "울산",
    "세종": "세종", "경기": "경기", "강원": "강원", "충북": "충북", "충청북": "충북", "충남": "충남", "충청남": "충남",
    "전북": "전북", "전라북": "전북", "전남": "전남", "전라남": "전남", "경북": "경북", "경상북": "경북",
    "경남": "경남", "경상남": "경남", "제주": "제주",
    "부평": "인천", "계양": "인천", "남동구": "인천", "연수구": "인천", "미추홀": "인천", "강화": "인천", "옹진": "인천",
    "송도": "인천", "청라": "인천", "검단": "인천", "영종": "인천",
}
_REGION_NAMES = set(_REGION_WORDS.values())
_REGION_PATTERN = re.compile("|".join(sorted(_REGION_WORDS, key=len, reverse=True)))
_RESIDENCE_PATTERN = re.compile(rf"({_REGION_PATTERN.pattern})[가-힣\s]{{0,8}}?(?:살|사는|삽니다|거주|사세요)")
_MEAL_PATTERN = re.compile(r"식사|밥|급식|도시락|배달|경로식당|반찬|끼니")
REGIONAL_DOCS = {"인천": "인천광역시"}


def _regions(text: str) -> list[str]:
    return [_REGION_WORDS[m.group(0)] for m in _REGION_PATTERN.finditer(text)]


def _residence(text: str) -> str | None:
    """'인천 부평에 사는데'처럼 사는 곳을 말한 경우의 시·도 이름"""
    match = _RESIDENCE_PATTERN.search(text)
    return _REGION_WORDS[match.group(1)] if match else None


def _filter_region(evidence: list[dict], residence: str | None, asked: str) -> tuple[list[dict], list[dict]]:
    """(답변 근거로 쓸 자료, 지역이 맞지 않아 뺀 자료). 지역 표시가 없는 자료(전국·예전 형식)는 그대로 쓴다."""
    mentioned = set(_regions(asked))
    allowed, withheld = [], []
    for item in evidence:
        region = item.get("region")
        if region in REGIONAL_DOCS and region != residence and region not in mentioned:
            withheld.append(item)
        else:
            allowed.append(item)
    return allowed, withheld


# %% (6단계) 답변 근거 검사
# 핵심 요약: 복지제도·기관·전화번호·금액·나이·운영시간 같은 사실은 이번 턴에 LLM에 넘긴 공식 자료 원문으로만 확인한다.
# 사용자 발화는 사실 근거로 쓰지 않는다. 하나라도 근거가 없으면 LLM 답변 대신 출처 기반 대체 답변을 쓴다.
_FACT_TERMS = ("노인맞춤돌봄", "푸드뱅크", "푸드마켓", "경로식당", "무료급식", "식사배달", "도시락", "반찬", "긴급복지",
               "기초연금", "기초생활", "차상위", "의료급여", "장기요양", "바우처", "행정복지센터", "주민센터", "주민자치센터",
               "복지관", "보건소", "생활지원사", "사회복지사", "노인일자리", "방문요양", "외출동행", "보건복지상담센터",
               "지원금", "수당")
_TERM_ALIASES = {"주민센터": ("주민센터", "주민자치센터", "행정복지센터"), "식사배달": ("식사배달", "식사 배달")}
_GUARANTEE_PATTERN = re.compile(r"(반드시|무조건|확실히|틀림없이|100\s*%|보장)[^.。!?]{0,12}(받|지원|대상|선정|드립|됩니다|돼요)")
_RRN_PATTERN = re.compile(r"\b\d{6}[- ]?[1-4]\d{6}\b")
DISCLAIMER = "실제 지원 대상과 내용은 해당 기관 확인이 필요해요."
NO_EVIDENCE_ANSWER = ("공식 생활지원 자료에서 확인한 내용이 없어 제도나 기관 정보를 "
                      "안내드리기 어려워요. 필요한 생활 도움을 말씀해 주세요.")


def _answer_problems(answer: str, evidence: list[dict]) -> list[str]:
    """답변에서 근거를 확인하지 못한 사실 목록. 비어 있으면 통과."""
    # (6단계 실측 D4) 공식 출처 정보인 문서 제목·발행 기관도 근거다. (예: 제목의 '보건복지상담센터 129')
    source = " ".join(" ".join(str(item.get(key) or "") for key in ("content", "title", "publisher")) for item in evidence)
    plain_source = re.sub(r"[\s,]", "", source)
    problems = []
    # 1. 숫자(전화번호·금액·나이·시간): 쉼표·공백을 뺀 숫자 덩어리가 자료 원문에 있어야 한다.
    for token in re.findall(r"\d[\d,\-]*\d|\d", answer):
        digits = re.sub(r"[,\-]", "", token)
        if digits not in plain_source.replace("-", ""):
            problems.append(f"number:{token}")
    # 2. 지원제도·기관 이름: 자료 원문에 있어야 한다. (사용자가 먼저 말한 이름이어도 사실 근거로 보지 않음)
    for term in _FACT_TERMS:
        if term in answer and not any(alias in source for alias in _TERM_ALIASES.get(term, (term,))):
            problems.append(f"term:{term}")
    # 3. 수급·지원을 보장하는 표현, 주민등록번호 형식
    if _GUARANTEE_PATTERN.search(answer):
        problems.append("guarantee")
    if _RRN_PATTERN.search(answer):
        problems.append("personal_data")
    return problems


def _first_sentence(text: str, limit: int = 150) -> str:
    """원문 조각의 첫 문장 (소제목 줄을 건너뜀). 고쳐 쓰지 않고 앞부분만 자른다."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not re.match(r"^\d+\.\s", line.strip())]
    body = " ".join(lines) or " ".join(text.split())
    match = re.search(r"^(.{10,}?(?:다|요)\.)", body)
    sentence = match.group(1) if match else body
    return sentence if len(sentence) <= limit else sentence[:limit].rstrip() + "…"


def _fallback_answer(evidence: list[dict]) -> str:
    """출처 기반 대체 답변: 검색된 자료의 제목·기관과 원문 첫 문장만 쓴다."""
    lines, seen = ["공식 자료에서 관련 안내를 찾았어요."], set()
    for item in evidence:
        key = item.get("title") or item["content"][:20]
        if key in seen:
            continue
        seen.add(key)
        label = f"{item.get('title') or '생활지원 자료'}({item.get('publisher') or '기관 확인 필요'})"
        lines.append(f"• {label}: {_first_sentence(item['content'])}")
        if len(seen) == 2:
            break
    return "\n".join(lines)


# %% (6단계) 상담 결과 묶음
def _close_state(state: dict, turn: int, region: str | None) -> dict:
    """요청 정보를 비운 새 상태. 확인한 거주 지역(시·도)은 같은 상담 동안 유지한다."""
    new_state = {"turn": turn, "pending_category": None, "pending_items": []}
    if region:
        new_state["region"] = region
    if state.get("region_asked"):
        new_state["region_asked"] = True
    return new_state


def _simple_ok(answer: str, state: dict, region: str | None, decision: str, trace: list[dict], llm_calls: int) -> dict:
    """철회·화제 전환처럼 제안 없이 끝내는 정상 결과"""
    result = _base_result(status="ok", detail_code=None, message="", route="living_support", answer=answer,
                          conversation_state=_close_state(state, state["turn"] + 1, region),
                          usage={"llm_calls": llm_calls}, tool_trace=trace)
    result["decision"] = {"type": decision}
    return result


WITHDRAWN_ANSWER = "알겠어요. 보호자 도움 요청은 진행하지 않을게요. 다른 도움이 필요하시면 말씀해 주세요."
OUT_OF_SCOPE_ANSWER = "생활지원 상담을 마쳤어요. 날씨나 일정 같은 다른 질문은 한 번 더 말씀해 주세요."
REGION_QUESTION = ("식사 지원은 지역마다 달라요. 어느 지역(시·도)에 사시는지 알려 주시면 그 지역 자료가 있는지 확인해 볼게요. "
                   "예: 인천, 서울")
_CATEGORY_WORDS = {"groceries": "장보기", "daily_necessities": "생필품", "other": "생활"}

# (6단계 실측 보완) 물품이 아닌 말(활동·서비스 이름)은 도움 요청 물품에서 뺀다. (예: 모델이 '장보기 1회'를 물품으로 냄)
_NON_GOODS_PATTERN = re.compile(r"장보기|장\s*보|쇼핑|외출|도움|서비스|식사|배달|급식|상담|지원|돌봄|병원|산책|동행")
_NEED_PATTERN = re.compile(r"필요|떨어|사다|사\s*와|사\s*줘|사\s*다\s*줘|구매|부족|없어|다\s*썼")
_SHOP_PATTERN = re.compile(r"장보기|장\s*보|장을\s*보|장\s*봐|사다|사\s*와|사\s*줘")
_INFO_PATTERN = re.compile(r"서비스|제도|어디|기관|신청|지원\s*(을|받)|있을까|있어\?|있나|방법|알려")
OFFER_QUESTION = "필요한 물품과 수량을 말씀해 주시면 보호자께 장보기 도움을 요청할 수 있어요. (예: 우유 두 개, 계란 한 판)"


def _checked_info_answer(answer: str, evidence: list[dict], region: str | None,
                         limitations: list[str], trace: list[dict]) -> str:
    """생활지원 안내 답변: 근거가 없으면 고정 안내, 근거 없는 사실이 있으면 출처 기반 대체 답변, 인천 자료·확인 문장 표시"""
    if not evidence:
        limitations.append("공식 생활지원 자료에서 근거를 찾지 못했습니다.")
        return NO_EVIDENCE_ANSWER
    problems = _answer_problems(answer, evidence)
    if problems:
        limitations.append("답변에 공식 자료로 확인하지 못한 내용이 있어 자료 원문으로 안내했습니다: " + ", ".join(problems))
        trace.append({"tool": "answer_check", "status": "fallback", "problems": problems})
        answer = _fallback_answer(evidence)
    else:
        trace.append({"tool": "answer_check", "status": "ok"})
    regional = [item for item in evidence if item.get("region") in REGIONAL_DOCS]
    if regional:
        title = regional[0].get("title") or "생활지원 자료"
        answer = answer.strip() + f"\n※ 참고한 자료 중 '{title}'은(는) 인천광역시 정책이에요."
        if region and region != "인천":
            answer += f" 말씀하신 거주 지역({region})에는 적용되지 않을 수 있어요."
    return answer.strip() + "\n" + DISCLAIMER

SYSTEM_PROMPT = (
    "너는 SafeMate B 생활지원 상담의 정보 추출 및 답변 도우미다. "
    "반드시 JSON 객체로만 답하고, 아래 키를 사용한다: "
    "intent, category, items, remove_items, urgency, answer. "
    "intent는 request_caregiver_help, living_support, withdraw, out_of_scope 중 하나다. "
    "보호자에게 물건을 사다 달라는 등 도움 요청이면 request_caregiver_help, 생활지원 제도·기관 안내면 living_support, "
    "진행 중인 요청을 그만두거나 필요 없다고 하면 withdraw, 날씨·일정처럼 생활지원과 관계없는 말이면 out_of_scope다. "
    "conversation_state에 pending_items가 있으면 현재 발화가 그 정보의 보충인지 먼저 확인한다. "
    "물품·수량 보충이면 intent는 request_caregiver_help로 유지한다. "
    "items는 [{name, quantity, unit}] 형식이며, 사용자가 직접 말한 물품과 수량만 쓴다. 모르는 수량은 0으로 둔다. "
    "remove_items에는 사용자가 빼 달라고 한 물품 이름만 쓴다. "
    "공식 지원제도·기관·조건·전화번호·금액에 관한 주장은 제공된 living_evidence에 있는 내용만 말한다. "
    "region이 '인천'인 자료는 인천광역시 정책이라고 밝히고, 다른 지역에도 적용된다고 말하지 않는다. "
    "지원 대상이 된다거나 지원을 받을 수 있다고 보장하지 않는다. "
    "근거가 없으면 공식 자료에서 확인하지 못했다고 말한다. "
    "요청에 없는 물품·수량·사정은 만들지 않는다. 이름, 전화번호, 주소, 보호자 연락처를 "
    "묻거나 출력하지 않는다. 보호자는 역할명 caregiver로만 표현한다. "
    "승인·실행이 끝난 것처럼 말하지 않는다. answer는 어르신이 읽기 쉬운 짧은 한국어 문장으로 쓴다."
)


def run_living_support(
    request: dict | str,
    *,
    device: str | None = None,
    index: Any = None,
    conversation_state: dict | None = None,
) -> dict:
    """생활지원 정보를 상담하고, 필요한 경우 보호자 도움을 승인 대기 상태로 제안한다.

    (6단계 보완) 물품·수량은 사용자 발화로, 제도·기관 같은 사실은 검색된 공식 자료로만 확인한다.
    요청 철회·화제 전환을 처리하고, 인천광역시 자료는 지역이 맞을 때만 근거로 쓴다."""
    del device  # 호출 호환성을 위한 자리이며 B 색인 장치는 앱 시작 시 설정한다.
    # 1. 상태·입력 검사 (팀원 원본과 같음)
    try:
        state = _clean_state(conversation_state)
    except ValueError as exc:
        return _error_result(
            "tool_error",
            "conversation_state",
            str(exc),
            {},
        )
    previous_state = dict(state)
    try:
        user_message, context = _request_parts(request)
    except ValueError as exc:
        return _base_result(
            status="needs_input",
            detail_code=str(exc),
            message=str(exc),
            route="needs_clarification",
            answer="어떤 생활지원이 필요하신지 말씀해 주세요.",
            conversation_state=previous_state,
            missing_fields=["request"],
            clarification={
                "fields": ["request"],
                "question": "어떤 생활지원이 필요하신지 말씀해 주세요.",
                "reasons": {"request": "요청 내용을 확인할 수 없습니다."},
            },
        )

    # 2. (6단계) 진행 중인 요청의 철회: 물품 이름·수량 없이 '됐어·필요 없어' 같은 말만 하면 LLM을 부르지 않고 끝낸다.
    pending_names = [item["name"] for item in state["pending_items"]]
    asking = bool(state.get("pending_category") or pending_names or state.get("pending_question"))
    region = _residence(user_message) or state.get("region")
    if (asking and _WITHDRAW_PATTERN.search(user_message)
            and not any(name in user_message for name in pending_names) and not _quantities(user_message)):
        return _simple_ok(WITHDRAWN_ANSWER, state, region, "withdrawn", [{"tool": "withdraw_check", "status": "ok"}], 0)

    # 3. (6단계) 지역 질문에 대한 대답이면 원래 질문으로 다시 검색한다. 지역이 아닌 긴 말이면 새 질문으로 본다.
    region_turn = state.get("pending_question") == "region"
    query = user_message
    if region_turn:
        replied = _regions(user_message)
        if replied or len(user_message) <= 10:
            region = replied[0] if replied else region
            query = state["pending_query"]
        else:
            region_turn = False
    asked_text = query + (" " + user_message if region_turn else "")

    # 4. 검색 (팀원 원본: 색인 객체가 있으면 벡터 검색, 없으면 단순 단어 검색). 오류는 tool_error로 알린다.
    search_terms = [query]
    if context:
        search_terms.extend(
            str(value) for value in context.values() if isinstance(value, (str, int, float))
        )
    if state.get("pending_category"):
        search_terms.append(_CATEGORY_WORDS[state["pending_category"]])
    search_terms.extend(pending_names)
    try:
        found = _search_living_evidence(" ".join(search_terms), index)
    except Exception as exc:
        return _error_result(
            "tool_error",
            "rag_search",
            str(exc),
            previous_state,
            tool_trace=[{"tool": "living_search", "status": "error",
                         "mode": "keyword" if index is None else "vector"}],
        )
    evidence, withheld = _filter_region(found, region, asked_text)

    # 5. LLM 호출: 근거마다 번호·지역·문서 종류를 붙여 넘긴다.
    llm_message = query if not region_turn else f"{query}\n(사용자 거주 지역: {region or '확인하지 못함'})"
    user_prompt = json.dumps(
        {
            "user_message": llm_message,
            "context": context,
            "conversation_state": {key: state[key] for key in ("turn", "pending_category", "pending_items")},
            "living_evidence": [
                {"id": number, "title": item.get("title"), "publisher": item.get("publisher"),
                 "region": item.get("region", "전국"), "content": item["content"]}
                for number, item in enumerate(evidence, start=1)
            ],
        },
        ensure_ascii=False,
    )
    trace = [{"tool": "living_search", "status": "ok", "result_count": len(evidence),
              "mode": "keyword" if index is None else "vector", "withheld_regional": len(withheld)}]
    try:
        raw_output = _ollama_chat(SYSTEM_PROMPT, user_prompt)
    except _OllamaInvalidResponseError as exc:
        return _error_result(
            "llm_invalid_output",
            "ollama_response",
            str(exc),
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "error"}],
            living_evidence=evidence,
            llm_calls=1,
        )
    except HTTPError as exc:
        # (6단계) 모델 미설치는 Ollama가 HTTP 404로 알린다. 연결 실패와 구분한다.
        return _error_result(
            "llm_unavailable",
            "model_not_found" if exc.code == 404 else "ollama_http_error",
            f"HTTP {exc.code}",
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "unavailable"}],
            living_evidence=evidence,
            llm_calls=1,
        )
    except URLError as exc:
        timed_out = isinstance(exc.reason, (TimeoutError, socket.timeout))
        return _error_result(
            "llm_unavailable",
            "timeout" if timed_out else "connection_refused",
            str(exc),
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "unavailable"}],
            living_evidence=evidence,
            llm_calls=1,
        )
    except TimeoutError as exc:
        return _error_result(
            "llm_unavailable",
            "timeout",
            str(exc),
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "unavailable"}],
            living_evidence=evidence,
            llm_calls=1,
        )
    except ValueError as exc:
        return _error_result(
            "tool_error",
            "ollama_configuration",
            str(exc),
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "error"}],
            living_evidence=evidence,
            llm_calls=1,
        )
    except Exception as exc:
        return _error_result(
            "llm_unavailable",
            "ollama_request",
            str(exc),
            previous_state,
            tool_trace=trace + [{"tool": "ollama", "status": "unavailable"}],
            living_evidence=evidence,
            llm_calls=1,
        )

    # 6. 모델 출력 검사. 물품 이름은 이번 발화와 이전에 확인한 물품에만 근거한다. (A가 넘긴 context는 근거가 아님)
    trace.append({"tool": "ollama", "status": "ok"})
    try:
        parsed = _parse_model_output(raw_output)
        intent = parsed.get("intent")
        if not isinstance(intent, str) or intent not in _INTENTS:
            raise ValueError("model_intent_invalid")
        category = parsed.get("category")
        if not isinstance(category, str) or category not in _ALLOWED_CATEGORIES:
            category = state.get("pending_category") or "other"
        raw_items = parsed.get("items", [])
        if isinstance(raw_items, list):
            raw_items = [dict(item, quantity=None) if isinstance(item, dict) and item.get("quantity") == 0 else item
                         for item in raw_items]
        # (6단계 실측 D1) 정보 상담에서 모델이 서비스 이름을 items에 넣는 경우가 있어(예: '재가노인 식사배달'),
        # 물품 형식 오류나 근거 없는 물품은 '물품을 실제로 쓰는 도움 요청'일 때만 오류로 본다.
        try:
            items = _normalize_items(raw_items)
        except ValueError:
            if intent != "living_support" or state.get("pending_category"):
                raise
            items = []
        items = [item for item in items if not _NON_GOODS_PATTERN.search(item["name"])]
        item_source = user_message + " " + " ".join(pending_names)
        ungrounded = [item["name"] for item in items if item["name"] not in item_source]
        urgency = parsed.get("urgency", "normal")
        if not isinstance(urgency, str) or urgency not in _ALLOWED_URGENCY:
            urgency = "normal"
        answer = parsed.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("model_answer_invalid")
    except ValueError as exc:
        return _error_result(
            "llm_invalid_output",
            "understanding",
            str(exc),
            previous_state,
            tool_trace=trace,
            living_evidence=evidence,
            llm_calls=1,
        )

    # 7. (6단계) 철회·화제 전환: 이번 발화에 물품 이름이나 수량이 있으면 요청 보충으로 본다.
    supplies = bool(items) or bool(_quantities(user_message)) or any(name in user_message for name in pending_names)
    model_intent = intent
    if intent == "withdraw" and not supplies:
        return _simple_ok(WITHDRAWN_ANSWER if asking else "알겠어요. 다른 도움이 필요하시면 말씀해 주세요.",
                          state, region, "withdrawn", trace, 1)
    if intent == "out_of_scope" and not supplies:
        return _simple_ok(OUT_OF_SCOPE_ANSWER, state, region, "out_of_scope", trace, 1)
    if state.get("pending_category"):
        intent = "request_caregiver_help"
    elif region_turn or intent in ("withdraw", "out_of_scope"):
        intent = "living_support" if region_turn or not items else "request_caregiver_help"
    elif (intent == "living_support" and items and not ungrounded and _NEED_PATTERN.search(user_message)
          and not _INFO_PATTERN.search(user_message)):
        # (2차 실측 D5) '식료품 지원 받을 데 있어?'처럼 제도를 묻는 말은 도움 요청으로 바꾸지 않는다.
        # (6단계 실측 D2) '우유가 필요해'처럼 사용자가 직접 말한 물품과 필요·구매 표현이 있으면 도움 요청으로 보고 수량을 묻는다.
        intent = "request_caregiver_help"
    # (8단계 실측) 물품을 말하지 않은 도움 요청에 모델이 '과일', '주스'처럼 이름만 채운 물품(수량 0)을 냈다.
    # 모든 물품이 말하지 않은 것이고 수량도 없으며, 진행 중인 물품과 사용자가 말한 수량도 없을 때만 빈 목록으로 본다.
    # 이때는 항상 아래에서 물품을 다시 묻고 카드를 만들지 않는다. 하나라도 다르면 말한 물품이 빠진 카드를 막기 위해 기존처럼 오류로 끝낸다.
    if (model_intent == "request_caregiver_help" and intent == model_intent and items and len(ungrounded) == len(items)
            and all(item["quantity"] is None for item in items)
            and not state["pending_items"] and not _quantities(user_message)):
        trace.append({"tool": "item_check", "status": "unspoken_items_ignored", "count": len(items)})
        items, ungrounded = [], []
    if intent == "request_caregiver_help" and ungrounded:
        # 팀원 원본 규칙 유지: 사용자가 말하지 않은 물품으로는 도움 요청을 만들지 않는다.
        return _error_result("llm_invalid_output", "understanding", "model_item_not_in_user_request", previous_state,
                             tool_trace=trace, living_evidence=evidence, llm_calls=1)

    limitations = []
    if intent == "request_caregiver_help":
        # 8. 보호자 도움 요청: 수량·단위를 발화 근거로 다시 정하고, 빼 달라는 물품을 지운 뒤 이전 확인 내용과 합친다.
        grounded = _ground_items(items, user_message, state["pending_items"])
        items = _merge_items(state["pending_items"], grounded)
        removed = _removed_names(parsed.get("remove_items"), user_message, items)
        items = [item for item in items if item["name"] not in removed]
        missing_fields = []
        reasons = {}
        if not items:
            missing_fields.append("items")
            reasons["items"] = "도움을 요청할 물품을 확인하지 못했습니다."
        elif any(item["quantity"] is None for item in items):
            missing_fields.append("quantity")
            reasons["quantity"] = "각 물품의 수량을 확인해야 합니다."
        if missing_fields:
            unknown = [item["name"] for item in items if item["quantity"] is None]
            question = (
                "도움을 요청할 물품을 말씀해 주세요."
                if missing_fields == ["items"]
                else (f"{unknown[0]}은(는) 얼마나 준비하면 될까요?" if len(unknown) == 1
                      else f"{', '.join(unknown)}을(를) 각각 얼마나 준비하면 될까요?")
            )
            new_state = {
                "turn": state["turn"] + 1,
                "pending_category": category,
                "pending_items": items,
            }
            if region:
                new_state["region"] = region
            return _base_result(
                status="needs_input",
                detail_code=(
                    "missing_items" if missing_fields == ["items"] else "missing_quantity"
                ),
                message="",
                route="needs_clarification",
                answer=question,
                conversation_state=new_state,
                missing_fields=missing_fields,
                clarification={
                    "fields": missing_fields,
                    "question": question,
                    "reasons": reasons,
                },
                usage={"llm_calls": 1},
                tool_trace=trace,
                limitations=limitations,
                living_evidence=evidence,
            )
        try:
            message = build_help_message(category, items)
        except ValueError as exc:
            detail_code = str(exc)
            error_message = (
                "물품 목록이 길어 승인 문장을 300자 이내로 만들 수 없습니다."
                if detail_code == "message_too_long"
                else "보호자 요청 문장을 안전하게 만들 수 없습니다."
            )
            return _error_result(
                "tool_error",
                detail_code,
                error_message,
                previous_state,
                tool_trace=trace,
                living_evidence=evidence,
                llm_calls=1,
            )
        proposed_action = {
            "type": "request_caregiver_help",
            "action_id": uuid.uuid4().hex,
            "summary": f"보호자께 {', '.join(item['name'] for item in items)} 도움을 요청합니다.",
            "requires_approval": True,
            "applied": False,
            "created_at": _now_iso(),
            "source": "living_support",
            "payload": {
                "recipient_role": "caregiver",
                "category": category,
                "items": items,
                "note": "",
                "urgency": urgency,
                "message": message,
            },
        }
        return _base_result(
            status="ok",
            detail_code=None,
            message="",
            route="living_support",
            answer="보호자께 전달할 요청을 준비했어요. 내용을 확인한 뒤 승인해 주세요.",
            conversation_state=_close_state(state, state["turn"] + 1, region),
            proposed_action=proposed_action,
            usage={"llm_calls": 1},
            tool_trace=trace,
            limitations=limitations,
            living_evidence=evidence,
        )

    # 9. (6단계) 생활지원 안내: 인천 식사 지원 자료가 검색됐는데 거주지를 모르면 지역을 한 번만 묻는다.
    if (withheld and region is None and not region_turn and not state.get("region_asked")
            and _MEAL_PATTERN.search(query)):
        new_state = {"turn": state["turn"] + 1, "pending_category": None, "pending_items": [],
                     "pending_question": "region", "pending_query": query, "region_asked": True}
        return _base_result(
            status="needs_input", detail_code="missing_region", message="", route="needs_clarification",
            answer=REGION_QUESTION, conversation_state=new_state, missing_fields=["region"],
            clarification={"fields": ["region"], "question": REGION_QUESTION,
                           "reasons": {"region": "지역에 따라 적용되는 공식 자료가 다릅니다."}},
            usage={"llm_calls": 1}, tool_trace=trace)
    if withheld:
        limitations.append("인천광역시 자료는 인천 거주가 확인되지 않아 답변 근거에서 뺐습니다."
                           if region is None else f"인천광역시 자료는 거주 지역({region})과 달라 답변 근거에서 뺐습니다.")

    # 10. 답변 근거 검사: 자료가 없으면 고정 안내, 근거 없는 사실이 있으면 출처 기반 대체 답변.
    answer = _checked_info_answer(answer, evidence, region, limitations, trace)

    # 11. (6단계 실측 D3) '장보기가 혼자 힘들어'처럼 장보기 어려움만 말하고 물품·제도 질문이 없으면,
    # 안내 뒤에 보호자 도움 요청을 제안하며 물품을 묻는다. (명세 3.9 화면 흐름: B의 질문)
    if not items and _SHOP_PATTERN.search(user_message) and not _INFO_PATTERN.search(user_message) and not region_turn:
        question = OFFER_QUESTION
        new_state = {"turn": state["turn"] + 1, "pending_category": "groceries", "pending_items": []}
        if region:
            new_state["region"] = region
        return _base_result(
            status="needs_input", detail_code="missing_items", message="", route="needs_clarification",
            answer=answer.strip() + "\n" + question, conversation_state=new_state, missing_fields=["items"],
            clarification={"fields": ["items"], "question": question,
                           "reasons": {"items": "도움을 요청할 물품을 확인하지 못했습니다."}},
            usage={"llm_calls": 1}, tool_trace=trace, limitations=limitations, living_evidence=evidence)

    result = _base_result(
        status="ok",
        detail_code=None,
        message="",
        route="living_support",
        answer=answer.strip(),
        conversation_state=_close_state(state, state["turn"] + 1, region),
        usage={"llm_calls": 1},
        tool_trace=trace,
        limitations=limitations,
        living_evidence=evidence,
    )
    return result


def _validate_action(action: Any) -> tuple[bool, str]:
    if not isinstance(action, dict):
        return False, "action_must_be_dict"
    allowed_action_keys = {
        "type",
        "action_id",
        "summary",
        "requires_approval",
        "applied",
        "created_at",
        "source",
        "payload",
        "approval",
    }
    if set(action) - allowed_action_keys:
        return False, "action_contains_unsupported_fields"
    if action.get("type") != "request_caregiver_help":
        return False, "unsupported_action_type"
    if action.get("requires_approval") is not True or action.get("applied") is not False:
        return False, "action_flags_invalid"
    action_id = action.get("action_id")
    if not isinstance(action_id, str) or not action_id.strip():
        return False, "action_id_invalid"
    payload = action.get("payload")
    if not isinstance(payload, dict):
        return False, "payload_invalid"
    if set(payload) != {
        "recipient_role",
        "category",
        "items",
        "note",
        "urgency",
        "message",
    }:
        return False, "payload_fields_invalid"
    if payload.get("recipient_role") != "caregiver":
        return False, "recipient_role_invalid"
    category = payload.get("category")
    if not isinstance(category, str) or category not in _ALLOWED_CATEGORIES:
        return False, "category_invalid"
    items = payload.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= 20:
        return False, "items_invalid"
    try:
        normalized_items = _normalize_items(items)
    except ValueError as exc:
        return False, str(exc)
    if any(item["quantity"] is None for item in normalized_items):
        return False, "item_quantity_missing"
    note = payload.get("note")
    urgency = payload.get("urgency")
    message = payload.get("message")
    if not isinstance(note, str) or len(note) > 200:
        return False, "note_invalid"
    if _PERSONAL_DATA_PATTERN.search(note):
        return False, "personal_data_not_allowed"
    if not isinstance(urgency, str) or urgency not in _ALLOWED_URGENCY:
        return False, "urgency_invalid"
    if not isinstance(message, str) or not 1 <= len(message) <= 300:
        return False, "message_invalid"
    if _PERSONAL_DATA_PATTERN.search(message):
        return False, "personal_data_not_allowed"
    try:
        expected_message = build_help_message(category, normalized_items, note)
    except ValueError as exc:
        return False, str(exc)
    if message != expected_message:
        return False, "message_item_mismatch"
    if not isinstance(action.get("summary"), str) or not action["summary"].strip():
        return False, "summary_invalid"
    if not _is_kst_timestamp(action.get("created_at")):
        return False, "created_at_invalid"
    if action.get("source") != "living_support":
        return False, "source_invalid"
    return True, ""


def _is_kst_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.utcoffset() == timedelta(hours=9)


def _action_log_path() -> Path:
    configured = os.environ.get("SAFEMATE_ACTION_LOG")
    if configured:
        return Path(configured).expanduser()
    return DEFAULT_ACTION_LOG


@contextmanager
def _locked_log(path: Path) -> Iterator[None]:
    lock_path = path.with_name(path.name + ".lock")
    with _LOG_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _find_existing_record(path: Path, action_id: str) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid_action_log_line:{line_number}") from exc
            if isinstance(record, dict) and record.get("action_id") == action_id:
                return record
    return None


def execute_living_action(proposed_action: dict) -> dict:
    """승인된 요청만 실제 전송 없이 JSONL 모의 기록으로 남긴다. (공개 계약 2.3: 경로는 SAFEMATE_ACTION_LOG → 기본 경로)"""
    return _execute_living_action(proposed_action, None)


# %% (6단계) 기록 경로를 고정한 실행 함수
# 핵심 요약: SAFEMATE_ACTION_LOG는 프로세스 전체에 영향을 주는 환경변수다. 앱·데모·테스트가 이 값을 바꾸지 않고도
# 서로 다른 기록 파일을 쓰도록, 경로를 처음에 묶어 둔 실행 함수를 만든다. 검증·승인 확인·중복 방지·잠금은 공개 함수와 같다.
def make_living_executor(log_path: str | Path):
    """execute_living_action과 같은 모양(proposed_action → dict)의 실행 함수. 환경변수를 읽거나 바꾸지 않는다."""
    path = Path(log_path).expanduser()

    def execute_living_action_at(proposed_action: dict) -> dict:
        return _execute_living_action(proposed_action, path)

    execute_living_action_at.log_path = path  # type: ignore[attr-defined]  # 기록 읽기 함수가 같은 경로를 쓰도록 공개
    return execute_living_action_at


def _execute_living_action(proposed_action: dict, fixed_path: Path | None) -> dict:
    """공통 처리. fixed_path가 None이면 공개 계약대로 환경변수·기본 경로를 쓴다."""
    action_id = (
        proposed_action.get("action_id")
        if isinstance(proposed_action, dict)
        else None
    )
    valid, reason = _validate_action(proposed_action)
    if not valid:
        return {
            "status": "invalid_action",
            "message": reason,
            "action_id": action_id if isinstance(action_id, str) else None,
            "applied": False,
            "mock": True,
            "record": None,
            "answer": "요청 내용을 확인할 수 없어 기록하지 않았어요.",
        }
    approval = proposed_action.get("approval")
    if not isinstance(approval, dict) or approval.get("status") != "approved":
        return {
            "status": "rejected",
            "message": "사용자 승인이 확인되지 않았습니다.",
            "action_id": action_id,
            "applied": False,
            "mock": True,
            "record": None,
            "answer": "승인되지 않아 요청을 기록하지 않았어요.",
        }
    approved_at = approval.get("at")
    if not _is_kst_timestamp(approved_at):
        return {
            "status": "rejected",
            "message": "승인 시각이 없어 기록하지 않았습니다.",
            "action_id": action_id,
            "applied": False,
            "mock": True,
            "record": None,
            "answer": "승인 정보를 확인할 수 없어 요청을 기록하지 않았어요.",
        }

    try:
        path = fixed_path if fixed_path is not None else _action_log_path()
        with _locked_log(path):
            existing = _find_existing_record(path, action_id)
            if existing is not None:
                return {
                    "status": "already_executed",
                    "message": "같은 action_id의 모의 기록이 이미 있습니다.",
                    "action_id": action_id,
                    "applied": True,
                    "mock": True,
                    "record": existing,
                    "answer": "이 요청은 이미 모의 실행 기록이 있어요.",
                }
            record = {
                "action_id": action_id,
                "type": proposed_action["type"],
                "payload": proposed_action["payload"],
                "approved_at": approved_at,
                "executed_at": _now_iso(),
                "mock": True,
            }
            with path.open("a", encoding="utf-8", newline="\n") as log_file:
                log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                log_file.flush()
                os.fsync(log_file.fileno())
    except (OSError, TypeError, ValueError) as exc:
        return {
            "status": "error",
            "message": str(exc),
            "action_id": action_id,
            "applied": False,
            "mock": True,
            "record": None,
            "answer": "모의 실행 기록을 저장하지 못했어요.",
        }
    item_summary = ", ".join(
        f"{item['name']} {item['quantity']}{item['unit']}"
        for item in proposed_action["payload"]["items"]
    )
    category_summary = {
        "groceries": "장보기",
        "daily_necessities": "생필품 구매",
        "other": "생활",
    }[proposed_action["payload"]["category"]]
    return {
        "status": "ok",
        "message": "승인된 요청을 모의 실행 기록에 저장했습니다.",
        "action_id": action_id,
        "applied": True,
        "mock": True,
        "record": record,
        "answer": (
            f"보호자께 {category_summary} 도움({item_summary})을 요청한 것으로 기록했어요. "
            "(모의 실행이라 실제 메시지는 보내지 않았어요)"
        ),
    }