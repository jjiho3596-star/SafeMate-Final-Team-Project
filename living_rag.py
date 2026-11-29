r"""SafeMate B기능(생활지원) 전용 RAG 색인. (6단계)

핵심 요약
- data/living의 공식 생활지원 PDF 4개를 읽어 출처 정보(제목·기관·URL·쪽·적용 지역·문서 종류·확인일)를 붙인다.
- A기능 safety_rag.py는 고치지 않고, 같은 MiniLM 임베딩(load_embeddings: 장치 검증·모델 캐시)과
  같은 청크 설정만 가져다 쓴다. 색인은 A(.safemate/chroma)와 분리된 .safemate/living_chroma에 둔다.
- PDF·설정이 같으면 기존 색인을 재사용하고, PDF가 바뀌면 지문(fingerprint)이 바뀌어 새로 만든다.
- b_living.run_living_support(index=...)가 부르는 similarity_search(query, k=4)를 제공한다.

실행 예시 (활성화한 가상환경에서)
    python living_rag.py --device xpu --info
    python living_rag.py --device cpu "혼자 장 보러 가기가 힘들어요"
"""
# %% 공통 라이브러리와 설정값
# 핵심 요약: A의 임베딩·청크 설정을 재사용하고, B 자료의 출처 정보는 PDF 메타데이터가 아니라 이 표로 고정한다.
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

import safety_rag as sr

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "living"
CACHE_DIR = ROOT / ".safemate" / "living_chroma"
COLLECTION = "living_support"
# 코사인 점수 하한. A의 0.30에서 시작해 대표 질의로 확인한 뒤 0.25로 정했다(2026-11-29, XPU):
# '서울 사는데 인천 경로식당 무료급식' 질의의 인천 자료 점수가 0.299~0.301로 경계에 걸렸고,
# 관계없는 말('오늘 날씨 어때?' 0.109, '두 개' 0.211)은 0.25 아래였다.
MIN_SIMILARITY = 0.25
CHECKED_DATE = "2026-11-29"    # 사용자가 원문을 확인·저장한 날

# 웹 출력 PDF의 메타데이터에는 기관·URL이 없고, 요약본의 작성자는 'SafeMate 참고자료 편집본'이다.
# 그래서 출처는 원문 페이지에서 확인한 값으로 고정하고, URL의 추적 값(utm_source)은 뺀다.
LIVING_SOURCES: dict[str, dict[str, Any]] = {
    "mohw_elderly_care.pdf": {
        "title": "노인맞춤돌봄서비스", "publisher": "보건복지부",
        "url": "https://www.mohw.go.kr/menu.es?mid=a10712010400", "region": "전국",
        "doc_type": "official_web_print", "sections": [],
        # 1쪽 앞부분의 목차·항목 이름 줄은 웹 화면 배치용이라 본문과 연결되지 않는다. (2·3쪽 소제목은 유지)
        "drop_exact": {1: ["노인맞춤돌봄서비스", "목적", "서비스 대상", "서비스 신청", "서비스 내용", "서비스 이용"]},
        "sha256": "d80c0b2170bb837a9a26b1ad4406cbe4e1122bf15b4154be0f5b541ec29b5b08"},
    "foodbank_support.pdf": {
        "title": "전국푸드뱅크 이용 안내", "publisher": "전국푸드뱅크",
        "url": "https://foodbank1377.org/guide/useInfo.do", "region": "전국",
        "doc_type": "source_based_summary", "sections": [],
        "sha256": "426991eccfaa257ad617aea995c5aa91f165d99e8c1d86a2d6d4f70710830dcc"},
    "incheon_meal_support.pdf": {
        "title": "노인무료급식(경로식당 무료급식·재가노인 식사배달)", "publisher": "인천광역시",
        "url": "https://www.incheon.go.kr/welfare/WE010309", "region": "인천",
        "doc_type": "official_web_print", "sections": ["경로식당 무료급식", "재가노인 식사배달"],
        "sha256": "e22ec8b252536412af5429f5254be4447832a7e3d845212dd84295f0839b63bd"},
    "welfare_129.pdf": {
        "title": "보건복지상담센터 129 이용 안내", "publisher": "보건복지부 보건복지상담센터",
        "url": "https://www.129.go.kr/counsel/counsel01.do", "region": "전국",
        "doc_type": "source_based_summary", "sections": [],
        "sha256": "f4578dcafadbf18085c38e2d089c671f72ba0ed6a89580f2bd03992e1e40b3d5"},
}
DOC_TYPE_WORDS = {"official_web_print": "기관 웹페이지 출력본",
                  "source_based_summary": "공식 웹 안내 기반 요약본(기관 발행 원본 아님)"}

# 인쇄 머리말·꼬리말·탐색 줄: 원문 내용이 아니므로 색인에서 뺀다. (PDF 파일 자체는 고치지 않음)
DROP_LINES = [
    re.compile(r"^SAFEMATE\s+\|"),                          # 요약본 머리 띠
    re.compile(r"^(출처 기관|확인일)\s*:"),                    # 요약본 출처 줄 (메타데이터로 보관)
    re.compile(r"^공식 원문\s*:"),                            # URL은 메타데이터로 보관
    re.compile(r"^Home\s*>"),                                # 웹 탐색 경로
    re.compile(r"^이 누리집은 대한민국 공식 전자정부 누리집입니다\.?$"),
    re.compile(r"^\d{2}\.\s*\d{1,2}\.\s*\d{1,2}\.\s*오[전후]"),  # 브라우저 인쇄 시각 줄
    re.compile(r"^https?://\S+\s+\d+/\d+$"),                 # 인쇄 URL(추적 값 포함)·쪽 번호
    re.compile(r"^\d+\s*/\s*\d+$"),                          # 쪽 번호
    re.compile(r"^(복지|자료관리담당자|이 페이지의 구성)$"),
    re.compile(r"^OPEN 공공누리"),
    # 인천 2쪽 꼬리말(담당부서·문의처·최종 업데이트). 51자짜리 조각이 "우유가 필요해" 같은 짧은 말에도
    # 0.7 이상 점수로 잘못 검색되어 뺐다(V층 확인). 신청 문의처는 1쪽 본문 "신청문의 : 군·구 노인부서"로 남는다.
    re.compile(r"^담당부서\s*:"),
]


class LivingRagError(Exception):
    """B 색인을 준비하거나 검색하지 못한 이유를 status와 한국어 메시지로 전달한다."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


# %% PDF 본문 추출과 정리
# 핵심 요약: 쪽마다 본문을 읽고 인쇄 머리말·꼬리말을 지운다. 요약본은 줄바꿈된 문단을 다시 잇는다.
def clean_page(text: str, source: dict[str, Any], page: int = 1) -> str:
    """한 쪽의 원문에서 내용이 아닌 줄을 지우고, 소제목 앞에 빈 줄을 넣어 청크 경계로 쓴다."""
    # 1. 내용이 아닌 줄 제거
    lines = [line.strip() for line in text.splitlines()]
    exact = set(source.get("drop_exact", {}).get(page, []))
    lines = [line for line in lines if line and line not in exact and not any(rule.search(line) for rule in DROP_LINES)]
    if not lines:
        return ""

    # 2. 요약본: "1. 지원 내용" 같은 소제목마다 문단을 나누고, 고정 폭으로 끊긴 줄은 공백 없이 잇는다.
    # (예: "기부 물" + "품에" → "기부 물품에". 웹 출력본은 줄이 곧 항목이라 그대로 둔다.)
    if source["doc_type"] == "source_based_summary":
        blocks: list[dict[str, Any]] = []
        for line in lines:
            if not blocks or re.match(r"^\d+\.\s", line):
                blocks.append({"head": line, "text": "", "last": 0})
                continue
            block = blocks[-1]
            # 앞줄이 폭 끝까지 찼고 한글로 이어지면 단어 중간에서 끊긴 것으로 보고 공백 없이 잇는다.
            glue = "" if block["text"] and block["last"] >= 40 and not line[:1].isascii() else " "
            block["text"] = (block["text"] + glue + line) if block["text"] else line
            block["last"] = len(line)
        return "\n\n".join(b["head"] + ("\n" + b["text"] if b["text"] else "") for b in blocks)

    # 3. 웹 출력본: 표에 적은 소제목 줄 앞에서 문단을 나눈다.
    out: list[str] = []
    for line in lines:
        if line in source["sections"] and out:
            out.append("")
        out.append(line)
    return "\n".join(out)


def load_living_pages(data_dir: Path | None = None) -> list[Any]:
    """출처 표에 있는 PDF만 쪽 단위 Document로 읽는다. 파일이 없거나 본문이 없으면 LivingRagError."""
    from langchain_core.documents import Document
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise LivingRagError("package_error", "pypdf가 설치되어 있지 않습니다. requirements.txt를 확인해 주세요.") from error

    # 1. 표에 있는 파일마다 쪽 번호(1부터)와 출처 정보를 붙인다.
    folder = DATA_DIR if data_dir is None else Path(data_dir)
    pages = []
    for filename, source in LIVING_SOURCES.items():
        path = folder / filename
        try:
            reader = PdfReader(str(path))
        except Exception as error:  # noqa: BLE001 - 누락·손상 모두 문서 오류로 알린다
            raise LivingRagError("document_error", f"{filename} 파일을 읽을 수 없습니다. {error}") from error
        found = 0
        for number, page in enumerate(reader.pages, start=1):
            body = clean_page(page.extract_text() or "", source, number)
            if not body.strip():
                continue
            found += 1
            metadata = {key: source[key] for key in ("title", "publisher", "url", "region", "doc_type")}
            metadata.update(checked_date=CHECKED_DATE, source_file=filename, pdf_page=number)
            pages.append(Document(page_content=body, metadata=metadata))
        # 2. 본문을 하나도 못 읽은 자료가 있으면 조용히 빼지 않고 실패로 알린다.
        if not found:
            raise LivingRagError("document_error", f"{filename}에서 본문을 추출하지 못했습니다.")
    return pages


def split_living_pages(pages: list[Any]) -> list[Any]:
    """A와 같은 청크 설정(500자, 50자 겹침)으로 나누고, 검색용 머리말과 인용할 원문을 구분한다."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=sr.CHUNK_SIZE, chunk_overlap=sr.OVERLAP,
                                              separators=sr.SEPARATORS)
    chunks = splitter.split_documents(pages)
    # 원문 조각은 excerpt에 그대로 두고, 검색(임베딩) 문장에만 문서 제목·기관·지역을 붙인다. (A의 소제목 방식)
    for number, chunk in enumerate(chunks):
        meta = chunk.metadata
        meta["excerpt"] = chunk.page_content
        meta["chunk_id"] = f"living-{number:04}"
        chunk.page_content = f"{meta['title']} ({meta['publisher']}, 적용 지역 {meta['region']})\n{chunk.page_content}"
    return chunks


# %% 색인 지문
# 핵심 요약: 출처 표·PDF 바이트·청크 설정·모델·패키지 버전으로 지문을 만든다. 하나라도 바뀌면 다른 폴더에 새로 만든다.
def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pdf_status(data_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """파일별 존재 여부·SHA-256·기록한 판본과의 일치 여부 (환경 점검 보고용)"""
    folder = DATA_DIR if data_dir is None else Path(data_dir)
    status = {}
    for filename, source in LIVING_SOURCES.items():
        path = folder / filename
        digest = file_sha256(path) if path.is_file() else None
        status[filename] = {"exists": digest is not None, "sha256": digest, "matches_recorded": digest == source["sha256"]}
    return status


def living_corpus_key(data_dir: Path | None = None) -> str:
    """PDF가 바뀌면 다른 값이 된다. 파일이 없으면 LivingRagError."""
    folder = DATA_DIR if data_dir is None else Path(data_dir)
    config = {"schema": 1, "sources": LIVING_SOURCES, "drop_lines": [r.pattern for r in DROP_LINES],
              "model": sr.MODEL, "revision": sr.REVISION, "split": [sr.CHUNK_SIZE, sr.OVERLAP],
              "separators": sr.SEPARATORS, "normalized": sr.NORMALIZE, "metric": "cosine",
              "packages": {p: version(p) for p in ("pypdf", "langchain-text-splitters", "sentence-transformers",
                                                   "transformers", "langchain-huggingface", "chromadb", "langchain-chroma")}}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode())
    for filename in LIVING_SOURCES:
        path = folder / filename
        if not path.is_file():
            raise LivingRagError("document_error", f"B 생활지원 자료 {filename}이(가) {folder}에 없습니다.")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


# %% 색인 객체
# 핵심 요약: b_living이 부르는 similarity_search(query, k)를 제공한다. 점수 하한을 넘는 조각만 출처와 함께 돌려준다.
@dataclass
class LivingIndex:
    """B 생활지원 검색기. device는 load_embeddings 검증 정보라 그래프의 장치 일치 검사와 같은 모양이다."""

    store: Any
    device: dict
    chunks: int
    reused: bool
    path: Path
    fingerprint: str
    min_similarity: float = MIN_SIMILARITY
    built_device: str | None = None

    def similarity_search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        """{content(원문 조각), metadata(출처·지역·문서 종류·점수)} 목록. 검색 실패는 LivingRagError."""
        try:
            matches = self.store.similarity_search_with_relevance_scores(query, k=k)
        except Exception as error:  # noqa: BLE001
            raise LivingRagError("search_error", f"B 생활지원 색인 검색 실패: {error}") from error
        results = []
        for doc, score in matches:
            if score < self.min_similarity:
                continue
            meta = dict(doc.metadata)
            excerpt = meta.pop("excerpt", doc.page_content)
            meta["similarity"] = round(float(score), 4)
            results.append({"content": excerpt, "metadata": meta})
        return results


@dataclass
class UnavailableLivingIndex:
    """색인을 준비하지 못했을 때 B에 넘기는 객체. 검색할 때마다 실패를 알려 B가 tool_error로 정직하게 안내한다.
    (index=None을 넘기면 B가 단순 단어 검색으로 바뀌므로, 실패를 정상 검색으로 위장하지 않기 위해 쓴다.)"""

    status: str
    message: str
    device: dict = field(default_factory=dict)
    chunks: int = 0
    reused: bool = False

    def similarity_search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        raise LivingRagError(self.status, f"B 생활지원 색인을 사용할 수 없습니다: {self.message}")


@lru_cache(maxsize=3)
def open_living_store(path: Path, device: str):
    """같은 경로·장치의 Chroma 연결을 공유한다. 임베딩은 A와 같은 MiniLM 캐시를 쓴다."""
    from chromadb.config import Settings
    from langchain_chroma import Chroma

    model, _ = sr.load_embeddings(device)
    return Chroma(collection_name=COLLECTION, persist_directory=str(path), embedding_function=model,
                  client_settings=Settings(anonymized_telemetry=False),
                  collection_configuration={"hnsw": {"space": "cosine"}}, relevance_score_fn=sr.cosine_score)


# %% 색인 준비
# 핵심 요약: 지문 폴더에 완료 표시(ready.json)가 있고 청크 목록이 같으면 재사용, 아니면 새로 만든다. 동시 생성은 파일 잠금으로 막는다.
def prepare_living_index(device: str, *, data_dir: str | Path | None = None,
                         cache_dir: str | Path | None = None) -> LivingIndex:
    """선택한 장치(cuda·xpu·cpu)로 B 색인을 한 번 준비한다. 문서·모델·저장 오류는 LivingRagError."""
    from filelock import FileLock

    # 1. 지문과 저장 위치, 임베딩 모델(장치 검증 포함)
    folder = DATA_DIR if data_dir is None else Path(data_dir)
    cache = CACHE_DIR if cache_dir is None else Path(cache_dir)
    fingerprint = living_corpus_key(folder)
    path = cache.resolve() / fingerprint
    marker = path / "ready.json"
    try:
        _, device_info = sr.load_embeddings(device)
    except sr.SafetyError as error:
        raise LivingRagError(error.status, str(error)) from error

    try:
        path.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path / "build.lock"), timeout=120):
            store = open_living_store(path, device)
            # 2. 재사용 판단: 저장된 청크 id 목록이 완료 표시와 같아야 한다.
            existing = set(store.get(include=[])["ids"])
            try:
                ready = json.loads(marker.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                ready = {}
            ids_ready = ready.get("ids") if isinstance(ready, dict) else None
            reused = bool(existing) and sorted(existing) == ids_ready
            built_device = ready.get("built_device") if isinstance(ready, dict) else None

            # 3. 새로 만들기: 읽는 도중 PDF가 바뀌면 중단한다.
            if not reused:
                chunks = split_living_pages(load_living_pages(folder))
                if living_corpus_key(folder) != fingerprint:
                    raise LivingRagError("document_error", "색인 준비 중 PDF가 바뀌었습니다. 다시 시작해 주세요.")
                ids = [chunk.metadata["chunk_id"] for chunk in chunks]
                extra = existing.difference(ids)
                if extra:
                    store.delete(ids=sorted(extra))
                store.add_documents(chunks, ids=ids)
                if set(store.get(include=[])["ids"]) != set(ids):
                    raise ValueError("저장 후 청크 목록이 일치하지 않습니다.")
                built_device = str(device_info.get("embedding"))
                temp = marker.with_suffix(".tmp")
                temp.write_text(json.dumps({"ids": sorted(ids), "built_device": built_device}), encoding="utf-8")
                temp.replace(marker)
                ids_ready = sorted(ids)
    except LivingRagError:
        raise
    except Exception as error:  # noqa: BLE001
        raise LivingRagError("index_error", f"B 색인 준비 실패. 모델 연산·DB 경로·쓰기 권한을 확인해 주세요. {error}") from error

    return LivingIndex(store, dict(device_info), len(ids_ready or []), reused, path, fingerprint,
                       built_device=built_device)


def index_summary(index: Any) -> dict[str, Any]:
    """화면·보고서용 B 색인 요약 (색인 객체 자체는 State에 넣지 않는다)"""
    if isinstance(index, UnavailableLivingIndex):
        return {"status": "unavailable", "reason": index.status, "message": index.message}
    if isinstance(index, LivingIndex):
        return {"status": "ready", "chunks": index.chunks, "reused": index.reused,
                "device": index.device.get("embedding"), "built_device": index.built_device,
                "fingerprint": index.fingerprint[:16], "min_similarity": index.min_similarity}
    return {"status": "none"}


# %% 명령행 실행 (발표·점검용)
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SafeMate B 생활지원 색인 준비·검색")
    parser.add_argument("--device", default="cpu", help="cuda, xpu, cpu")
    parser.add_argument("--info", action="store_true", help="색인 정보만 출력")
    parser.add_argument("question", nargs="?", default="")
    args = parser.parse_args(argv)
    try:
        index = prepare_living_index(args.device)
    except LivingRagError as error:
        print(f"[실패] {error.status}: {error}")
        return 1
    print(json.dumps(index_summary(index), ensure_ascii=False))
    if args.question and not args.info:
        for item in index.similarity_search(args.question, k=4):
            meta = item["metadata"]
            print(f"- {meta['similarity']:.3f} {meta['title']} ({meta['publisher']}, {meta['region']}, p{meta['pdf_page']})")
            print("  " + item["content"][:160].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
