#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qa_traditional_plus_llm.py

MỤC TIÊU TIỂU LUẬN:
- QA truyền thống (FAQ/KB): user hỏi -> tìm câu trả lời chuẩn trong dataset bên ngoài (không bịa)
- Nếu match đủ tốt -> trả canonical answer (có thể dùng LLM để làm mượt nhưng KHÔNG thêm thông tin)
- Nếu KHÔNG match (thiếu dữ liệu trong FAQ) -> thực hiện "external search" (tìm nguồn bên ngoài)
  + Sau đó: hoặc (A) trả kết quả tóm tắt có trích nguồn, hoặc (B) nếu không tìm được -> "Không đủ dữ liệu để xác minh"
  + LLM (nếu bật) chỉ dùng để tóm tắt/paraphrase dựa trên trích đoạn + nguồn, KHÔNG được bịa.

GHI CHÚ QUAN TRỌNG (thực tế):
- Python không có “web search API” chuẩn. Script này hỗ trợ 2 cách:
  (1) SERPAPI (khuyến nghị, ổn định): cần key môi trường SERPAPI_API_KEY
  (2) “dummy/off”: không tìm web, giữ hành vi cũ.

CHẠY (1 dòng CMD):
1) Offline (chỉ FAQ):
python qa_traditional_plus_llm.py --mode offline --data driving_faq.jsonl --question "Hồ sơ cần nộp gồm những gì?"

2) Ollama làm mượt (chỉ FAQ):
python qa_traditional_plus_llm.py --mode ollama --model qwen2.5:3b --data driving_faq.jsonl --question "Hồ sơ cần nộp gồm những gì?"

3) Bật web fallback (SerpAPI) + offline (không Ollama):
python qa_traditional_plus_llm.py --mode offline --data driving_faq.jsonl --question "Địa chỉ học lý thuyết ở đâu?" --web serpapi --web_top_k 5

4) Bật web fallback (SerpAPI) + Ollama tóm tắt:
python qa_traditional_plus_llm.py --mode ollama --model qwen2.5:3b --data driving_faq.jsonl --question "Địa chỉ học lý thuyết ở đâu?" --web serpapi --web_top_k 5

5) Stream khi dùng Ollama:
python qa_traditional_plus_llm.py --mode ollama --model qwen2.5:3b --data driving_faq.jsonl --question "Địa chỉ học lý thuyết ở đâu?" --web serpapi --web_top_k 5 --stream

YÊU CẦU:
pip install requests
(SerpAPI) set SERPAPI_API_KEY=xxxx   (Windows CMD)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any, Optional
import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
import os


# =========================
# 1) Dataset: FAQ QA (external)
# =========================

@dataclass
class QAItem:
    qid: str
    question: str
    answer: str
    tags: List[str]


def load_qa_jsonl(path: str) -> List[QAItem]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file dataset: {path}")

    items: List[QAItem] = []
    with p.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                QAItem(
                    qid=str(obj.get("id", f"row{i}")),
                    question=str(obj.get("question", "")).strip(),
                    answer=str(obj.get("answer", "")).strip(),
                    tags=list(obj.get("tags", [])) if obj.get("tags") else [],
                )
            )

    if not items:
        raise ValueError("Dataset rỗng.")
    return items


# =========================
# 2) Normalize & Tokenize (VI-friendly)
# - Bỏ dấu tiếng Việt -> tăng recall
# - Giữ chữ/số + khoảng trắng
# =========================

def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = strip_accents(s)                   # quan trọng: bỏ dấu
    s = re.sub(r"[^a-z0-9\s]", " ", s)     # bỏ ký tự đặc biệt
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize(s: str) -> List[str]:
    s = normalize_text(s)
    return s.split()


# =========================
# 3) Retriever: TF-IDF trên CÂU HỎI (query -> match question)
# =========================

class TfidfQARetriever:
    """
    QA truyền thống kiểu FAQ retrieval:
    - Index: question text
    - Return: top-k QA items + score (cosine)
    """
    def __init__(self, items: List[QAItem]):
        self.items = items
        self.q_tokens = [tokenize(x.question) for x in items]

        self.df = Counter()
        for toks in self.q_tokens:
            for t in set(toks):
                self.df[t] += 1

        self.N = len(items)
        self.q_vecs = [self._tfidf_vector(toks) for toks in self.q_tokens]
        self.q_norms = [self._norm(v) for v in self.q_vecs]

        # Precompute normalized question text for exact-match fast path
        self.q_norm_text = [normalize_text(x.question) for x in items]

    def _idf(self, term: str) -> float:
        return math.log((self.N + 1) / (self.df.get(term, 0) + 1)) + 1.0

    def _tfidf_vector(self, toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        vec: Dict[str, float] = {}
        L = max(1, len(toks))
        for term, c in tf.items():
            vec[term] = (c / L) * self._idf(term)
        return vec

    def _dot(self, a: Dict[str, float], b: Dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def _norm(self, v: Dict[str, float]) -> float:
        return math.sqrt(sum(x * x for x in v.values())) or 1.0

    def exact_match(self, query: str) -> Optional[QAItem]:
        qn = normalize_text(query)
        for item, qtxt in zip(self.items, self.q_norm_text):
            if qtxt == qn:
                return item
        return None

    def search(self, query: str, top_k: int = 3) -> List[Tuple[QAItem, float]]:
        q_vec = self._tfidf_vector(tokenize(query))
        q_norm = self._norm(q_vec)
        scored: List[Tuple[QAItem, float]] = []
        for item, v, n in zip(self.items, self.q_vecs, self.q_norms):
            sim = self._dot(q_vec, v) / (q_norm * n)
            scored.append((item, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# =========================
# 4) LLM (optional): chỉ "làm mượt", không thêm fact
# =========================

class BaseLLM:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError

    def generate_stream(self, prompt: str):
        yield self.generate(prompt)


class OllamaLLM(BaseLLM):
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        import requests
        r = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=self.timeout
        )
        r.raise_for_status()
        return (r.json().get("response") or "").strip()

    def generate_stream(self, prompt: str):
        import requests
        r = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": True},
            stream=True,
            timeout=self.timeout
        )
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            data = json.loads(line.decode("utf-8"))
            if "response" in data and isinstance(data["response"], str):
                yield data["response"]
            if data.get("done"):
                break


def rewrite_answer_prompt(question: str, canonical_answer: str) -> str:
    return f"""
Bạn là trợ lý biên tập câu trả lời.
NHIỆM VỤ: viết lại câu trả lời cho mượt và dễ hiểu hơn, nhưng TUYỆT ĐỐI KHÔNG:
- thêm thông tin mới,
- suy đoán,
- đổi số liệu/địa chỉ/quy định,
- bịa chi tiết.
Nếu câu trả lời gốc có câu "Không đủ dữ liệu để xác minh" thì GIỮ NGUYÊN ý đó.

CÂU HỎI:
{question}

CÂU TRẢ LỜI GỐC (chỉ được phép dựa trên nội dung này):
{canonical_answer}

YÊU CẦU FORMAT:
- Trả lời tiếng Việt
- Ngắn gọn
- Không thêm lời chào
- Không tự hỏi lại

CÂU TRẢ LỜI VIẾT LẠI:
""".strip()


# =========================
# 5) External Search (Fallback when FAQ thiếu dữ liệu)
# - SerpAPI: ổn định, có source URL rõ ràng
# =========================

@dataclass
class WebHit:
    title: str
    url: str
    snippet: str

class BaseWebSearch:
    def search(self, query: str, top_k: int = 5) -> List[WebHit]:
        raise NotImplementedError

class NoWebSearch(BaseWebSearch):
    def search(self, query: str, top_k: int = 5) -> List[WebHit]:
        return []

class SerpApiWebSearch(BaseWebSearch):
    """
    SerpAPI Search API.
    - Cần env: SERPAPI_API_KEY
    - Docs: https://serpapi.com/
    """
    def __init__(self, api_key: str):
        self.api_key = api_key.strip()

    def search(self, query: str, top_k: int = 5) -> List[WebHit]:
        import requests
        r = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "hl": "vi",
                "gl": "vn",
                "api_key": self.api_key,
            },
            timeout=60
        )
        r.raise_for_status()
        data = r.json()
        results = data.get("organic_results", []) or []
        hits: List[WebHit] = []
        for it in results[:top_k]:
            hits.append(
                WebHit(
                    title=str(it.get("title", "")),
                    url=str(it.get("link", "")),
                    snippet=str(it.get("snippet", "")),
                )
            )
        return hits

def summarize_web_prompt(question: str, web_hits: List[WebHit]) -> str:
    """
    LLM tóm tắt dựa trên snippet + nguồn.
    Ràng buộc: chỉ dựa trên nội dung bên dưới, không bịa.
    """
    sources = "\n".join(
        [f"- {h.title}\n  {h.url}\n  Snippet: {h.snippet}" for h in web_hits]
    ).strip()

    return f"""
Bạn là trợ lý tổng hợp thông tin.
CHỈ được trả lời dựa trên các SNIPPET + LINK bên dưới (không bịa, không suy đoán).
Nếu các snippet không đủ rõ hoặc mâu thuẫn -> trả đúng 1 câu: "Không đủ dữ liệu để xác minh".

CÂU HỎI:
{question}

NGUỒN (SNIPPET + LINK):
{sources}

YÊU CẦU:
- Trả lời tiếng Việt
- Ngắn gọn
- Nếu trả lời được, cuối câu thêm 1 dòng "Nguồn:" liệt kê 1-3 link quan trọng nhất.

CÂU TRẢ LỜI:
""".strip()

def build_web_fallback_answer(question: str, hits: List[WebHit]) -> str:
    """
    Không có LLM: trả “kết quả tìm được” dạng tham khảo + nguồn.
    Không suy diễn từ snippet.
    """
    if not hits:
        return "Không đủ dữ liệu để xác minh"

    lines = []
    lines.append("Không đủ dữ liệu để xác minh trong dataset nội bộ. Dưới đây là một số nguồn tham khảo:")
    for i, h in enumerate(hits[:3], start=1):
        t = h.title.strip() or "(không tiêu đề)"
        u = h.url.strip() or "(không có link)"
        s = h.snippet.strip()
        lines.append(f"{i}) {t}\n   {u}" + (f"\n   {s}" if s else ""))
    return "\n".join(lines).strip()


# =========================
# 6) Pipeline: ExactMatch -> TFIDF -> (optional rewrite) -> else WebSearch -> (optional summarize)
# =========================

def qa_pipeline(
    question: str,
    retriever: TfidfQARetriever,
    llm: Optional[BaseLLM],
    web: BaseWebSearch,
    top_k: int = 3,
    threshold: float = 0.22,   # FAQ ít + tiếng Việt
    stream: bool = False,
    web_top_k: int = 5,
) -> Dict[str, Any]:
    # (A) Exact match
    exact = retriever.exact_match(question)
    if exact is not None:
        canonical = exact.answer.strip()
        final_answer = canonical

        if llm is not None:
            prompt = rewrite_answer_prompt(question, canonical)
            if stream:
                chunks = []
                for ch in llm.generate_stream(prompt):
                    print(ch, end="", flush=True)
                    chunks.append(ch)
                print()
                final_answer = "".join(chunks).strip()
            else:
                final_answer = llm.generate(prompt).strip()
            if not final_answer:
                final_answer = canonical

        return {
            "answer": final_answer,
            "matched_id": exact.qid,
            "score": 1.0,
            "canonical_answer": canonical,
            "candidates": [{"id": exact.qid, "score": 1.0, "q": exact.question}],
            "match_type": "exact",
        }

    # (B) TF-IDF
    hits = retriever.search(question, top_k=top_k)
    best_item, best_score = hits[0]

    if best_score >= threshold:
        canonical = best_item.answer.strip()
        final_answer = canonical

        if llm is not None:
            prompt = rewrite_answer_prompt(question, canonical)
            if stream:
                chunks = []
                for ch in llm.generate_stream(prompt):
                    print(ch, end="", flush=True)
                    chunks.append(ch)
                print()
                final_answer = "".join(chunks).strip()
            else:
                final_answer = llm.generate(prompt).strip()

            if not final_answer:
                final_answer = canonical

        return {
            "answer": final_answer,
            "matched_id": best_item.qid,
            "score": float(best_score),
            "canonical_answer": canonical,
            "candidates": [{"id": x.qid, "score": float(s), "q": x.question} for x, s in hits],
            "match_type": "tfidf",
        }

    # (C) Reject -> Web fallback
    web_hits = web.search(question, top_k=web_top_k)

    if llm is None:
        # không có LLM => chỉ trả danh sách nguồn tham khảo
        final_answer = build_web_fallback_answer(question, web_hits)
        return {
            "answer": final_answer,
            "matched_id": None,
            "score": float(best_score),
            "candidates": [{"id": x.qid, "score": float(s), "q": x.question} for x, s in hits],
            "match_type": "web_fallback_no_llm",
            "web_hits": [h.__dict__ for h in web_hits],
        }

    # Có LLM => tóm tắt từ snippet + nguồn (không bịa)
    prompt = summarize_web_prompt(question, web_hits)
    if stream:
        chunks = []
        for ch in llm.generate_stream(prompt):
            print(ch, end="", flush=True)
            chunks.append(ch)
        print()
        final_answer = "".join(chunks).strip()
    else:
        final_answer = llm.generate(prompt).strip()

    if not final_answer:
        final_answer = "Không đủ dữ liệu để xác minh"

    return {
        "answer": final_answer,
        "matched_id": None,
        "score": float(best_score),
        "candidates": [{"id": x.qid, "score": float(s), "q": x.question} for x, s in hits],
        "match_type": "web_fallback_llm",
        "web_hits": [h.__dict__ for h in web_hits],
    }


# =========================
# 7) CLI
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["offline", "ollama"], default="offline",
                    help="offline: chỉ QA; ollama: QA + LLM (rewrite/tóm tắt)")
    ap.add_argument("--model", default="qwen2.5", help="tên model Ollama (nếu mode=ollama)")
    ap.add_argument("--base_url", default="http://localhost:11434", help="Ollama base url")
    ap.add_argument("--data", default="driving_faq.jsonl", help="file QA dataset jsonl")
    ap.add_argument("--question", required=True, help="câu hỏi cần hỏi")
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.22)
    ap.add_argument("--stream", action="store_true")

    # Web fallback options
    ap.add_argument("--web", choices=["off", "serpapi"], default="off",
                    help="off: không tìm web; serpapi: dùng SerpAPI khi thiếu dữ liệu")
    ap.add_argument("--web_top_k", type=int, default=5, help="số kết quả web tối đa")
    args = ap.parse_args()

    items = load_qa_jsonl(args.data)
    retriever = TfidfQARetriever(items)

    llm: Optional[BaseLLM] = None
    if args.mode == "ollama":
        llm = OllamaLLM(model=args.model, base_url=args.base_url)

    if args.web == "serpapi":
        api_key = os.environ.get("SERPAPI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Thiếu SERPAPI_API_KEY. Hãy set env SERPAPI_API_KEY trước khi chạy.")
        web = SerpApiWebSearch(api_key=api_key)
    else:
        web = NoWebSearch()

    print("=== Traditional QA (dataset lookup) + Optional LLM rewrite + Web fallback ===")
    print("mode:", args.mode, "| web:", args.web)
    print("question:", args.question)
    print()

    out = qa_pipeline(
        question=args.question,
        retriever=retriever,
        llm=llm,
        web=web,
        top_k=args.top_k,
        threshold=args.threshold,
        stream=args.stream,
        web_top_k=args.web_top_k,
    )

    if not args.stream:
        print("--- Answer ---")
        print(out["answer"])

    print("\n--- Debug ---")
    print("match_type:", out.get("match_type"))
    print("matched_id:", out.get("matched_id"), "| score:", round(out.get("score", 0.0), 4))
    print("top candidates:", [(c["id"], round(c["score"], 4)) for c in out.get("candidates", [])])

if __name__ == "__main__":
    main()
