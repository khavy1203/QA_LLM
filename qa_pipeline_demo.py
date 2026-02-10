#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qa_standalone_demo.py
QA THUẦN (Traditional QA Pipeline) - 1 FILE DUY NHẤT để test/demo, không import ngoài.

Luồng:
Question Understanding -> Retrieval (TF-IDF) -> Answer Generation (chọn câu phù hợp nhất)

Chạy:
    python qa_standalone_demo.py
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any
import re
import math
from collections import Counter

# =========================
# 1) Corpus demo
# =========================

@dataclass
class Doc:
    doc_id: str
    text: str

def build_demo_corpus() -> List[Doc]:
    return [
        Doc("doc1", "Large Language Models (LLMs) can answer questions directly but may hallucinate facts."),
        Doc("doc2", "Retrieval-Augmented Generation (RAG) improves factuality by retrieving relevant documents."),
        Doc("doc3", "An agent follows a loop: state, planning, action, environment, observation, and state update."),
        Doc("doc4", "In traditional QA pipelines, retrieval selects candidate documents, then a generator produces the answer."),
        Doc("doc5", "Re-ranking reorders retrieved documents to prioritize the most relevant ones to the question."),
        Doc("doc6", "A retriever is a component that retrieves relevant documents from a large corpus given a query."),
        Doc("doc7", "TF-IDF is a weighting scheme that reflects how important a word is to a document in a collection."),
    ]

# =========================
# 2) Text utils
# =========================

STOPWORDS = {
    "what","is","the","a","an","of","to","in","on","for","and","or","are",
    "do","does","why","how","who","when","where","which","that","this"
}

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize(s: str) -> List[str]:
    s = normalize_text(s)
    return re.findall(r"[a-z0-9]+", s)

# =========================
# 3) Retrieval: TF-IDF Retriever (offline)
# =========================

class TfidfRetriever:
    """TF-IDF + cosine similarity retriever đơn giản."""
    def __init__(self, docs: List[Doc]):
        self.docs = docs
        self.doc_tokens = [tokenize(d.text) for d in docs]

        self.df = Counter()
        for toks in self.doc_tokens:
            for t in set(toks):
                self.df[t] += 1
        self.N = len(docs)

        self.doc_vecs = [self._tfidf_vector(toks) for toks in self.doc_tokens]
        self.doc_norms = [self._norm(v) for v in self.doc_vecs]

    def _idf(self, term: str) -> float:
        # smooth IDF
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

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Doc, float]]:
        q_vec = self._tfidf_vector(tokenize(query))
        q_norm = self._norm(q_vec)

        scored: List[Tuple[Doc, float]] = []
        for doc, d_vec, d_norm in zip(self.docs, self.doc_vecs, self.doc_norms):
            sim = self._dot(q_vec, d_vec) / (q_norm * d_norm)
            scored.append((doc, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

# =========================
# 4) QA Pipeline
# =========================

def question_understanding(question: str) -> Dict[str, Any]:
    """
    Question Understanding (demo):
    - normalize
    - extract keywords (remove stopwords)
    """
    q_norm = normalize_text(question)
    keywords = [t for t in tokenize(question) if t not in STOPWORDS]
    return {"normalized": q_norm, "keywords": keywords}

def answer_generation(question: str, retrieved_docs: List[Doc]) -> str:
    """
    Answer Generation (demo, extractive):
    - tìm câu trong retrieved docs có overlap token với câu hỏi lớn nhất
    """
    q_tokens = set(tokenize(question))
    best_sent = None
    best_score = -1

    for doc in retrieved_docs:
        sentences = re.split(r"(?<=[.!?])\s+", doc.text.strip())
        for sent in sentences:
            s_tokens = set(tokenize(sent))
            score = len(q_tokens & s_tokens)
            if score > best_score:
                best_score = score
                best_sent = sent

    return best_sent.strip() if best_sent else "Không tìm thấy đáp án phù hợp trong corpus demo."

def qa_pipeline(question: str, retriever: TfidfRetriever, top_k: int = 3) -> Dict[str, Any]:
    qu = question_understanding(question)
    hits = retriever.search(qu["normalized"], top_k=top_k)
    retrieved_docs = [d for d, _ in hits]
    ans = answer_generation(question, retrieved_docs)
    return {
        "question": question,
        "question_understanding": qu,
        "retrieval_hits": [(d.doc_id, float(score)) for d, score in hits],
        "answer": ans,
    }

# =========================
# 5) Demo main
# =========================

def main():
    docs = build_demo_corpus()
    retriever = TfidfRetriever(docs)

    questions = [
        "component that retrieves",
    ]

    print("=== QA THUẦN (Traditional QA Pipeline) - STANDALONE DEMO ===\n")
    for i, q in enumerate(questions, 1):
        out = qa_pipeline(q, retriever, top_k=3)
        print(f"[{i}] Q: {out['question']}")
        print("    Question Understanding:", out["question_understanding"])
        print("    Retrieval hits:", out["retrieval_hits"])
        print("    Answer:", out["answer"])
        print()

if __name__ == "__main__":
    main()
