import json
import os
import re
from pathlib import Path

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from zhconv import convert as zh_convert
except Exception:
    zh_convert = None

ROOT = Path(__file__).resolve().parents[1]


class RagEngine:
    def __init__(self):
        self.docs = []
        with open(ROOT / "data" / "processed" / "ming_tokens.jsonl",
                  encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.docs.append(json.loads(line))

        self.vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            min_df=2,
            max_df=0.6,
            max_features=30000,
            sublinear_tf=True,
        )
        self.X = self.vec.fit_transform([d["content_simp"] for d in self.docs])

        self.authors = sorted(
            {d["author"] for d in self.docs if d.get("author")},
            key=len, reverse=True,
        )
        self.categories = sorted(
            {d["category"] for d in self.docs if d.get("category")},
            key=len, reverse=True,
        )
        self.api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            try:
                import streamlit as st
                self.api_key = st.secrets.get("DEEPSEEK_API_KEY")
            except Exception:
                pass

    def _variants(self, text):
        vals = {text}
        if zh_convert:
            for code in ("zh-cn", "zh-tw"):
                try:
                    vals.add(zh_convert(text, code))
                except Exception:
                    pass
        return vals

    def retrieve(self, question, top_k=5):
        qvars = self._variants(question)
        mask = np.ones(len(self.docs), dtype=bool)

        author_hits = [
            a for a in self.authors
            if any(a in q for q in qvars)
        ]
        if author_hits:
            m = np.array([d.get("author") in author_hits for d in self.docs])
            if m.any():
                mask &= m

        cat_hits = [
            c for c in self.categories
            if any(c in q for q in qvars)
        ]
        if cat_hits:
            m = np.array([d.get("category") in cat_hits for d in self.docs])
            if m.any():
                mask &= m

        qtext = question
        if zh_convert:
            qtext = zh_convert(question, "zh-cn")

        qx = self.vec.transform([qtext])
        scores = (self.X @ qx.T).toarray().ravel() * mask
        idx = np.argsort(scores)[::-1][:top_k]

        hits = []
        for i in idx:
            if scores[i] > 0:
                hits.append((self.docs[i], float(scores[i])))
        return hits

    def _llm_answer(self, question, hits):
        if not self.api_key:
            return None

        context = "\n\n".join(
            f"[{i}] 《{d['book_title']}》（{d['author']}，"
            f"{d['part']}·{d['category']}，{d['record_type']}）\n"
            f"{d['content_simp'][:1200]}"
            for i, (d, _) in enumerate(hits, 1)
        )

        prompt = f"""你是《四库全书总目》研究助手。
请只根据下面提供的提要内容回答问题，不要补充外部知识。
如果材料不足以回答，请明确说“检索到的提要不足以支持确定回答”。
请在回答中用 [1]、[2] 等标注引用来源。

问题：{question}

检索到的提要：
{context}
"""

        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0,
            "max_tokens": 1000,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "gzip, deflate",
        }

        try:
            resp = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers=headers,
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print("LLM RAG failed:", repr(e))
            return None

    def _extractive_answer(self, question, hits):
        q_bigrams = {
            question[i:i + 2]
            for i in range(max(0, len(question) - 1))
        }
        scored = []

        for rank, (doc, score) in enumerate(hits):
            for sent in re.split(r"[。！？；!?;]+", doc["content_simp"]):
                sent = sent.strip()
                if len(sent) < 8:
                    continue
                overlap = sum(1 for bg in q_bigrams if bg in sent)
                val = overlap * 2 + (0.5 if rank < 2 else 0) - 0.01 * len(sent)
                scored.append((val, doc, sent))

        scored.sort(key=lambda x: -x[0])
        picked = []
        seen = set()

        for val, doc, sent in scored:
            if doc["doc_id"] in seen:
                continue
            seen.add(doc["doc_id"])
            picked.append((doc, sent))
            if len(picked) >= 3:
                break

        if not picked:
            return "检索到的提要不足以生成回答。"

        lines = []
        for i, (doc, sent) in enumerate(picked, 1):
            lines.append(
                f"[{i}] 《{doc['book_title']}》（{doc['author']}，"
                f"{doc['part']}·{doc['category']}，{doc['record_type']}）：{sent}。"
            )

        return "根据检索到的提要，相关证据如下：\n" + "\n".join(lines)

    def answer(self, question, top_k=5):
        if not question.strip():
            return {"answer": "请输入问题。", "sources": [], "method": "none"}

        hits = self.retrieve(question, top_k=top_k)
        if not hits:
            return {
                "answer": "未检索到相关提要。",
                "sources": [],
                "method": "retrieval_only",
            }

        answer = self._llm_answer(question, hits)
        method = "llm_rag"
        if not answer:
            answer = self._extractive_answer(question, hits)
            method = "extractive_fallback"

        sources = [
            {
                "doc_id": d["doc_id"],
                "book_title": d["book_title"],
                "author": d["author"],
                "part": d["part"],
                "category": d["category"],
                "record_type": d["record_type"],
                "score": round(float(score), 4),
            }
            for d, score in hits
        ]

        return {"answer": answer, "sources": sources, "method": method}