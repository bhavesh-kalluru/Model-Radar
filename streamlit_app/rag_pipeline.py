from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
from openai import OpenAI


@dataclass
class EvidenceChunk:
    text: str
    source_index: int
    tag: str


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class WebRAGPipeline:
    """
    Web-RAG pipeline (NOT local-file RAG):
      1) Perplexity retrieves live web data + search_results
      2) We embed evidence snippets
      3) Select top-k relevant evidence (RAG selection)
      4) OpenAI synthesizes a structured "Radar Brief" with citations
    """

    def __init__(self, openai_api_key: str, chat_model: str, embed_model: str):
        self.client = OpenAI(api_key=openai_api_key)
        self.chat_model = chat_model
        self.embed_model = embed_model

    def build_chunks(self, retrieval_json: Dict[str, Any]) -> List[EvidenceChunk]:
        chunks: List[EvidenceChunk] = []
        for item in retrieval_json.get("evidence", []) or []:
            text = str(item.get("snippet", "")).strip()
            if not text:
                continue
            chunks.append(
                EvidenceChunk(
                    text=text,
                    source_index=int(item.get("source_index", 0)),
                    tag=str(item.get("tag", "other")).strip(),
                )
            )
        return chunks

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        resp = self.client.embeddings.create(
            model=self.embed_model,
            input=texts,
        )
        vectors = [d.embedding for d in resp.data]
        return np.array(vectors, dtype=np.float32)

    def select_top_k(self, question: str, chunks: List[EvidenceChunk], k: int = 10) -> List[Tuple[EvidenceChunk, float]]:
        if not chunks:
            return []

        q_vec = self.embed_texts([question])[0]
        c_vecs = self.embed_texts([c.text for c in chunks])

        scored: List[Tuple[EvidenceChunk, float]] = []
        for chunk, v in zip(chunks, c_vecs):
            scored.append((chunk, _cosine_similarity(q_vec, v)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: max(1, min(k, len(scored)))]

    def synthesize(
        self,
        *,
        question: str,
        stack_profile: str,
        quick_takeaways: List[str],
        top_evidence: List[Tuple[EvidenceChunk, float]],
        search_results: List[Dict[str, Any]],
        depth: str = "balanced",  # concise | balanced | deep
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        citations_used = sorted({chunk.source_index for chunk, _ in top_evidence})

        def fmt_source(i: int) -> str:
            if 0 <= i < len(search_results):
                s = search_results[i]
                title = s.get("title", "Untitled")
                url = s.get("url", "")
                date = s.get("date", "")
                return f"[{i}] {title} ({date})\n{url}".strip()
            return f"[{i}] (source metadata unavailable)"

        sources_block = "\n\n".join(fmt_source(i) for i in citations_used)

        evidence_lines = []
        for idx, (chunk, score) in enumerate(top_evidence, start=1):
            evidence_lines.append(
                f"{idx}. (src [{chunk.source_index}] • {chunk.tag} • rel={score:.3f}) {chunk.text}"
            )
        evidence_block = "\n".join(evidence_lines)

        if depth == "concise":
            style = "Keep sections short and executive-ready."
        elif depth == "deep":
            style = "Be detailed but stay grounded. Include concrete migration steps and verification checks."
        else:
            style = "Be practical and moderately detailed."

        system = (
            "You are ModelOps Radar, a production GenAI tooling change intelligence copilot.\n"
            "You MUST stay grounded in the provided evidence and sources.\n"
            "If evidence is insufficient, say so and propose verification steps.\n"
            "Do not invent version numbers, pricing, limits, or timelines.\n"
            "Cite sources as [index] matching the sources list.\n"
            "Output clean Markdown with the required section headings.\n"
        )

        user = f"""
Stack profile:
{stack_profile}

User question:
{question}

Quick takeaways from retrieval:
- {"\n- ".join(quick_takeaways or ["(none)"])}

Selected evidence (RAG context):
{evidence_block}

Sources:
{sources_block}

Write a report with EXACT headings:

## Brief
## Breaking Changes & Deprecations
## Pricing / Limits / Quotas
## Migration Plan (Action Checklist)
## Risk Notes (Reliability, Security, Cost)
## Assumptions & Gaps

Guidance: {style}
"""

        resp = self.client.chat.completions.create(
            model=self.chat_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = resp.choices[0].message.content or ""

        def split_section(md: str, header: str) -> str:
            marker = f"## {header}"
            if marker not in md:
                return ""
            part = md.split(marker, 1)[1]
            next_idx = part.find("\n## ")
            return part[:next_idx].strip() if next_idx != -1 else part.strip()

        return {
            "brief_markdown": split_section(content, "Brief") or content,
            "breaking_markdown": split_section(content, "Breaking Changes & Deprecations"),
            "pricing_markdown": split_section(content, "Pricing / Limits / Quotas"),
            "migration_markdown": split_section(content, "Migration Plan (Action Checklist)"),
            "risk_markdown": split_section(content, "Risk Notes (Reliability, Security, Cost)"),
            "gaps_markdown": split_section(content, "Assumptions & Gaps"),
            "citations_used": citations_used,
            "full_markdown": content,
        }
