import datetime as dt
from typing import Dict, List, Optional
import streamlit as st


def inject_global_css() -> None:
    st.markdown(
        """
        <style>
          .stApp {
            background: radial-gradient(1200px circle at 10% 10%, rgba(120,140,255,0.10), transparent 40%),
                        radial-gradient(900px circle at 90% 30%, rgba(120,255,200,0.08), transparent 45%),
                        linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.00));
          }
          h1, h2, h3 { letter-spacing: -0.02em; }
          .subtle { color: rgba(255,255,255,0.70); font-size: 0.95rem; }
          .badge {
            display:inline-block; padding: 0.25rem 0.55rem; border-radius: 999px;
            border: 1px solid rgba(255,255,255,0.18);
            background: rgba(255,255,255,0.06);
            font-size: 0.80rem;
            margin-left: .5rem;
          }
          .card {
            border: 1px solid rgba(255,255,255,0.14);
            background: rgba(255,255,255,0.04);
            border-radius: 16px;
            padding: 1rem 1rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def header() -> None:
    st.markdown(
        """
        <div class="card">
          <h1 style="margin:0;">ModelOps Radar <span class="badge">web-RAG</span></h1>
          <div class="subtle">
            Live change intelligence for LLM stacks — release notes, docs updates, breaking changes, and migration plans.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sources(search_results: List[Dict[str, str]], highlight_indices: Optional[List[int]] = None) -> None:
    highlight = set(highlight_indices or [])
    for i, s in enumerate(search_results or []):
        title = s.get("title", "Untitled")
        url = s.get("url", "")
        date = s.get("date", "")
        tag = "✅ used" if i in highlight else "source"

        with st.expander(f"[{i}] {title}  ·  {date}  ·  {tag}", expanded=(i in highlight)):
            if url:
                st.markdown(f"- **URL:** {url}")
            st.caption("Tip: prioritize official release notes and docs for highest confidence.")


def build_markdown_report(
    *,
    question: str,
    stack_profile: str,
    output: Dict,
    search_results: List[Dict[str, str]],
) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    citations = output.get("citations_used", []) or []

    def fmt_source(i: int) -> str:
        if 0 <= i < len(search_results):
            s = search_results[i]
            return f"- [{i}] {s.get('title','Untitled')} ({s.get('date','')}) — {s.get('url','')}".strip()
        return f"- [{i}] (source metadata unavailable)"

    sources_md = "\n".join(fmt_source(i) for i in citations) if citations else "- (none)"

    return f"""# ModelOps Radar Report

**Generated:** {now}

## Question
{question}

## Stack profile
{stack_profile}

---

{output.get("full_markdown","")}

---

## Sources used
{sources_md}
"""
