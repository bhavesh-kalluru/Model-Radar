from __future__ import annotations

import json
import streamlit as st

from config import settings
from web_search import PerplexityWebRetriever
from rag_pipeline import WebRAGPipeline
from ui_components import inject_global_css, header, render_sources, build_markdown_report


st.set_page_config(
    page_title="ModelOps Radar — web-RAG change intelligence",
    page_icon="📡",
    layout="wide",
)

inject_global_css()
header()


@st.cache_resource
def get_rag() -> WebRAGPipeline:
    return WebRAGPipeline(
        openai_api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
        embed_model=settings.openai_embed_model,
    )


@st.cache_resource
def get_retriever() -> PerplexityWebRetriever:
    return PerplexityWebRetriever(
        api_key=settings.perplexity_api_key,
        model=settings.perplexity_model,
        base_url=settings.perplexity_base_url,
    )


@st.cache_data(ttl=60 * 15, show_spinner=False)
def cached_retrieve(question: str, stack_profile: str, recency: str, search_mode: str, max_evidence: int, domain_filters: tuple):
    retriever = get_retriever()
    return retriever.retrieve(
        question=question,
        stack_profile=stack_profile,
        recency=recency,
        search_mode=search_mode,
        max_evidence=max_evidence,
        domain_filters=list(domain_filters) if domain_filters else None,
        temperature=0.2,
    )


def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []


init_state()


# Sidebar controls
with st.sidebar:
    st.markdown("### Controls")
    try:
        settings.validate()
        st.success("API keys loaded from environment")
    except Exception as e:
        st.error(str(e))

    depth = st.selectbox("Output depth", ["concise", "balanced", "deep"], index=1)
    recency = st.selectbox("Web recency filter", ["day", "week", "month", "year"], index=2)
    search_mode = st.selectbox("Search mode", ["web", "academic", "sec"], index=0)
    max_evidence = st.slider("Max evidence snippets", 8, 30, 18, step=2)
    top_k = st.slider("Top-K evidence used for RAG", 5, 18, 10, step=1)

    st.markdown("---")
    st.markdown("### Domain filters (optional)")
    st.caption("Bias retrieval toward official documentation and release notes.")
    domain_filters = st.multiselect(
        "Preferred domains",
        options=[
            "platform.openai.com",
            "docs.openai.com",
            "docs.perplexity.ai",
            "docs.anthropic.com",
            "ai.google.dev",
            "python.langchain.com",
            "docs.llamaindex.ai",
            "docs.pinecone.io",
            "weaviate.io",
            "docs.cohere.com",
            "github.com",
        ],
        default=["platform.openai.com", "docs.openai.com", "github.com"],
    )

    st.markdown("---")
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()


# Main layout
col_left, col_right = st.columns([1.25, 0.85], gap="large")

with col_left:
    st.markdown("### Describe your LLM stack")
    st.caption("Include vendors, SDKs, frameworks, vector DB, hosting, and key constraints (latency/cost).")

    stack_profile = st.text_area(
        "Stack profile",
        height=150,
        placeholder=(
            "e.g., OpenAI API (gpt-4o-mini), openai-python v1.x, LangChain, Pinecone, "
            "FastAPI backend, Redis cache, deployed on AWS..."
        ),
    )

    presets = st.selectbox(
        "Preset question",
        [
            "What changed recently that could impact this stack? Summarize breaking changes + recommended actions.",
            "Any recent deprecations or SDK changes I should migrate for?",
            "Any pricing/limits/quota changes that could affect cost or reliability?",
            "Summarize important docs updates and best practices relevant to this stack.",
        ],
        index=0,
    )
    question = st.text_area("Your question", height=90, value=presets)

    run = st.button("📡 Run ModelOps Radar", type="primary", use_container_width=True)

    if run:
        if not stack_profile.strip():
            st.warning("Please enter your stack profile first.")
        else:
            with st.spinner("Retrieving live web evidence (Perplexity) + running RAG synthesis (OpenAI)..."):
                retrieval_json, search_results, raw = cached_retrieve(
                    question=question.strip(),
                    stack_profile=stack_profile.strip(),
                    recency=recency,
                    search_mode=search_mode,
                    max_evidence=max_evidence,
                    domain_filters=tuple(domain_filters),
                )

                rag = get_rag()
                chunks = rag.build_chunks(retrieval_json)
                top = rag.select_top_k(question.strip(), chunks, k=top_k)

                output = rag.synthesize(
                    question=question.strip(),
                    stack_profile=stack_profile.strip(),
                    quick_takeaways=retrieval_json.get("quick_takeaways", []) or [],
                    top_evidence=top,
                    search_results=search_results,
                    depth=depth,
                    temperature=0.2,
                )

                st.session_state.history.insert(
                    0,
                    {
                        "question": question.strip(),
                        "stack_profile": stack_profile.strip(),
                        "retrieval_json": retrieval_json,
                        "search_results": search_results,
                        "output": output,
                    },
                )

            st.success("Done. Review results and sources on the right →")


with col_right:
    st.markdown("### Results")

    if not st.session_state.history:
        st.info("Run a scan to see a source-backed briefing + migration plan.")
    else:
        item = st.session_state.history[0]
        output = item["output"]
        search_results = item["search_results"]

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Brief", "Breaking", "Migration", "Sources", "Debug"]
        )

        with tab1:
            st.markdown(output.get("brief_markdown") or "_No brief generated._")
            if output.get("pricing_markdown"):
                st.markdown("#### Pricing / Limits / Quotas")
                st.markdown(output["pricing_markdown"])

        with tab2:
            st.markdown(output.get("breaking_markdown") or "_No breaking changes section found._")
            if output.get("risk_markdown"):
                st.markdown("#### Risk Notes")
                st.markdown(output["risk_markdown"])

        with tab3:
            st.markdown(output.get("migration_markdown") or "_No migration plan section found._")
            if output.get("gaps_markdown"):
                st.markdown("#### Assumptions & Gaps")
                st.markdown(output["gaps_markdown"])

        with tab4:
            st.caption("Sources returned from live web retrieval. ✅ means used in RAG context selection.")
            render_sources(search_results, highlight_indices=output.get("citations_used", []))

        with tab5:
            st.code(json.dumps(item["retrieval_json"], indent=2), language="json")

        st.markdown("---")
        report_md = build_markdown_report(
            question=item["question"],
            stack_profile=item["stack_profile"],
            output=output,
            search_results=search_results,
        )
        st.download_button(
            "⬇️ Download report (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="modelops_radar_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
