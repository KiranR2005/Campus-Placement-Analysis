"""
Streamlit Search Interface for Project 2: Mini Search Engine (Phase 9).

Provides reusable UI components for BOTH:
1. Wikipedia Article Search Engine (107 articles, TF-IDF + cosine + snippets + benchmarks)
2. Student-Profile Search Workbench (9,000 profiles, TF-IDF vs Simple Keyword Match + filters)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from database.repositories.student_repository import get_active_version_id, log_audit_event  # noqa: E402
from mini_search_engine.src.evaluation import evaluate_wikipedia_search  # noqa: E402
from mini_search_engine.src.search import MiniSearchEngine  # noqa: E402
from mini_search_engine.src.student_search import StudentProfileSearchEngine  # noqa: E402


@st.cache_resource(show_spinner=False)
def get_cached_wiki_engine() -> MiniSearchEngine:
    return MiniSearchEngine.from_disk()


@st.cache_resource(show_spinner=False)
def get_cached_student_engine(active_version_id: int | None = None) -> StudentProfileSearchEngine:
    return StudentProfileSearchEngine.from_active_dataset()


def render_wikipedia_search_ui() -> None:
    """Render the Wikipedia Mini Search Engine tab/page."""
    st.title("Wikipedia Mini Search Engine (DSA I & II)")
    st.caption(
        "Custom Python Hash-Map inverted index, normalized TF, smoothed IDF = log((N+1)/(DF+1))+1, "
        "and cosine similarity across 107 genuine Wikipedia articles."
    )

    engine = get_cached_wiki_engine()
    stats = engine.index.compute_statistics(top_n=10)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Articles", f"{stats['total_documents_indexed']}")
    c2.metric("Unique Vocabulary", f"{stats['total_unique_terms']:,}")
    c3.metric("Total Token Positions", f"{stats['total_token_occurrences']:,}")
    c4.metric("Index Build Time", f"{stats['construction_time_sec']:.4f} s")

    with st.form("wiki_search_form"):
        q_col, k_col = st.columns([4, 1])
        query = q_col.text_input(
            "Search Wikipedia Articles",
            value="inverted index",
            placeholder="e.g. machine learning gradient descent, hash table time complexity",
        )
        top_k = k_col.number_input("Max Results", min_value=1, max_value=25, value=5)
        submitted = st.form_submit_button("Search Articles", type="primary")

    if submitted or query:
        resp = engine.search(query=query, top_k=int(top_k))
        m = resp.metrics
        if submitted:
            try:
                log_audit_event(
                    "search",
                    "wiki_search_query",
                    {"query": query, "hits": m["candidate_document_count"]},
                )
            except Exception:
                pass

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Candidate Docs", m["candidate_document_count"])
        m2.metric("Returned", m["returned_document_count"])
        m3.metric("Total Latency", f"{m['total_execution_time_ms']:.2f} ms")
        m4.metric("Scoring Time", f"{m['tfidf_scoring_time_ms']:.4f} ms")

        if resp.unknown_terms:
            st.caption(f"Ignored out-of-vocabulary terms: `{', '.join(resp.unknown_terms)}`")

        if not resp.results:
            st.warning("No matching documents found for your query.")
        else:
            for item in resp.results:
                with st.container(border=True):
                    st.markdown(
                        f"**#{item['rank']} — [{item['title']}]({item['source_url']})**  "
                        f"`{item['doc_id']}` • *{item['topic_category']}* • "
                        f"Relevance Score: **`{item['relevance_score']:.4f}`**"
                    )
                    st.markdown(item["snippet"])
                    st.caption(f"Matched terms: `{', '.join(item['matching_terms'])}`")

    with st.expander("Run Benchmark Evaluation Suite (8 Query Types)"):
        if st.button("Run Wikipedia Search Benchmarks"):
            bench = evaluate_wikipedia_search(engine=engine, top_k=5)
            st.write(
                f"Mean P@5: **{bench['mean_precision_at_5']:.4f}** | "
                f"Mean R@5: **{bench['mean_recall_at_5']:.4f}** | "
                f"MRR: **{bench['mean_reciprocal_rank']:.4f}**"
            )
            bdf = pd.DataFrame(bench["query_benchmarks"])
            st.dataframe(bdf, use_container_width=True, hide_index=True)
            st.plotly_chart(
                px.bar(
                    bdf,
                    x="query_type",
                    y="total_ms",
                    title="Query Execution Latency by Query Type (ms)",
                    labels={"query_type": "Query Type", "total_ms": "Latency (ms)"},
                ),
                use_container_width=True,
            )


def render_student_search_ui() -> None:
    """Render the Student-Profile Search Workbench (TF-IDF vs Keyword Match)."""
    st.title("Student-Profile Mini Search Workbench (DSA I & II)")
    st.caption(
        "Compare custom Inverted Index TF-IDF Ranking (DSA II) against Simple Keyword Match (DSA I) "
        "across validated student records with branch, tier, and placement filters."
    )

    active_vid = get_active_version_id()
    eng = get_cached_student_engine(active_vid)
    if st.button("Rebuild Student Index"):
        get_cached_student_engine.clear()
        eng = get_cached_student_engine(active_vid)
        st.success(f"Rebuilt student index over {len(eng.index.doc_lengths):,} profiles in {eng.build_time_sec:.4f}s.")

    branches = ["All"] + sorted(eng.df["branch"].dropna().unique().tolist())
    tiers = ["All"] + sorted(eng.df["college_tier"].dropna().unique().tolist())
    statuses = ["All", "Placed", "Not Placed"]

    with st.form("student_search_form"):
        c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
        query = c1.text_input("Search Skills / Role / Branch / Company", value="python machine learning")
        branch = c2.selectbox("Branch", options=branches)
        tier = c3.selectbox("College Tier", options=tiers)
        status = c4.selectbox("Status", options=statuses)
        submitted = st.form_submit_button("Search Student Profiles", type="primary")

    if submitted or query:
        tfidf_res = eng.search_tfidf(query, top_k=8, branch=branch, college_tier=tier, placement_status=status)
        kw_res = eng.search_keyword_match(query, top_k=8, branch=branch, college_tier=tier, placement_status=status)
        if submitted:
            try:
                log_audit_event(
                    "search",
                    "student_search_query",
                    {"query": query, "hits": tfidf_res["total_hits"]},
                )
            except Exception:
                pass

        left, right = st.columns(2)
        with left:
            st.subheader(f"TF-IDF Ranking (DSA II) — {tfidf_res['total_hits']} hits ({tfidf_res['execution_time_ms']:.2f} ms)")
            if not tfidf_res["results"]:
                st.info("No matching profiles.")
            for r in tfidf_res["results"]:
                with st.container(border=True):
                    sal_str = f" | Salary: {r['salary_lpa']} LPA" if pd.notna(r["salary_lpa"]) else ""
                    st.markdown(
                        f"**#{r['rank']} {r['student_id']}** — {r['branch']} ({r['college_tier']}) • "
                        f"*{r['target_role']}* • `{r['placement_status']}` • Score: `{r['relevance_score']:.4f}`"
                    )
                    st.caption(
                        f"CGPA: {r['cgpa']} | Coding: {r['coding_score']} | Internships: {r['internships']}{sal_str}\n\n"
                        f"Skills: {r['skills']}"
                    )

        with right:
            st.subheader(f"Simple Keyword Match (DSA I) — {kw_res['total_hits']} hits ({kw_res['execution_time_ms']:.2f} ms)")
            if not kw_res["results"]:
                st.info("No matching profiles.")
            for r in kw_res["results"]:
                with st.container(border=True):
                    st.markdown(
                        f"**#{r['rank']} {r['student_id']}** — {r['branch']} ({r['college_tier']}) • "
                        f"*{r['target_role']}* • `{r['placement_status']}` • "
                        f"Matched: `{r['matched_term_count']}` terms ({r['raw_occurrences']} occ)"
                    )
                    st.caption(f"CGPA: {r['cgpa']} | Skills: {r['skills']}")


def main() -> None:
    """Standalone Streamlit entry point for Mini Search Engine."""
    st.set_page_config(page_title="Mini Search Engine (DSA I & II)", layout="wide")
    tab1, tab2 = st.tabs(["Wikipedia Search (107 Articles)", "Student-Profile Search (9,000 Profiles)"])
    with tab1:
        render_wikipedia_search_ui()
    with tab2:
        render_student_search_ui()


if __name__ == "__main__":
    main()
