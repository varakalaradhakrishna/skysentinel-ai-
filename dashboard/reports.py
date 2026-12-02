"""
Page 9: Daily Reports & Scalability Benchmark for SkySentinel AI.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.ui_helpers import (
    render_kpi_card,
    render_page_header,
    render_section_header,
    style_plotly_dark,
)
from database.db_manager import DBManager
from modules.benchmark import run_scalability_benchmark
from modules.report_generator import DailyReportGenerator


def render(db: DBManager, session_id: Optional[str]) -> None:
    render_page_header(
        title="Daily Reports & Scalability",
        subtitle="Export grounded Markdown / PDF evaluation reports and benchmark SQLite indexing up to 5,000 frames.",
        eyebrow="REPORTING & BENCHMARKS // EVALUATION",
        badges=[("PDF + MARKDOWN EXPORT", "ok"), ("100–5,000 FRAME BENCHMARK", "sim")],
    )

    rep_gen = DailyReportGenerator(db=db)
    bench_results = st.session_state.get("benchmark_results")

    tab_rep, tab_bench = st.tabs(["📄 Daily Security & PDF Report", "⚡ Scalability Experiment (100 – 5,000 Frames)"])

    with tab_rep:
        md_text = rep_gen.generate_markdown_report(
            session_id=session_id,
            benchmark_results=bench_results,
        )
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇️ Download Markdown Report (.md)",
                data=md_text,
                file_name="skysentinel_daily_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_dl2:
            if st.button("📑 Generate & Prepare PDF Report", type="primary", use_container_width=True):
                pdf_path = rep_gen.generate_pdf_report(
                    session_id=session_id,
                    benchmark_results=bench_results,
                )
                st.session_state["generated_pdf_path"] = str(pdf_path)
                st.success(f"PDF generated: {pdf_path.name}")

        if st.session_state.get("generated_pdf_path"):
            pdf_file = open(st.session_state["generated_pdf_path"], "rb").read()
            st.download_button(
                "⬇️ Download FlytBase Evaluation PDF Report (.pdf)",
                data=pdf_file,
                file_name="SkySentinel_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        render_section_header("Live Report Preview")
        with st.container():
            st.markdown(md_text)

    with tab_bench:
        render_section_header(
            "SQLite Frame Indexing Scalability Experiment",
            "Measured wall-clock timings in isolated WAL databases",
        )

        if st.button("⚡ Run Real Scalability Benchmark (100, 500, 1,000, 5,000 Frames)", type="primary"):
            with st.spinner("Running benchmark across 6,600 total frames in isolated SQLite databases..."):
                bench_results = run_scalability_benchmark((100, 500, 1000, 5000))
                st.session_state["benchmark_results"] = bench_results
                st.success("Benchmark completed with real measured timings.")

        if bench_results:
            bdf = pd.DataFrame(bench_results)
            top_row = bench_results[-1]

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                render_kpi_card("Max Scale Tested", f"{top_row['frame_count']:,}", "Frames per run", accent="cyan", icon="🧱")
            with b2:
                render_kpi_card("5k Processing", f"{top_row['processing_time_sec']:.3f}s", "Resize + SHA-256 hash", accent="blue", icon="⚙️")
            with b3:
                render_kpi_card("5k Bulk Insert", f"{top_row['db_insert_time_sec']:.3f}s", "SQLite WAL transaction", accent="emerald", icon="💾")
            with b4:
                render_kpi_card("5k Search Latency", f"{top_row['search_time_ms']:.2f} ms", "Indexed category + text", accent="amber", icon="⚡")

            st.dataframe(bdf, use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                fig1 = px.line(
                    bdf,
                    x="frame_count",
                    y=["processing_time_sec", "db_insert_time_sec"],
                    markers=True,
                    color_discrete_sequence=["#22d3ee", "#10b981"],
                    title="Frame Processing & SQLite Insertion Time (seconds)",
                )
                fig1.update_xaxes(title="Frame Count")
                fig1.update_yaxes(title="Seconds")
                st.plotly_chart(style_plotly_dark(fig1), use_container_width=True)
            with c2:
                fig2 = px.bar(
                    bdf,
                    x="frame_count",
                    y="search_time_ms",
                    color_discrete_sequence=["#3b82f6"],
                    title="Indexed Frame Search Latency (milliseconds)",
                    text="search_time_ms",
                )
                fig2.update_xaxes(title="Frame Count")
                fig2.update_yaxes(title="Milliseconds")
                st.plotly_chart(style_plotly_dark(fig2), use_container_width=True)
        else:
            st.info("Click the button above to run the live scalability benchmark and plot measured results.")
