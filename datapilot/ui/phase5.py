"""Dataset Understanding page."""
from pathlib import Path

import pandas as pd
import streamlit as st

from ..charts import plotly_chart
from ..reporting import to_csv_zip, to_pdf, to_text, understanding_blocks
from ..understanding import DOMAINS, format_kpi


def dataset_understanding(ctx):
    st.title("Dataset Understanding")
    st.caption("Heuristic analysis of column names, types and values. Check it against what you know about the data.")
    u = ctx.understanding()
    detected = u["detected"]

    a, b = st.columns(2)
    a.metric("Detected domain", detected["domain"])
    b.metric("Confidence", f"{detected['confidence']:.0%}" if detected["confidence"] else "Low")
    auto = f"Use detected ({detected['domain']})"
    options = [auto] + DOMAINS
    current = st.session_state.get("dp_domain")
    choice = st.selectbox("Correct the domain if needed", options,
                          index=options.index(current) if current in options else 0)
    override = None if choice == auto else choice
    if override != current:
        st.session_state["dp_domain"] = override
        st.rerun()
    with st.expander("Why this domain?"):
        for item in detected["evidence"] or ["No column names or values pointed clearly to a known domain."]:
            st.markdown(f"- {item}")
        if detected["alternatives"]:
            st.caption("Other signals: " + ", ".join(f"{d} ({s:g})" for d, s in detected["alternatives"]))

    st.markdown("### Dataset characteristics")
    items = list(u["characteristics"].items())
    for start in (0, 5):
        for column, (label, value) in zip(st.columns(5), items[start:start + 5]):
            column.metric(label, f"{value:,}")

    st.markdown("### Column interpretations")
    table = pd.DataFrame(u["profile"])[["Column", "Role", "Confidence", "Target candidate", "Potential KPI",
                                        "Missing %", "Unique", "Reason"]]
    st.dataframe(table, width="stretch", hide_index=True)

    st.markdown(f"### Key metrics · {u['domain']}")
    for start in range(0, len(u["kpis"]), 4):
        for column, kpi in zip(st.columns(4), u["kpis"][start:start + 4]):
            column.metric(kpi["KPI"], format_kpi(kpi), help=kpi["How calculated"])
    with st.expander("How each metric was calculated"):
        st.dataframe(pd.DataFrame(u["kpis"])[["KPI", "How calculated"]], width="stretch", hide_index=True)
    if u["skipped_kpis"]:
        with st.expander(f"Metrics not calculated ({len(u['skipped_kpis'])})"):
            st.dataframe(pd.DataFrame(u["skipped_kpis"]), width="stretch", hide_index=True)

    st.markdown("### Recommended visualisations")
    if not u["charts"]:
        st.info("There is not enough variation in this data to recommend a chart.")
    for i, spec in enumerate(u["charts"]):
        with st.expander(spec["title"], expanded=i < 2):
            st.markdown(f"**Why:** {spec['why']}")
            try:
                st.plotly_chart(plotly_chart(u["typed"], spec), width="stretch", key=f"rec_chart_{i}")
            except Exception as exc:
                st.info(f"No preview for this chart: {exc}")

    left, right = st.columns(2)
    with left:
        st.markdown("### Suggested analyses")
        for item in u["analyses"]:
            st.markdown(f"- {item}")
    with right:
        st.markdown("### Limitations")
        for item in u["limitations"]:
            st.markdown(f"- {item}")

    st.markdown("### Export this report")
    blocks = [("title", "Dataset Understanding Report"), ("p", f"Source: {ctx.filename} ({ctx.data_label})")] \
        + understanding_blocks(u)
    stem = Path(ctx.filename).stem
    a, b, c = st.columns(3)
    a.download_button("PDF", to_pdf(blocks), f"{stem}_understanding.pdf", "application/pdf")
    b.download_button("TXT", to_text(blocks).encode("utf-8"), f"{stem}_understanding.txt", "text/plain")
    c.download_button("CSV tables (ZIP)", to_csv_zip(blocks), f"{stem}_understanding_csv.zip", "application/zip")
