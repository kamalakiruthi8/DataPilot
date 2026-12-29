"""Final Report page."""
from pathlib import Path

import streamlit as st

from ..core import generate_smart_recommendations
from ..reporting import full_report_blocks, to_csv_zip, to_excel, to_pdf, to_text


def final_report(ctx):
    st.title("Final Report")
    st.markdown("One report with the overview, data quality, findings, charts, recommendations, cleaning summary, "
                "dataset understanding and modelling results.")
    model = st.session_state.get("dp_model")
    cleaned = st.session_state.get("dp_cleaned")
    a, b, c = st.columns(3)
    a.metric("Data analysed", ctx.data_label)
    b.metric("Cleaned copy", "Created" if cleaned else "Not created")
    c.metric("Model results", "Included" if model else "Not trained")
    if not model:
        st.info("To include predictions, train a model on the Predictive Modelling page first.")

    signature = (ctx.data_label, st.session_state.get("dp_domain"),
                 None if model is None else (model["config"], model["trained_at"]),
                 None if cleaned is None else tuple(cleaned[1]))
    if st.button("Build report", type="primary"):
        with st.spinner("Building PDF, Excel, CSV and TXT…"):
            understanding = ctx.understanding()
            blocks = full_report_blocks(
                ctx.filename, ctx.data_label, ctx.df, ctx.findings,
                generate_smart_recommendations(ctx.df, ctx.numeric_cols, ctx.categorical_cols),
                cleaned[1] if cleaned else [], cleaned[0] if cleaned else None, ctx.original,
                understanding, model)
            files = {}
            for label, build in (("pdf", lambda: to_pdf(blocks)), ("xlsx", lambda: to_excel(blocks, ctx.df)),
                                 ("zip", lambda: to_csv_zip(blocks)), ("txt", lambda: to_text(blocks).encode("utf-8"))):
                try:
                    files[label] = build()
                except Exception as exc:
                    st.error(f"The {label.upper()} export failed: {exc}")
            st.session_state["dp_report"] = (signature, files)

    report = st.session_state.get("dp_report")
    if not report:
        return
    if report[0] != signature:
        st.warning("The data, domain or model changed since this report was built. Build it again.")
        return
    stem = Path(ctx.filename).stem
    exports = [("pdf", "PDF report", "report.pdf", "application/pdf"),
               ("xlsx", "Excel workbook", "report.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
               ("zip", "CSV tables (ZIP)", "report_csv.zip", "application/zip"),
               ("txt", "TXT summary", "report.txt", "text/plain")]
    for column, (key, label, suffix, mime) in zip(st.columns(4), exports):
        if key in report[1]:
            column.download_button(label, report[1][key], f"{stem}_datapilot_{suffix}", mime)
