"""Phase 1-4 pages. Page bodies are the original app.py code, wrapped in functions."""
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ..core import (build_cleaned_data, detailed_report, excel_bytes,
                    generate_smart_recommendations, make_smart_action_plan)


def overview(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Overview")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{rows:,}")
    b.metric("Columns", f"{cols:,}")
    c.metric("Missing cells", f"{missing_total:,}")
    d.metric("Duplicate rows", f"{duplicate_count:,}")
    left, right = st.columns([1, 1])
    with left:
        type_counts = pd.DataFrame({
            "Column type": ["Numeric", "Categorical / boolean", "Date / time", "Other"],
            "Columns": [len(numeric_cols), len(categorical_cols), len(date_cols),
                        cols - len(numeric_cols) - len(categorical_cols) - len(date_cols)]
        })
        fig = px.pie(type_counts, names="Column type", values="Columns", hole=.58)
        fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("### Data preview")
        st.dataframe(df.head(10), width="stretch", hide_index=True)
    st.markdown("### Column inventory")
    inventory = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data type": [str(x) for x in df.dtypes],
        "Non-null": [int(df[c].notna().sum()) for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns]
    })
    st.dataframe(inventory, width="stretch", hide_index=True)


def data_quality(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Data Quality")
    a, b, c = st.columns(3)
    a.metric("Missing cells", f"{missing_total:,}")
    b.metric("Duplicate rows", f"{duplicate_count:,}")
    c.metric("Columns with missing data", f"{int((df.isna().sum() > 0).sum()):,}")
    missing = df.isna().sum().rename("Missing values").reset_index()
    missing.columns = ["Column", "Missing values"]
    missing["Missing %"] = (missing["Missing values"] / rows * 100).round(2)
    missing = missing[missing["Missing values"] > 0].sort_values("Missing values", ascending=False)
    if len(missing):
        st.plotly_chart(px.bar(missing, x="Column", y="Missing values", hover_data=["Missing %"]), width="stretch")
        st.dataframe(missing, width="stretch", hide_index=True)
    else:
        st.success("No missing values detected.")
    if duplicate_count:
        st.warning(f"{duplicate_count:,} fully duplicated rows detected. DataPilot has not removed them.")
        st.dataframe(df[df.duplicated(keep=False)].head(50), width="stretch", hide_index=True)
    else:
        st.success("No fully duplicated rows detected.")
    st.caption("DataPilot flags potential issues; it does not silently delete or modify uploaded records.")


def column_explorer(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Column Explorer")
    selected = st.selectbox("Choose a column", df.columns.tolist())
    series = df[selected]
    a, b, c = st.columns(3)
    a.metric("Data type", str(series.dtype))
    b.metric("Non-missing", f"{int(series.notna().sum()):,}")
    c.metric("Unique values", f"{int(series.nunique(dropna=True)):,}")
    if pd.api.types.is_numeric_dtype(series):
        values = series.dropna()
        if len(values):
            a, b, c, d = st.columns(4)
            a.metric("Mean", f"{values.mean():,.2f}")
            b.metric("Median", f"{values.median():,.2f}")
            c.metric("Minimum", f"{values.min():,.2f}")
            d.metric("Maximum", f"{values.max():,.2f}")
            left, right = st.columns(2)
            with left:
                st.plotly_chart(px.histogram(values, nbins=30, title="Distribution"), width="stretch")
            with right:
                st.plotly_chart(px.box(values, title="Box plot"), width="stretch")
        else:
            st.info("No non-missing numeric values in this column.")
    elif pd.api.types.is_datetime64_any_dtype(series):
        date_counts = series.dropna().dt.date.value_counts().sort_index().reset_index()
        date_counts.columns = ["Date", "Rows"]
        st.plotly_chart(px.line(date_counts, x="Date", y="Rows"), width="stretch")
    else:
        counts = series.astype("string").fillna("(Missing)").value_counts().head(30).rename_axis("Value").reset_index(name="Count")
        st.plotly_chart(px.bar(counts, x="Value", y="Count", title="Most frequent values"), width="stretch")
        st.dataframe(counts, width="stretch", hide_index=True)
    with st.expander("Descriptive statistics"):
        st.dataframe(series.describe().to_frame("Value").astype(str), width="stretch")


def relationships(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Relationships")
    if len(numeric_cols) >= 2:
        st.markdown("### Numeric correlation")
        corr = df[numeric_cols].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto",
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1), width="stretch")
        x, y = st.columns(2)
        with x:
            xcol = st.selectbox("X-axis", numeric_cols, index=0)
        with y:
            ycol = st.selectbox("Y-axis", numeric_cols, index=1)
        color_options = ["(None)"] + categorical_cols
        color_col = st.selectbox("Colour by (optional)", color_options)
        chosen = [xcol, ycol] + ([color_col] if color_col != "(None)" else [])
        plot_df = df[chosen].dropna()
        st.plotly_chart(px.scatter(plot_df, x=xcol, y=ycol,
                                   color=color_col if color_col != "(None)" else None,
                                   opacity=.7, title=f"{ycol} vs {xcol}"), width="stretch")
    else:
        st.info("At least two numeric columns are needed for correlation analysis.")
    if numeric_cols and categorical_cols:
        st.markdown("### Compare numeric values across categories")
        cat = st.selectbox("Category", categorical_cols)
        num = st.selectbox("Numeric measure", numeric_cols)
        temp = df[[cat, num]].copy()
        temp[num] = pd.to_numeric(temp[num], errors="coerce")
        grouped = temp.groupby(cat, dropna=False)[num].agg(["count", "mean", "median"]).reset_index()
        st.plotly_chart(px.bar(grouped.head(30), x=cat, y="mean", hover_data=["count", "median"],
                               title=f"Average {num} by {cat}"), width="stretch")
        st.dataframe(grouped, width="stretch", hide_index=True)


def insights(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Insights & Recommendations")
    st.markdown("DataPilot scans for completeness issues, duplicate records, potential outliers, category concentration and numeric relationships.")
    st.caption("Transparent, rule-based observations — not causal conclusions or predictions.")
    for item in findings:
        st.markdown(f"""
        <div class="insight">
          <div style="font-weight:700;color:#147d78;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em">{escape(str(item['type']))}</div>
          <div style="font-weight:600;margin:5px 0;color:#173b40">{escape(str(item['finding']))}</div>
          <div style="color:#536b6b;font-size:.92rem"><b>Why it matters:</b> {escape(str(item['why']))}</div>
          <div style="color:#536b6b;font-size:.92rem"><b>Suggested next step:</b> {escape(str(item['suggestion']))}</div>
        </div>
        """, unsafe_allow_html=True)
    if len(numeric_cols) >= 2:
        st.markdown("### Strongest numeric relationships")
        corr = df[numeric_cols].corr(numeric_only=True)
        pair_rows = []
        for i, a in enumerate(numeric_cols):
            for b in numeric_cols[i+1:]:
                val = corr.loc[a, b]
                if pd.notna(val):
                    pair_rows.append({"Column A": a, "Column B": b, "Correlation": round(float(val), 3)})
        pair_df = pd.DataFrame(pair_rows)
        if not pair_df.empty:
            pair_df["Absolute correlation"] = pair_df["Correlation"].abs()
            st.dataframe(pair_df.sort_values("Absolute correlation", ascending=False).drop(
                columns="Absolute correlation").head(10), width="stretch", hide_index=True)
    report = "\n\n".join([f"{x['type']}\n{x['finding']}\nWhy: {x['why']}\nNext step: {x['suggestion']}" for x in findings])
    st.download_button("Download intelligent insights report", report.encode("utf-8"),
                       file_name=f"{Path(filename).stem}_datapilot_insights.txt", mime="text/plain")


def smart_recommendations(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Smart Recommendations")
    st.markdown("Turn the dataset checks into a prioritised, evidence-linked action plan. Every recommendation shows what was detected, why it matters and what to review next.")
    st.caption("Phase 4 · Transparent rule-based guidance · Human review required")

    target_options = ["(Not selected)"] + df.columns.astype(str).tolist()
    target_choice = st.selectbox(
        "Optional: choose the outcome / target column",
        target_options,
        help="Select the column you ultimately want to understand or predict. DataPilot will check class balance or descriptive numeric association; it will not train a model here."
    )
    target_col = None if target_choice == "(Not selected)" else target_choice
    recommendations = generate_smart_recommendations(df, numeric_cols, categorical_cols, target_col)
    high_count = sum(x["Priority"] == "High" for x in recommendations)
    medium_count = sum(x["Priority"] == "Medium" for x in recommendations)
    low_count = sum(x["Priority"] == "Low" for x in recommendations)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Actionable findings", len(recommendations))
    k2.metric("High priority", high_count)
    k3.metric("Medium priority", medium_count)
    k4.metric("Low priority", low_count)

    st.markdown("### Prioritised action plan")
    priority_filter = st.multiselect("Show priority levels", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    visible = [x for x in recommendations if x["Priority"] in priority_filter]
    if not visible:
        st.info("No recommendations match the selected priority filter.")
    for index, item in enumerate(visible, 1):
        with st.container(border=True):
            top_a, top_b = st.columns([5, 1])
            top_a.markdown(f"**{index}. {item['Area']}**")
            top_b.markdown(f"**{item['Priority']} priority**")
            st.markdown(item["Finding"])
            st.caption(f"Evidence: {item['Evidence']}")
            st.markdown(f"**Why it matters:** {item['Why it matters']}")
            st.markdown(f"**Recommended next step:** {item['Recommended action']}")

    if target_col:
        st.markdown("### Target column review")
        target_series = df[target_col]
        distinct = int(target_series.nunique(dropna=True))
        is_categorical_target = (not pd.api.types.is_numeric_dtype(target_series)) or distinct <= 15
        if is_categorical_target:
            target_counts = target_series.astype("string").fillna("(Missing)").value_counts().rename_axis("Class").reset_index(name="Records")
            left, right = st.columns([1.2, 1])
            with left:
                st.plotly_chart(px.bar(target_counts.head(25), x="Class", y="Records", title="Target class distribution"), width="stretch")
            with right:
                st.dataframe(target_counts, width="stretch", hide_index=True)
            if len(target_counts) >= 2:
                smallest = max(int(target_counts["Records"].min()), 1)
                ratio = int(target_counts["Records"].max()) / smallest
                if ratio >= 3:
                    st.warning(f"Class imbalance review: the largest class is {ratio:.1f}× the smallest. For later modelling, consider stratified splitting and per-class metrics.")
                else:
                    st.success("No strong class imbalance was flagged by the 3× screening rule.")
        else:
            st.markdown("This appears to be a continuous numeric target. The table below shows the strongest linear associations with other numeric columns.")
            if len(numeric_cols) >= 2:
                corr_to_target = df[numeric_cols].corr(numeric_only=True)[target_col].drop(labels=[target_col], errors="ignore").dropna()
                if len(corr_to_target):
                    target_table = corr_to_target.rename("Correlation with target").to_frame()
                    target_table["Absolute correlation"] = target_table["Correlation with target"].abs()
                    target_table = target_table.sort_values("Absolute correlation", ascending=False).drop(columns="Absolute correlation")
                    st.dataframe(target_table, width="stretch")
                else:
                    st.info("There are not enough valid numeric values to calculate correlations with this target.")
            else:
                st.info("At least two numeric columns are needed for numeric target association checks.")

    st.markdown("### Download your action plan")
    action_plan = make_smart_action_plan(filename, df, recommendations, target_col)
    csv_plan = pd.DataFrame(recommendations)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button("Download recommendations (CSV)", csv_plan.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{Path(filename).stem}_datapilot_phase4_actions.csv", mime="text/csv")
    with dl2:
        st.download_button("Download action plan (TXT)", action_plan.encode("utf-8"),
                           file_name=f"{Path(filename).stem}_datapilot_phase4_action_plan.txt", mime="text/plain")
    st.warning("These recommendations are generated from transparent screening rules. They are not model predictions, causal claims or automatic instructions to change data. Review each finding with domain knowledge.")


def cleaning_studio(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Data Cleaning Studio")
    st.markdown("Choose the transformations you want to apply. Your uploaded original stays unchanged; DataPilot creates a separate cleaned copy for preview and export.")
    if duplicate_count:
        drop_duplicates = st.checkbox(f"Remove fully duplicated rows ({duplicate_count:,} detected)", value=False)
    else:
        drop_duplicates = False
        st.success("No fully duplicated rows detected.")
    st.markdown("### Handle missing values")
    numeric_missing_cols = [c for c in numeric_cols if df[c].isna().any()]
    categorical_missing_cols = [c for c in categorical_cols if df[c].isna().any()]
    left, right = st.columns(2)
    with left:
        st.markdown("**Numeric columns**")
        num_strategy = st.selectbox("Numeric fill method", ["Leave unchanged", "Median", "Mean", "Zero"], index=0)
        fill_numeric = st.multiselect("Apply to numeric columns", numeric_missing_cols, default=[])
    with right:
        st.markdown("**Categorical columns**")
        cat_strategy = st.selectbox("Categorical fill method", ["Leave unchanged", "Most frequent value", "Use 'Unknown'"], index=0)
        fill_categorical = st.multiselect("Apply to categorical columns", categorical_missing_cols, default=[])
    st.markdown("### Potential outliers")
    st.caption("IQR capping limits extreme numeric values to the 1.5×IQR boundaries. It does not delete rows.")
    cap_outliers = st.checkbox("Enable IQR outlier capping", value=False)
    cap_columns = st.multiselect("Numeric columns to cap", numeric_cols, default=[]) if cap_outliers else []
    if st.button("Generate cleaned preview", type="primary"):
        st.session_state["dp_clean_settings"] = {
            "drop_duplicates": drop_duplicates,
            "numeric_strategy": num_strategy,
            "categorical_strategy": cat_strategy,
            "fill_numeric": fill_numeric,
            "fill_categorical": fill_categorical,
            "cap_outliers": cap_outliers,
            "cap_columns": cap_columns
        }
        st.session_state["dp_clean_ready"] = True
        st.session_state.pop("dp_cleaned", None)

    settings = st.session_state.get("dp_clean_settings")
    if settings and st.session_state.get("dp_clean_ready"):
        if "dp_cleaned" not in st.session_state:
            with st.spinner("Cleaning a copy of your data…"):
                cleaned, actions = build_cleaned_data(
                    df, settings["drop_duplicates"], numeric_cols, categorical_cols,
                    settings["numeric_strategy"], settings["categorical_strategy"],
                    settings["fill_numeric"] if settings["numeric_strategy"] != "Leave unchanged" else [],
                    settings["fill_categorical"] if settings["categorical_strategy"] != "Leave unchanged" else [],
                    settings["cap_outliers"], settings["cap_columns"]
                )
                st.session_state["dp_cleaned"] = (cleaned, actions)
            st.rerun()
        cleaned, actions = st.session_state["dp_cleaned"]
        st.success("Cleaned copy ready. Use **Data to analyse** in the sidebar to switch the analysis pages to it.")
        st.markdown("---")
        st.markdown("### Before vs after")
        a, b, c = st.columns(3)
        a.metric("Rows", f"{len(cleaned):,}", delta=f"{len(cleaned)-len(df):+,}")
        b.metric("Missing cells", f"{int(cleaned.isna().sum().sum()):,}",
                 delta=f"{int(cleaned.isna().sum().sum())-missing_total:+,}", delta_color="inverse")
        c.metric("Duplicate rows", f"{int(cleaned.duplicated().sum()):,}",
                 delta=f"{int(cleaned.duplicated().sum())-duplicate_count:+,}", delta_color="inverse")
        st.markdown("**Cleaning log**")
        for action in actions:
            st.markdown(f"- {action}")
        st.markdown("**Cleaned data preview**")
        st.dataframe(cleaned.head(30), width="stretch", hide_index=True)
        st.download_button("Download cleaned dataset (CSV)", cleaned.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"{Path(filename).stem}_cleaned.csv", mime="text/csv")
        st.download_button("Download cleaned workbook (Excel)", excel_bytes(cleaned, df, actions),
                           file_name=f"{Path(filename).stem}_cleaned.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.warning("Review the cleaning log and preview before using the exported data. Median/mean filling and outlier capping change values and may not be appropriate for every dataset.")
    else:
        st.info("Select the cleaning actions you want, then click **Generate cleaned preview**. No changes are applied until you do.")


def eda_report(ctx):
    df, filename = ctx.df, ctx.filename
    rows, cols = df.shape
    numeric_cols, categorical_cols, date_cols = ctx.numeric_cols, ctx.categorical_cols, ctx.date_cols
    findings = ctx.findings
    missing_total, duplicate_count = ctx.missing_total, ctx.duplicate_count
    st.title("Detailed EDA Report")
    st.markdown("Generate a text report containing the dataset profile, column inventory, descriptive statistics, category summaries, correlations and automated observations.")
    report_text = detailed_report(df, filename, findings)
    a, b, c = st.columns(3)
    a.metric("Numeric columns", len(numeric_cols))
    b.metric("Categorical columns", len(categorical_cols))
    c.metric("Date columns", len(date_cols))
    with st.expander("Preview report"):
        st.text(report_text[:12000])
        if len(report_text) > 12000:
            st.caption("Preview shortened here; the download contains the complete report.")
    st.download_button("Download detailed EDA report", report_text.encode("utf-8"),
                       file_name=f"{Path(filename).stem}_datapilot_eda_report.txt",
                       mime="text/plain")

