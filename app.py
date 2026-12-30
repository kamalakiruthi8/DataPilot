"""DataPilot entry point: upload, sidebar navigation and page routing."""
import hashlib
import io
from functools import cached_property
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from datapilot.core import classify_columns, generate_insights, load_file
from datapilot.style import CSS
from datapilot.ui import classic, phase5, phase6, phase7
from datapilot.understanding import understand

st.set_page_config(page_title="DataPilot | Data Intelligence", page_icon="🧭", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
px.defaults.template = "plotly_white"

SAMPLES = Path(__file__).parent / "sample_data"
SAMPLE_FILES = {
    "Student performance (Excel)": Path(__file__).parent / "data" / "DataPilot_Student_Performance_Test_Dataset.xlsx",
    "Retail sales": SAMPLES / "retail_sales.csv",
    "HR attrition": SAMPLES / "hr_attrition.csv",
    "Unknown domain": SAMPLES / "unknown_domain.csv",
}
PAGES = {
    "Overview": classic.overview,
    "Data Quality": classic.data_quality,
    "Column Explorer": classic.column_explorer,
    "Relationships": classic.relationships,
    "Insights & Recommendations": classic.insights,
    "Smart Recommendations": classic.smart_recommendations,
    "Data Cleaning Studio": classic.cleaning_studio,
    "Dataset Understanding": phase5.dataset_understanding,
    "Predictive Modelling": phase6.predictive_modelling,
    "EDA Report": classic.eda_report,
    "Final Report": phase7.final_report,
}

cached_load = st.cache_data(show_spinner="Reading your file…", max_entries=3)(load_file)
cached_insights = st.cache_data(show_spinner=False, max_entries=6)(generate_insights)
cached_understand = st.cache_data(show_spinner="Understanding the dataset…", max_entries=6)(understand)


def unique_names(columns):
    """String column names with no repeats."""
    names, used = [], set()
    for column in map(str, columns):
        name, n = column, 1
        while name in used:
            n += 1
            name = f"{column}_{n}"
        used.add(name)
        names.append(name)
    return names


class Context:
    """Everything a page needs about the data currently being analysed."""

    def __init__(self, df, original, filename, data_label):
        self.df, self.original, self.filename, self.data_label = df, original, filename, data_label
        self.numeric_cols, self.categorical_cols, self.date_cols = classify_columns(df)
        self.missing_total = int(df.isna().sum().sum())
        self.duplicate_count = int(df.duplicated().sum())

    @cached_property
    def findings(self):
        return cached_insights(self.df, self.numeric_cols, self.categorical_cols)

    def understanding(self, original=False):
        return cached_understand(self.original if original else self.df, st.session_state.get("dp_domain"))


def forget_dataset():
    for key in list(st.session_state):
        if str(key).startswith("dp_"):
            del st.session_state[key]


with st.sidebar:
    st.markdown("## 🧭 DATAPILOT")
    st.markdown("**DATA INTELLIGENCE WORKSPACE**")
    st.markdown("---")
    st.session_state.setdefault("uploader_round", 0)
    uploaded = st.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls"],
                                key=f"upload_{st.session_state['uploader_round']}",
                                help="Uploading another file replaces the current one.")
    sample = None
    if uploaded is None:
        sample = st.selectbox("…or try a sample", ["(None)"] + [k for k, v in SAMPLE_FILES.items() if v.exists()])
        sample = None if sample == "(None)" else SAMPLE_FILES[sample]
    sheet_picker = st.container()
    workspace = st.container()
    st.markdown("---")
    st.caption("Automated EDA · Understanding · Cleaning · Predictive modelling · Reports")

st.markdown('<div class="eyebrow">DATAPILOT / DATA INTELLIGENCE</div>', unsafe_allow_html=True)

if uploaded is None and sample is None:
    forget_dataset()
    st.title("Turn raw data into clear insights.")
    st.markdown("Upload a dataset to inspect its structure, assess data quality, explore patterns, clean selected "
                "issues, build predictive models and export your results.")
    st.info("Upload a CSV or Excel dataset using the sidebar to begin, or pick a sample.")
    st.markdown("### Your workflow")
    steps = [
        ("01", "Profile & check", "Look at your columns and find missing values and duplicates."),
        ("02", "Clean & understand", "Fix selected issues and see what the dataset is about."),
        ("03", "Model & predict", "Train models, compare them and make predictions."),
        ("04", "Report", "Download your results as PDF, Excel, CSV or TXT."),
    ]
    cards = "".join(
        f'<div class="step" tabindex="0"><div>{number}</div><div class="step-name">{name}</div>'
        f'<div class="step-tip"><b>{name}</b><br>{text}</div></div>'
        for number, name, text in steps)
    st.markdown("""<style>
.flow {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem;margin-bottom:1rem;}
.step {position:relative;background:white;border:1px solid #dfe9e7;border-radius:1rem;padding:1.2rem 1.4rem;}
.step-name {font-size:2.25rem;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.step-tip {display:none;position:absolute;top:calc(100% + 8px);left:0;width:max(100%,230px);z-index:100;
 background:#18383b;color:white;border-radius:.6rem;padding:.8rem 1rem;box-shadow:0 6px 18px #0003;}
.step:last-child .step-tip {left:auto;right:0;}
.step:hover .step-tip, .step:focus .step-tip {display:block;}
@media (max-width:900px) {.flow {grid-template-columns:repeat(2,minmax(0,1fr));}
 .step:nth-child(even) .step-tip {left:auto;right:0;}}
</style>""", unsafe_allow_html=True)
    st.markdown(f'<div class="flow">{cards}</div>', unsafe_allow_html=True)
    st.markdown("DataPilot adapts to the columns in your uploaded dataset. It does not require fixed column names.")
    st.stop()

try:
    filename = uploaded.name if uploaded is not None else sample.name
    file_bytes = uploaded.getvalue() if uploaded is not None else sample.read_bytes()
    sheet = None
    if Path(filename).suffix.lower() in (".xlsx", ".xls"):
        sheets = pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names
        sheet = sheet_picker.selectbox("Choose worksheet", sheets)
    original = cached_load(file_bytes, filename, sheet)
except Exception as exc:
    st.error(f"We couldn't read this file: {exc}")
    st.caption("Check that it is a valid, unprotected CSV or Excel file with a header row.")
    st.stop()

if original is None or original.empty or not len(original.columns):
    st.error("The selected file or worksheet does not contain a usable table.")
    st.stop()
original.columns = unique_names(original.columns)

fingerprint = (hashlib.sha256(file_bytes).hexdigest(), filename, sheet)
if st.session_state.get("dp_fingerprint") != fingerprint:
    forget_dataset()
    st.session_state["dp_fingerprint"] = fingerprint

with workspace:
    data_label = "Original upload"
    if "dp_cleaned" in st.session_state:
        data_label = st.radio("Data to analyse", ["Original upload", "Cleaned copy"], key="dp_source")
    page = st.radio("WORKSPACE", list(PAGES))
    if st.button("Start over"):
        forget_dataset()
        st.session_state["uploader_round"] += 1
        st.rerun()

# the Cleaning Studio always starts from the original upload
if page == "Data Cleaning Studio":
    data_label = "Original upload"
df = st.session_state["dp_cleaned"][0] if data_label == "Cleaned copy" else original

try:
    context = Context(df, original, filename, data_label)
    badge = "🧼 cleaned copy" if data_label == "Cleaned copy" else "📄 original upload"
    st.caption(f"Analysing: **{filename}** ({badge}) · {len(df):,} rows · {df.shape[1]:,} columns")
    if df.empty:
        st.warning("The cleaned copy has no rows. Switch back to the original upload.")
    else:
        PAGES[page](context)
except Exception as exc:
    st.error(f"This page could not be completed for this dataset: {exc}")
    with st.expander("Technical details"):
        st.exception(exc)

st.markdown("---")
st.caption("DataPilot · Explainable analytics and decision support · Results need human review")
