import io
import zipfile

import openpyxl
import pandas as pd
import pytest
from conftest import ROOT
from streamlit.testing.v1 import AppTest

from datapilot import core, reporting
from datapilot.understanding import understand

APP = str(ROOT / "app.py")


def test_exports_open_and_formulas_are_neutralised():
    df = pd.DataFrame({"note": ["=1+1", "<b>x</b>", "@cmd"] * 15, "value": range(45)})
    num, cat, _ = core.classify_columns(df)
    blocks = reporting.full_report_blocks("t.csv", "Original upload", df, core.generate_insights(df, num, cat),
                                          core.generate_smart_recommendations(df, num, cat), [], None, df,
                                          understand(df), None)
    assert reporting.to_pdf(blocks).startswith(b"%PDF")
    book = openpyxl.load_workbook(io.BytesIO(reporting.to_excel(blocks, df)))
    assert not any(c.data_type == "f" for s in book.worksheets for row in s.iter_rows() for c in row)
    assert zipfile.ZipFile(io.BytesIO(reporting.to_csv_zip(blocks))).testzip() is None
    assert "PREDICTIVE MODELLING" in reporting.to_text(blocks)


@pytest.mark.parametrize("sample", ["Student performance (Excel)", "Retail sales", "HR attrition",
                                    "Unknown domain"])
def test_every_page_and_full_workflow(sample):
    at = AppTest.from_file(APP, default_timeout=200).run()
    at.sidebar.selectbox[0].set_value(sample).run()
    pages = at.sidebar.radio[-1].options

    def go(page):
        at.sidebar.radio[-1].set_value(page).run()
        assert not at.exception, (page, at.exception)
        assert not [e for e in at.error if "could not be completed" in e.value], page

    def click(label):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception, label

    for page in pages:
        go(page)
    go("Data Cleaning Studio")
    click("Generate cleaned preview")
    at.sidebar.radio[0].set_value("Cleaned copy").run()
    go("Predictive Modelling")
    click("Train and compare models")
    assert "dp_model" in at.session_state
    click("Predict")
    go("Final Report")
    click("Build report")
    assert set(at.session_state["dp_report"][1]) == {"pdf", "xlsx", "zip", "txt"}


def test_replacing_the_dataset_clears_old_results():
    at = AppTest.from_file(APP, default_timeout=200).run()
    at.sidebar.selectbox[0].set_value("Retail sales").run()
    at.sidebar.radio[-1].set_value("Predictive Modelling").run()
    next(b for b in at.button if b.label == "Train and compare models").click().run()
    assert "dp_model" in at.session_state
    at.sidebar.selectbox[0].set_value("HR attrition").run()
    assert "dp_model" not in at.session_state
