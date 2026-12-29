import pandas as pd
from conftest import ROOT

from datapilot import core

XLSX = ROOT / "data" / "DataPilot_Student_Performance_Test_Dataset.xlsx"


def load():
    return core.load_file(XLSX.read_bytes(), XLSX.name, "Student_Data")


def test_sample_profile():
    df = load()
    assert df.shape == (323, 13) and df.duplicated().sum() == 3


def test_cleaning_does_not_touch_original():
    df = load()
    before = df.copy()
    num, cat, _ = core.classify_columns(df)
    cleaned, actions = core.build_cleaned_data(df, True, num, cat, "Median", "Use 'Unknown'",
                                               ["Sleep_Hours"], ["Class_Participation"], False, [])
    pd.testing.assert_frame_equal(df, before)
    assert len(cleaned) == 320 and cleaned["Sleep_Hours"].notna().all() and actions


def test_semicolon_csv():
    assert core.load_file(b"a;b\n1;2\n", "x.csv").shape == (1, 2)


def test_recommendations_and_reports():
    df = load()
    num, cat, _ = core.classify_columns(df)
    findings = core.generate_insights(df, num, cat)
    assert core.generate_smart_recommendations(df, num, cat, "Performance_Band")
    assert "LIMITATIONS" in core.detailed_report(df, "x", findings)
