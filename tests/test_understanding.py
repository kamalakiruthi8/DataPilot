import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from datapilot.understanding import UNKNOWN, understand


@pytest.mark.parametrize("name,domain", [("retail_sales", "Sales and Retail"), ("hr_attrition", "Human Resources"),
                                         ("unknown_domain", UNKNOWN)])
def test_sample_domains(name, domain):
    assert understand(pd.read_csv(ROOT / "sample_data" / f"{name}.csv"))["domain"] == domain


def test_column_names_are_not_fixed():
    df = pd.DataFrame({"PatientNo": range(100), "BodyBMI": np.linspace(18, 35, 100),
                       "bloodGlucose": np.linspace(70, 200, 100), "diagnosisCode": ["a", "b"] * 50})
    assert understand(df)["domain"] == "Healthcare"


def test_override_and_missing_columns():
    df = pd.DataFrame({"x": range(40)})
    result = understand(df, "Marketing")
    assert result["domain"] == "Marketing" and result["skipped_kpis"]
    assert not any(k["KPI"] == "Click-through rate" for k in result["kpis"])


def test_no_order_value_without_order_id():
    df = pd.DataFrame({"sales": [10.0, 20.0] * 20, "store": ["a", "b"] * 20, "product": ["p", "q"] * 20})
    assert "Average order value" not in [k["KPI"] for k in understand(df)["kpis"]]


def test_text_dates_and_currency_are_recognised():
    df = pd.DataFrame({"when": ["25/01/2025", "03/02/2025"] * 10, "amt": ["$1,200.50", "$5.00"] * 10})
    typed = understand(df)["typed"]
    assert pd.api.types.is_datetime64_any_dtype(typed["when"]) and typed["amt"].iloc[0] == 1200.5


@pytest.mark.parametrize("df", [pd.DataFrame({"a": [None, None]}), pd.DataFrame({"a": [1]}),
                                pd.DataFrame({1: [True, False] * 3})])
def test_degenerate_frames(df):
    assert understand(df)["profile"]
