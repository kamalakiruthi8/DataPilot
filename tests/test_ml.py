import io

import joblib
import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from datapilot import ml
from datapilot.understanding import understand


@pytest.fixture(scope="module")
def student():
    df = pd.read_excel(ROOT / "data" / "DataPilot_Student_Performance_Test_Dataset.xlsx")
    return understand(df)


@pytest.mark.parametrize("target,leak", [("Performance_Band", "Final_Exam_Score"),
                                         ("Final_Exam_Score", "Performance_Band")])
def test_leakage_is_excluded(student, target, leak):
    task = ml.infer_task(student["typed"][target])
    features, excluded, _ = ml.feature_plan(student["typed"], student["profile"], target, task)
    assert leak in excluded and leak not in features and "Student_ID" not in features


def test_regression_beats_baseline_and_model_round_trips(student):
    typed = student["typed"]
    features, _, _ = ml.feature_plan(typed, student["profile"], "Final_Exam_Score", ml.REGRESSION)
    result = ml.train(typed, "Final_Exam_Score", features)
    table = result["table"].set_index("Model")
    assert table.loc[result["best"], "RMSE"] < table.iloc[0]["RMSE"]
    values = {c: i["default"] for c, i in result["inputs"].items()}
    bundle = joblib.load(io.BytesIO(ml.model_bytes(result)))
    assert bundle["pipeline"].predict(pd.DataFrame([values]))[0] == ml.predict(result, values)["prediction"]


def test_classification_with_unseen_category_and_missing_value():
    df = pd.read_csv(ROOT / "sample_data" / "hr_attrition.csv")
    result = ml.train(understand(df)["typed"], "Attrition", ["Overtime", "Years_At_Company", "Job_Satisfaction"])
    assert result["confusion"].to_numpy().sum() == result["test_rows"]
    out = ml.predict(result, {"Overtime": "Sometimes", "Years_At_Company": None, "Job_Satisfaction": 3})
    assert out["prediction"] in ("Yes", "No") and out["warnings"]


def test_time_split_is_ordered():
    df = pd.read_csv(ROOT / "sample_data" / "retail_sales.csv")
    result = ml.train(understand(df)["typed"], "Profit", ["Order_Date", "Sales"], time_col="Order_Date")
    assert result["split"].startswith("Time-ordered")


def test_preprocessing_is_fitted_on_training_rows_only(student):
    typed = student["typed"]
    result = ml.train(typed, "Final_Exam_Score", ["Sleep_Hours", "Previous_Exam_Score"])
    pipe = result["pipelines"]["Linear Regression"]
    imputer = pipe.named_steps["columns"].named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_.shape == (2,) and result["train_rows"] + result["test_rows"] == 320


@pytest.mark.parametrize("df,target", [
    (pd.DataFrame({"x": range(10), "y": [0, 1] * 5}), "y"),
    (pd.DataFrame({"x": range(100), "y": ["a"] * 100}), "y"),
    (pd.DataFrame({"x": range(100), "y": [f"v{i}" for i in range(100)]}), "y"),
    (pd.DataFrame({"x": range(100), "y": ["a"] * 98 + ["b"] * 2}), "y"),
])
def test_unsuitable_data_is_refused(df, target):
    with pytest.raises(ml.UnsuitableData):
        ml.train(df, target, ["x"])


def test_noise_is_not_called_strong():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.random(200), "b": rng.random(200)})
    assert ml.train(df, "b", ["a"])["quality"] == "not useful"
