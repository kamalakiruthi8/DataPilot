"""Predictive Modelling page."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from .. import ml
from ..safety import csv_safe


@st.cache_data(show_spinner="Checking columns for leakage…")
def _feature_plan(typed, profile, target, task):
    return ml.feature_plan(typed, profile, target, task)


def predictive_modelling(ctx):
    st.title("Predictive Modelling")
    st.caption("Models train on the original upload (exact duplicates removed). Missing values are handled inside "
               "the model, using training rows only, so Cleaning Studio edits are not applied here.")
    u = ctx.understanding(original=True)
    typed, profile = u["typed"], u["profile"]
    assessment = ml.assess(typed, profile)

    st.markdown("### 1 · Suitability")
    (st.success if assessment["suitable"] else st.error)(
        ("Suitable for modelling. " if assessment["suitable"] else "Not suitable for modelling. ")
        + " ".join(assessment["reasons"]))
    if not assessment["suitable"]:
        st.info("You can still use every other part of DataPilot with this dataset.")
        return

    st.markdown("### 2 · Target")
    suggested = [t["column"] for t in assessment["targets"]]
    others = [c for c in typed.columns if c not in suggested]
    target = st.selectbox("What do you want to predict?", suggested + others,
                          help="Columns that can be modelled are listed first. Confirm the choice makes sense.")
    task = ml.infer_task(typed[target])
    if ml.is_numeric(typed[target]) and typed[target].nunique() > 2:
        labels = {"Regression (predict a number)": ml.REGRESSION,
                  "Classification (predict a group)": ml.CLASSIFICATION}
        names = list(labels)
        task = labels[st.radio("Problem type", names, index=0 if task == ml.REGRESSION else 1,
                               horizontal=True, key=f"task_{target}")]
    else:
        st.write(f"Problem type: **{task}**")
    problems, warnings, task = ml.check_target(typed, target, task)
    for text in warnings:
        st.warning(text)
    if problems:
        for text in problems:
            st.error(text)
        return

    st.markdown("### 3 · Inputs and validation")
    recommended, excluded, plan_warnings = _feature_plan(typed, profile, target, task)
    features = st.multiselect("Input columns", [c for c in typed.columns if c != target], default=recommended,
                              key=f"features_{target}_{task}",
                              help="Only keep information that is known before the outcome happens.")
    for text in plan_warnings:
        st.warning(text)
    forced = [f for f in features if f in excluded]
    if forced:
        st.warning("You added excluded columns: " + "; ".join(f"{f} ({excluded[f]})" for f in forced)
                   + ". Scores may be misleading.")
    if excluded:
        with st.expander(f"Excluded by default ({len(excluded)})"):
            st.dataframe(pd.DataFrame({"Column": list(excluded), "Reason": list(excluded.values())}),
                         width="stretch", hide_index=True)

    dates = [c for c in typed.columns if pd.api.types.is_datetime64_any_dtype(typed[c]) and c != target]
    groups = [p["Column"] for p in profile if p["Column"] != target and p["Role"] != "Numerical measure"
              and p["Role"] != "Date / Time" and 10 <= p["Unique"] < len(typed) * .8]
    options = ["Random"] + (["Time-ordered"] if dates else []) + (["Grouped"] if groups else [])
    mode = st.radio("How should test data be held out?", options, horizontal=True,
                    help="Time-ordered tests on the latest period. Grouped keeps all rows of one entity together.")
    time_col = group_col = None
    if mode == "Time-ordered":
        time_col = st.selectbox("Date column", dates)
    elif mode == "Grouped":
        group_col = st.selectbox("Group column", groups)
    elif dates:
        st.caption("This data has dates. If you want to predict the future, choose Time-ordered.")
    elif groups:
        st.caption("If several rows describe the same person or item, choose Grouped.")
    test_size = st.slider("Share of rows held out for testing", .1, .4, .2, .05)

    config = (target, task, tuple(features), time_col, group_col, round(test_size, 2))
    if st.button("Train and compare models", type="primary", disabled=not features):
        bar = st.progress(0.0, "Starting…")
        try:
            result = ml.train(typed, target, features, task, time_col, group_col, test_size,
                              progress=lambda f, text: bar.progress(f, text))
            result["config"] = config
            st.session_state["dp_model"] = result
        except ml.UnsuitableData as exc:
            st.session_state.pop("dp_model", None)
            st.error(str(exc))
        except Exception as exc:
            st.session_state.pop("dp_model", None)
            st.error(f"Training failed: {exc}. Try removing unusual columns.")
        bar.empty()

    result = st.session_state.get("dp_model")
    if result is None:
        return
    if result["config"] != config:
        st.info("The results below come from earlier settings. Train again to apply your changes.")
    _results(result)
    _prediction(result)
    _downloads(ctx, result)


def _results(result):
    st.markdown("### 4 · Results")
    st.caption(f"Target: {result['target']} · {result['split']} · {result['train_rows']:,} training rows, "
               f"{result['test_rows']:,} test rows")
    box = {"strong": st.success, "moderate": st.info, "weak": st.warning, "not useful": st.error}
    box[result["quality"]](result["explanation"])
    for text in result["warnings"]:
        st.warning(text)
    st.dataframe(result["table"].style.format({c: "{:,.3f}" for c in result["table"].columns if c != "Model"}),
                 width="stretch", hide_index=True)
    st.caption("The best model is picked by cross-validation on training rows. Test scores are shown for "
               "information and are not used to choose it.")
    left, right = st.columns(2)
    with left:
        if result["task"] == ml.CLASSIFICATION:
            fig = px.imshow(result["confusion"], text_auto=True, color_continuous_scale="Teal",
                            labels={"x": "Predicted", "y": "Actual"}, title=f"Confusion matrix · {result['best']}")
            fig.update_xaxes(type="category")
            fig.update_yaxes(type="category")
        else:
            data = result["test_predictions"]
            fig = px.scatter(data, x="Actual", y="Predicted", title=f"Actual vs predicted · {result['best']}")
            low, high = data.min().min(), data.max().max()
            fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line={"dash": "dash", "color": "#888"})
        st.plotly_chart(fig, width="stretch")
    with right:
        top = result["importance"].head(15).iloc[::-1]
        st.plotly_chart(px.bar(top, x="Importance", y="Feature", orientation="h", error_x="Spread (±)",
                               title="What the model relies on"), width="stretch")
    st.caption("Importance = how much the test score drops when a column is shuffled. It does not show cause and "
               "effect, and correlated columns share the credit.")
    if result["task"] == ml.CLASSIFICATION:
        st.dataframe(result["per_class"].round(3), width="stretch", hide_index=True)


def _prediction(result):
    st.markdown("### 5 · Make a prediction")
    names = [n for n in result["pipelines"] if not n.startswith("Baseline")]
    name = st.selectbox("Model", names, index=names.index(result["best"]))
    if result["quality"] in ("weak", "not useful"):
        st.warning(f"Model quality is {result['quality']}. Treat predictions as unreliable.")
    with st.form("predict_form"):
        values = {}
        columns = st.columns(3)
        for i, (col, info) in enumerate(result["inputs"].items()):
            with columns[i % 3]:
                key = f"in_{result['trained_at']}_{result['target']}_{col}"
                if info["kind"] == "numeric":
                    if info["integer"]:
                        values[col] = st.number_input(col, value=int(round(info["default"])), step=1, key=key)
                    else:
                        values[col] = st.number_input(col, value=info["default"], format="%.4f", key=key)
                elif info["kind"] == "date":
                    values[col] = pd.Timestamp(st.date_input(col, value=info["default"].date(), key=key))
                else:
                    options = info["options"]
                    values[col] = st.selectbox(col, options, key=key,
                                               index=options.index(info["default"]) if options else None)
        submitted = st.form_submit_button("Predict")
    if not submitted:
        return
    out = ml.predict(result, values, name)
    for text in out["warnings"]:
        st.warning(text)
    value = out["prediction"]
    shown = str(value) if result["task"] == ml.CLASSIFICATION else f"{value:,.3f}"
    st.metric(f"Predicted {result['target']}", shown)
    if out["probabilities"] is not None:
        st.dataframe(out["probabilities"], width="stretch", hide_index=True)
        st.caption("Model scores are not calibrated probabilities.")
    else:
        rmse = result["table"].set_index("Model").loc[name, "RMSE"]
        st.caption(f"Typical test error (RMSE) for this model: ±{rmse:,.3f}. This is not a confidence interval.")


def _downloads(ctx, result):
    st.markdown("### 6 · Export")
    stem = Path(ctx.filename).stem
    a, b, c = st.columns(3)
    a.download_button("Trained model (.joblib)", ml.model_bytes(result), f"{stem}_model.joblib",
                      "application/octet-stream")
    b.download_button("Evaluation report (TXT)", ml.evaluation_text(result).encode("utf-8"),
                      f"{stem}_model_report.txt", "text/plain")
    c.download_button("Model comparison (CSV)", csv_safe(result["table"]).to_csv(index=False).encode("utf-8-sig"),
                      f"{stem}_model_comparison.csv", "text/csv")
    st.caption("Use `python predict_with_model.py model.joblib new_rows.csv` to score new data. "
               "A .joblib file can run code when opened: only load files you trust.")
