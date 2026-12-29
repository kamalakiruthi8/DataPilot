"""Phase 1-4 analysis logic (moved unchanged from the original app.py).

The only edits are documented in README.md under "Changes to Phase 1-4".
"""
import io
from datetime import datetime
from pathlib import Path

import pandas as pd

from .safety import excel_safe, neutralise_formulas


def load_file(file_bytes: bytes, filename: str, sheet_name=None):
    suffix = Path(filename).suffix.lower()
    buffer = io.BytesIO(file_bytes)
    if suffix == ".csv":
        encoding = "utf-8"
        try:
            frame = pd.read_csv(buffer)
        except UnicodeDecodeError:
            encoding = "latin-1"
            buffer.seek(0)
            frame = pd.read_csv(buffer, encoding=encoding)
        # a single column whose header holds ';' or tabs means the delimiter was not a comma
        for separator in (";", "\t"):
            if frame.shape[1] == 1 and separator in str(frame.columns[0]):
                buffer.seek(0)
                return pd.read_csv(buffer, encoding=encoding, sep=separator)
        return frame
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(buffer, sheet_name=sheet_name)
    raise ValueError("Please upload a CSV or Excel file.")


def classify_columns(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    dates = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    return numeric, categorical, dates


def generate_insights(df, numeric_cols, categorical_cols):
    findings = []
    rows, cols = df.shape
    missing_total = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    findings.append({
        "type": "Dataset profile",
        "finding": f"The dataset contains {rows:,} rows and {cols:,} columns.",
        "why": "This establishes the size of the dataset being explored.",
        "suggestion": "Confirm that it covers the intended population and time period."
    })
    if missing_total:
        missing_by_col = df.isna().sum().sort_values(ascending=False)
        worst_col, worst_count = str(missing_by_col.index[0]), int(missing_by_col.iloc[0])
        pct = missing_total / max(rows * cols, 1) * 100
        findings.append({
            "type": "Data completeness",
            "finding": f"There are {missing_total:,} missing cells ({pct:.1f}% of all cells). '{worst_col}' has the most ({worst_count:,}).",
            "why": "Missing data can reduce the records available for analysis and may introduce bias.",
            "suggestion": "Investigate why values are missing before selecting an imputation or exclusion method."
        })
    else:
        findings.append({
            "type": "Data completeness",
            "finding": "No missing cells were detected.",
            "why": "Completeness does not guarantee that values are valid or accurate.",
            "suggestion": "Review ranges, labels and business rules."
        })
    findings.append({
        "type": "Duplicate records",
        "finding": f"{duplicate_count:,} fully duplicated row(s) were detected." if duplicate_count else "No fully duplicated rows were detected.",
        "why": "Repeated rows may inflate counts; this check compares entire rows, not repeated IDs with changed values.",
        "suggestion": "Check unique identifiers and source-system rules before removing records."
    })
    outlier_rows = []
    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(values) < 8 or values.nunique() < 2:
            continue
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        if count:
            outlier_rows.append((str(col), count, count / len(values) * 100))
    if outlier_rows:
        outlier_rows.sort(key=lambda x: x[1], reverse=True)
        col, count, pct = outlier_rows[0]
        findings.append({
            "type": "Potential outliers",
            "finding": f"'{col}' has {count:,} potential outlier(s) using the 1.5×IQR screening rule ({pct:.1f}% of non-missing values).",
            "why": "Unusual values may be genuine rare cases, data-entry errors or results of a different process.",
            "suggestion": "Inspect flagged records and use domain knowledge before changing them."
        })
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(numeric_cols):
            for b in numeric_cols[i+1:]:
                val = corr.loc[a, b]
                if pd.notna(val):
                    pairs.append((str(a), str(b), float(val)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        if pairs:
            a, b, val = pairs[0]
            findings.append({
                "type": "Numeric relationship",
                "finding": f"The strongest numeric correlation is between '{a}' and '{b}' ({val:.2f}).",
                "why": "These two numeric columns show the strongest linear association among the pairs screened.",
                "suggestion": "Inspect a scatter plot and possible confounding factors. Correlation does not establish causation."
            })
    if categorical_cols:
        concentrated = None
        for col in categorical_cols:
            counts = df[col].astype("string").fillna("(Missing)").value_counts()
            if len(counts) >= 2:
                pct = counts.iloc[0] / max(counts.sum(), 1) * 100
                if pct >= 70:
                    concentrated = (str(col), str(counts.index[0]), pct)
                    break
        if concentrated:
            col, label, pct = concentrated
            findings.append({
                "type": "Category concentration",
                "finding": f"'{col}' is concentrated in '{label}' ({pct:.1f}% of records).",
                "why": "A dominant category can make comparisons with smaller groups less reliable.",
                "suggestion": "Check whether the distribution is expected and whether smaller groups have enough records."
            })
    if not numeric_cols:
        findings.append({
            "type": "Analysis limitation",
            "finding": "No numeric columns were detected.",
            "why": "Numeric summaries, correlations and IQR screening are unavailable.",
            "suggestion": "Review column types and convert numeric-looking text only when appropriate."
        })
    return findings



def generate_smart_recommendations(df, numeric_cols, categorical_cols, target_col=None):
    """Create transparent, evidence-linked recommendations from the uploaded data."""
    items = []
    rows, cols = df.shape

    def add(priority, area, finding, why, action, evidence):
        items.append({
            "Priority": priority,
            "Area": area,
            "Finding": finding,
            "Why it matters": why,
            "Recommended action": action,
            "Evidence": evidence,
        })

    if rows < 100:
        add("High", "Sample size",
            f"The dataset contains only {rows:,} rows.",
            "Small datasets can produce unstable summaries and unreliable model evaluation.",
            "Collect more representative observations where possible; use a cautious validation strategy and report sample size.",
            f"{rows:,} rows")
    elif rows < 500:
        add("Medium", "Sample size",
            f"The dataset contains {rows:,} rows.",
            "This may be sufficient for exploration, but complex models and small subgroup comparisons can be unstable.",
            "Keep models simple and inspect subgroup counts before drawing conclusions.",
            f"{rows:,} rows")

    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_cols = missing_pct[missing_pct > 0]
    if len(missing_cols):
        for col, pct in missing_cols.head(5).items():
            priority = "High" if pct >= 20 else ("Medium" if pct >= 5 else "Low")
            add(priority, "Missing data",
                f"'{col}' has {pct:.1f}% missing values ({int(df[col].isna().sum()):,} rows).",
                "Missingness can reduce usable records and may be systematic rather than random.",
                "Check why the values are missing; compare missingness across relevant groups before choosing an imputation or exclusion method.",
                f"{pct:.1f}% missing")

    duplicates = int(df.duplicated().sum())
    if duplicates:
        add("High" if duplicates / max(rows, 1) >= .02 else "Medium", "Duplicate records",
            f"{duplicates:,} fully duplicated rows were detected.",
            "Duplicates can inflate counts and distort summary statistics.",
            "Check the source and business key, then decide whether exact duplicates should be removed. Do not remove records automatically.",
            f"{duplicates:,} duplicate rows")

    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        add("Medium", "Low-information columns",
            f"{len(constant_cols)} column(s) contain one or fewer distinct non-missing values: {', '.join(constant_cols[:6])}.",
            "Constant columns do not help distinguish records in most analyses.",
            "Confirm whether these fields are intentionally fixed; consider excluding them from modelling only after review.",
            ", ".join(constant_cols[:10]))

    identifier_like = []
    for col in df.columns:
        nunique = int(df[col].nunique(dropna=True))
        name = str(col).lower()
        if rows and nunique / rows >= .95 and ("id" in name or "key" in name or "email" in name):
            identifier_like.append(str(col))
    if identifier_like:
        add("Medium", "Identifier-like fields",
            f"Potential identifier column(s) detected: {', '.join(identifier_like[:8])}.",
            "Unique identifiers can cause leakage or meaningless patterns if treated as ordinary predictors.",
            "Keep identifiers for record tracking, but review whether they should be excluded from feature inputs.",
            ", ".join(identifier_like[:10]))

    for col in numeric_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(values) < 8 or values.nunique() < 2:
            continue
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        if iqr > 0:
            count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            pct = count / len(values) * 100
            if pct >= 5:
                add("Medium", "Potential outliers",
                    f"'{col}' has {count:,} IQR-flagged values ({pct:.1f}% of non-missing observations).",
                    "Extreme values can influence means, correlations and some model types, but may be valid observations.",
                    "Inspect the flagged rows and compare them with domain rules; do not cap or delete them without justification.",
                    f"{count:,} flagged values ({pct:.1f}%)")

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        pairs = []
        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1:]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value) and abs(float(value)) >= .90:
                    pairs.append((str(col_a), str(col_b), float(value)))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for col_a, col_b, value in pairs[:5]:
            add("Medium", "Highly correlated features",
                f"'{col_a}' and '{col_b}' have a correlation of {value:.2f}.",
                "Very similar numeric features can make some models harder to interpret and may represent overlapping information.",
                "Check whether the variables measure the same concept. Consider feature selection only after checking domain meaning and model requirements.",
                f"Pearson correlation: {value:.2f}")

    if target_col and target_col in df.columns:
        target = df[target_col]
        distinct = int(target.nunique(dropna=True))
        treat_as_categorical = (not pd.api.types.is_numeric_dtype(target)) or distinct <= 15
        if treat_as_categorical:
            counts = target.astype("string").fillna("(Missing)").value_counts()
            if len(counts) >= 2:
                smallest = max(int(counts[counts > 0].min()), 1)
                largest = int(counts.max())
                ratio = largest / smallest
                if ratio >= 3:
                    add("High" if ratio >= 10 else "Medium", "Target balance",
                        f"The selected target '{target_col}' is imbalanced; the largest class is {ratio:.1f}× the smallest class.",
                        "A model can appear accurate by favouring the majority class while performing poorly on smaller groups.",
                        "Use stratified train/test splits where appropriate and evaluate per-class precision, recall, F1 and a confusion matrix; do not rely on accuracy alone.",
                        f"Largest class: {largest:,}; smallest class: {smallest:,}")
        else:
            target_values = pd.to_numeric(target, errors="coerce")
            if len(numeric_cols) > 1:
                associations = df[numeric_cols].corr(numeric_only=True)[target_col].drop(labels=[target_col], errors="ignore").dropna()
                if len(associations):
                    feature = str(associations.abs().idxmax())
                    value = float(associations[feature])
                    add("Low", "Target association",
                        f"'{feature}' has the strongest linear association with '{target_col}' among numeric columns (r = {value:.2f}).",
                        "This is a descriptive association, not evidence that the feature causes or reliably predicts the target.",
                        "Visualise the relationship, inspect outliers and validate any predictive value on held-out data.",
                        f"Pearson correlation: {value:.2f}")

    if not items:
        add("Low", "Baseline review",
            "No major issues were flagged by the current automated checks.",
            "Automated checks cover common structural patterns but cannot verify business meaning or source-system accuracy.",
            "Review column definitions, collection methods and domain-specific validation rules before modelling or reporting.",
            "No threshold-based flags")

    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    items.sort(key=lambda x: (priority_order.get(x["Priority"], 3), x["Area"]))
    return items


def make_smart_action_plan(filename, df, recommendations, target_col=None):
    lines = [
        "DATAPILOT — PHASE 4 SMART RECOMMENDATIONS",
        "=" * 58,
        f"Source file: {filename}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Dataset size: {len(df):,} rows × {df.shape[1]:,} columns",
        f"Selected target: {target_col or 'Not selected'}",
        "",
        "RECOMMENDED ACTIONS",
        "-" * 58,
    ]
    for i, item in enumerate(recommendations, 1):
        lines += [
            f"{i}. [{item['Priority']}] {item['Area']}",
            f"Finding: {item['Finding']}",
            f"Why it matters: {item['Why it matters']}",
            f"Recommended action: {item['Recommended action']}",
            f"Evidence: {item['Evidence']}",
            "",
        ]
    lines += [
        "LIMITATIONS",
        "-" * 58,
        "Recommendations are generated using transparent statistical rules and thresholds.",
        "They are prompts for human review, not proof of errors, causal explanations or model predictions.",
        "Confirm findings with domain knowledge before changing data or making decisions.",
    ]
    return "\n".join(lines)

def build_cleaned_data(df, drop_duplicates, numeric_cols, categorical_cols,
                       numeric_strategy, categorical_strategy, fill_numeric,
                       fill_categorical, cap_outliers, cap_columns):
    cleaned = df.copy()
    actions = []

    if drop_duplicates:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates().copy()
        removed = before - len(cleaned)
        actions.append(f"Removed {removed:,} fully duplicated row(s)." if removed else "No duplicate rows needed removal.")

    for col in fill_numeric:
        if col not in cleaned.columns:
            continue
        series = pd.to_numeric(cleaned[col], errors="coerce")
        if numeric_strategy == "Median":
            fill_value = series.median()
        elif numeric_strategy == "Mean":
            fill_value = series.mean()
        elif numeric_strategy == "Zero":
            fill_value = 0
        else:
            continue
        if pd.notna(fill_value):
            count = int(series.isna().sum())
            cleaned[col] = series.fillna(fill_value)
            actions.append(f"Filled {count:,} missing value(s) in '{col}' with the {numeric_strategy.lower()} ({fill_value:g}).")

    for col in fill_categorical:
        if col not in cleaned.columns:
            continue
        series = cleaned[col]
        if categorical_strategy == "Most frequent value":
            modes = series.mode(dropna=True)
            if modes.empty:
                continue
            fill_value = modes.iloc[0]
        else:
            fill_value = "Unknown"
        count = int(series.isna().sum())
        cleaned[col] = series.fillna(fill_value)
        actions.append(f"Filled {count:,} missing value(s) in '{col}' with {fill_value!r}.")

    if cap_outliers:
        for col in cap_columns:
            if col not in cleaned.columns:
                continue
            values = pd.to_numeric(cleaned[col], errors="coerce")
            valid = values.dropna()
            if len(valid) < 8:
                continue
            q1, q3 = valid.quantile([.25, .75])
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            changed = int(((values < lower) | (values > upper)).sum())
            cleaned[col] = values.clip(lower, upper)
            actions.append(f"Capped {changed:,} potential outlier value(s) in '{col}' at the IQR boundaries ({lower:.3g}, {upper:.3g}).")
    if not actions:
        actions.append("No cleaning transformations selected. The output remains unchanged.")
    return cleaned, actions


def detailed_report(df, filename, findings):
    numeric, categorical, dates = classify_columns(df)
    lines = [
        "DATAPILOT — DETAILED EXPLORATORY DATA ANALYSIS REPORT",
        "=" * 62,
        f"Source file: {filename}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Rows: {len(df):,}",
        f"Columns: {df.shape[1]:,}",
        f"Numeric columns: {len(numeric)}",
        f"Categorical / boolean columns: {len(categorical)}",
        f"Date columns: {len(dates)}",
        f"Missing cells: {int(df.isna().sum().sum()):,}",
        f"Duplicate rows: {int(df.duplicated().sum()):,}",
        "",
        "COLUMN INVENTORY",
        "-" * 62,
    ]
    for col in df.columns:
        lines.append(f"{col} | dtype={df[col].dtype} | missing={int(df[col].isna().sum())} | unique={int(df[col].nunique(dropna=True))}")
    lines += ["", "NUMERIC SUMMARY", "-" * 62]
    if numeric:
        lines.append(df[numeric].describe().round(3).to_string())
    else:
        lines.append("No numeric columns.")
    lines += ["", "CATEGORICAL SUMMARY", "-" * 62]
    if categorical:
        for col in categorical:
            lines.append(f"\n{col}\n{df[col].astype('string').fillna('(Missing)').value_counts().head(15).to_string()}")
    else:
        lines.append("No categorical columns.")
    lines += ["", "AUTOMATED OBSERVATIONS", "-" * 62]
    for i, item in enumerate(findings, 1):
        lines += [f"{i}. {item['type']}", item["finding"], f"Why it matters: {item['why']}", f"Suggested next step: {item['suggestion']}", ""]
    if len(numeric) >= 2:
        lines += ["CORRELATION MATRIX", "-" * 62, df[numeric].corr(numeric_only=True).round(3).to_string(), ""]
    lines += [
        "LIMITATIONS",
        "-" * 62,
        "DataPilot produces descriptive and rule-based observations. It does not prove causation or predict outcomes.",
        "IQR outliers are review flags, not proof of errors. Cleaning choices should be justified by domain knowledge.",
        "Review the output before using it for business, academic or operational decisions."
    ]
    return "\n".join(lines)


def excel_bytes(cleaned_df, original_df, actions):
    cleaned_df, original_df = excel_safe(cleaned_df), excel_safe(original_df)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        cleaned_df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
        original_df.head(1000).to_excel(writer, index=False, sheet_name="Original_Preview")
        pd.DataFrame({"Cleaning action": actions}).to_excel(writer, index=False, sheet_name="Cleaning_Log")
        neutralise_formulas(writer.book)
    output.seek(0)
    return output.getvalue()
