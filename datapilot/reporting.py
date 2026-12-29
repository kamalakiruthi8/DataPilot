"""Phase 7: build one report structure and render it as PDF, Excel, CSV (zip) or TXT.

A report is a list of blocks: ("title"|"h"|"p", str), ("bullets", [str]),
("table", sheet_name, DataFrame), ("chart", spec, typed_frame).
"""
import io
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from .charts import png_chart
from .safety import clean_text, csv_safe, excel_safe, neutralise_formulas
from .understanding import format_kpi


# ---------------------------------------------------------------- content
def understanding_blocks(u):
    detected = u["detected"]
    confidence = f"{detected['confidence']:.0%} heuristic confidence" if detected["confidence"] else "not enough evidence"
    blocks = [("h", "Dataset understanding"),
              ("p", f"Detected domain: {detected['domain']} ({confidence})."
                    + (f" Domain used (set by user): {u['domain']}." if u["domain"] != detected["domain"] else ""))]
    if detected["evidence"]:
        blocks.append(("bullets", detected["evidence"]))
    blocks.append(("table", "Characteristics", pd.DataFrame(
        {"Characteristic": list(u["characteristics"]), "Value": list(u["characteristics"].values())})))
    blocks.append(("table", "Column_Roles", pd.DataFrame(u["profile"])[["Column", "Role", "Confidence", "Reason"]]))
    if u["kpis"]:
        blocks.append(("table", "KPIs", pd.DataFrame(
            [{"KPI": k["KPI"], "Value": format_kpi(k), "How calculated": k["How calculated"]} for k in u["kpis"]])))
    if u["skipped_kpis"]:
        blocks.append(("table", "KPIs_Not_Calculated", pd.DataFrame(u["skipped_kpis"])))
    if u["charts"]:
        blocks.append(("table", "Suggested_Charts", pd.DataFrame(
            [{"Chart": c["title"], "Why it is useful": c["why"]} for c in u["charts"]])))
    blocks += [("p", "Suggested analyses:"), ("bullets", u["analyses"]),
               ("p", "Limitations and confidence:"), ("bullets", u["limitations"])]
    return blocks


def model_blocks(result):
    if result is None:
        return [("h", "Predictive modelling"),
                ("p", "No model has been trained for this dataset, so there are no predictive results.")]
    blocks = [("h", "Predictive modelling"),
              ("p", f"Target: {result['target']} ({result['task']}). {result['split']} "
                    f"Training rows: {result['train_rows']:,}; test rows: {result['test_rows']:,}. "
                    "Models are trained on the original upload with exact duplicates removed."),
              ("p", result["explanation"]),
              ("table", "Model_Comparison", result["table"].round(4))]
    if result["task"] == "classification":
        confusion = result["confusion"].copy()
        confusion.insert(0, "Actual / Predicted", confusion.index)
        blocks += [("table", "Confusion_Matrix", confusion), ("table", "Per_Class", result["per_class"].round(3))]
    blocks.append(("table", "Feature_Importance", result["importance"].round(4)))
    blocks.append(("bullets", result["warnings"] + [
        "Feature importance and correlation are not evidence of causation.",
        "Scores describe this dataset only; new data may behave differently."]))
    return blocks


def full_report_blocks(filename, data_label, df, findings, recommendations, cleaning_actions, cleaned, original,
                       understanding, model_result):
    numeric = df.select_dtypes("number")
    inventory = pd.DataFrame({"Column": df.columns, "Type": [str(t) for t in df.dtypes],
                              "Missing": [int(df[c].isna().sum()) for c in df.columns],
                              "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns]})
    blocks = [("title", "DataPilot Analytics Report"),
              ("p", f"Source file: {filename}. Data analysed: {data_label}. "
                    f"Generated {datetime.now():%Y-%m-%d %H:%M}."),
              ("h", "Dataset overview"),
              ("p", f"{len(df):,} rows and {df.shape[1]:,} columns."),
              ("table", "Columns", inventory),
              ("h", "Data quality"),
              ("table", "Quality", pd.DataFrame({
                  "Check": ["Missing cells", "Columns with missing data", "Duplicate rows", "Constant columns"],
                  "Count": [int(df.isna().sum().sum()), int(df.isna().any().sum()), int(df.duplicated().sum()),
                            int(sum(df[c].nunique(dropna=True) <= 1 for c in df.columns))]})),
              ("h", "Exploratory findings")]
    if numeric.shape[1]:
        summary = numeric.describe().T.round(3)
        summary.insert(0, "Column", summary.index)
        blocks.append(("table", "Numeric_Summary", summary))
    blocks.append(("bullets", [f"{f['type']}: {f['finding']} {f['suggestion']}" for f in findings]))
    if understanding["charts"]:
        blocks.append(("h", "Visualisations"))
        for spec in understanding["charts"][:6]:
            blocks += [("chart", spec, understanding["typed"]), ("p", spec["why"])]
    blocks += [("h", "Smart recommendations"),
               ("table", "Recommendations", pd.DataFrame(recommendations)[
                   ["Priority", "Area", "Finding", "Recommended action"]]),
               ("h", "Cleaning summary")]
    if cleaned is None:
        blocks.append(("p", "No cleaned copy was created in this session. The original data is unchanged."))
    else:
        blocks += [("p", f"A cleaned copy was created ({len(original):,} → {len(cleaned):,} rows; "
                         f"{int(original.isna().sum().sum()):,} → {int(cleaned.isna().sum().sum()):,} missing cells). "
                         "The original upload is unchanged."),
                   ("bullets", cleaning_actions)]
    return blocks + understanding_blocks(understanding) + model_blocks(model_result)


# ---------------------------------------------------------------- renderers
def to_text(blocks):
    lines = []
    for block in blocks:
        kind = block[0]
        if kind == "title":
            lines += [block[1].upper(), "=" * 64]
        elif kind == "h":
            lines += ["", block[1].upper(), "-" * 64]
        elif kind == "p":
            lines.append(block[1])
        elif kind == "bullets":
            lines += [f"- {item}" for item in block[1]]
        elif kind == "table":
            lines += ["", f"[{block[1].replace('_', ' ')}]", block[2].to_string(index=False), ""]
        elif kind == "chart":
            lines.append(f"Chart: {block[1]['title']} (see the PDF export)")
    return "\n".join(lines)


def to_csv_zip(blocks):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for block in blocks:
            if block[0] == "table":
                archive.writestr(f"{block[1].lower()}.csv", csv_safe(block[2]).to_csv(index=False).encode("utf-8-sig"))
    return buffer.getvalue()


def to_excel(blocks, data=None):
    buffer = io.BytesIO()
    narrative = [{"Section": "", "Text": ""}]
    section = ""
    for block in blocks:
        if block[0] in ("title", "h"):
            section = block[1]
        elif block[0] == "p":
            narrative.append({"Section": section, "Text": block[1]})
        elif block[0] == "bullets":
            narrative += [{"Section": section, "Text": item} for item in block[1]]
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        excel_safe(pd.DataFrame(narrative[1:])).to_excel(writer, index=False, sheet_name="Report")
        for block in blocks:
            if block[0] == "table":
                excel_safe(block[2]).to_excel(writer, index=False, sheet_name=block[1][:31])
        if data is not None:
            excel_safe(data.iloc[:100000, :16000]).to_excel(writer, index=False, sheet_name="Data")
        neutralise_formulas(writer.book)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column in sheet.iter_cols(max_row=50):
                width = max((len(str(c.value)) for c in column if c.value is not None), default=8)
                sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 70)
    return buffer.getvalue()


def _fonts():
    """DejaVu ships with matplotlib and covers far more characters than the PDF built-ins."""
    import matplotlib
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu", str(folder / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(folder / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                                      italic="DejaVu", boldItalic="DejaVu-Bold")


def to_pdf(blocks, max_rows=40, max_cols=9):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    _fonts()
    base = getSampleStyleSheet()
    teal = colors.HexColor("#147d78")
    body = ParagraphStyle("b", parent=base["BodyText"], fontName="DejaVu", fontSize=9, leading=12.5)
    cell = ParagraphStyle("c", parent=body, fontSize=7, leading=9, splitLongWords=True)
    head = ParagraphStyle("th", parent=cell, fontName="DejaVu-Bold", textColor=colors.white)
    title = ParagraphStyle("t", parent=base["Title"], fontName="DejaVu-Bold", textColor=teal)
    heading = ParagraphStyle("h", parent=base["Heading2"], fontName="DejaVu-Bold", textColor=teal)

    def para(text, style):
        text = clean_text(str(text))
        if len(text) > 600:
            text = text[:600] + "…"
        return Paragraph(escape(text).replace("\n", "<br/>"), style)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm, title="DataPilot report")
    story = []
    for block in blocks:
        kind = block[0]
        if kind == "title":
            story.append(para(block[1], title))
        elif kind == "h":
            story.append(para(block[1], heading))
        elif kind == "p":
            story += [para(block[1], body), Spacer(1, 4)]
        elif kind == "bullets":
            story += [Paragraph(escape(clean_text(str(i))), body, bulletText="•") for i in block[1]]
            story.append(Spacer(1, 6))
        elif kind == "table":
            frame = block[2]
            if frame.empty:
                continue
            shown = frame.iloc[:max_rows, :max_cols]
            rows = [[para(c, head) for c in shown.columns]]
            rows += [[para("" if pd.api.types.is_scalar(v) and pd.isna(v) else v, cell) for v in row]
                     for row in shown.astype(object).itertuples(index=False)]
            lengths = [min(max([len(str(c))] + [len(str(v)) for v in shown.iloc[:, i].astype(str)]), 60) + 10
                       for i, c in enumerate(shown.columns)]
            widths = [doc.width * n / sum(lengths) for n in lengths]
            table = Table(rows, colWidths=widths, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), teal), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#cfdedb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f7f6")])]))
            story.append(table)
            if len(frame) > max_rows or frame.shape[1] > max_cols:
                story.append(para(f"Showing {len(shown)} of {len(frame)} rows and {shown.shape[1]} of "
                                  f"{frame.shape[1]} columns. The Excel export has the full table.", cell))
            story.append(Spacer(1, 8))
        elif kind == "chart":
            try:
                image = Image(io.BytesIO(png_chart(block[2], block[1])), width=doc.width,
                              height=doc.width * 3.6 / 7)
                story.append(KeepTogether([image]))
            except Exception as exc:  # a single bad chart must not lose the report
                story.append(para(f"Chart '{block[1]['title']}' could not be drawn: {exc}", body))
    doc.build(story)
    return buffer.getvalue()
