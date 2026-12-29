"""Small helpers that keep uploaded text from being executed by HTML, Excel or CSV viewers."""
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def clean_text(value):
    return ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value


def excel_safe(df):
    """Copy of df that openpyxl can write (no timezones, control characters or nested objects)."""
    out = df.copy()
    for i in range(out.shape[1]):
        s = out.iloc[:, i]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out.isetitem(i, s.dt.tz_localize(None))
        elif pd.api.types.is_timedelta64_dtype(s):
            out.isetitem(i, s.astype(str))
        elif not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)):
            out.isetitem(i, s.astype(object).map(
                lambda v: clean_text(str(v)) if isinstance(v, (list, dict, set, tuple, str)) else v))
    out.columns = [clean_text(str(c)) for c in out.columns]
    return out


def neutralise_formulas(book):
    """Store every text cell as text, so '=...' in a dataset is never run as a formula."""
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"


def csv_safe(df):
    """For DataPilot-generated report CSVs: prefix text a spreadsheet would treat as a formula."""
    def fix(v):
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "@", "\t", "\r") else v
    out = df.astype(object).map(fix)
    out.columns = [fix(str(c)) for c in out.columns]
    return out
