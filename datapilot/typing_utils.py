"""Recognise dates and numbers that arrived as text. The uploaded frame is never modified."""
import re
import warnings

import numpy as np
import pandas as pd

_DATE_RE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}([-/.]\d{1,2})?([ T]\d{1,2}:\d{2}.*)?"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}([ T]\d{1,2}:\d{2}.*)?"
    r"|\d{1,2}[- ][A-Za-z]{3,9}[- ,]+\d{2,4}"
    r"|[A-Za-z]{3,9}[- ]\d{1,2},?[- ]\d{2,4})\s*$"
)
_NUM_RE = re.compile(r"^\s*-?\s*[$€£₹]?\s*-?(\d{1,3}(,\d{2,3})+|\d+)(\.\d+)?\s*%?\s*$")
_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "?", "missing"}


def _parse_dates(text):
    """Parse a column of date strings; day-first only when the values require it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = text.str.extract(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}")
        first = pd.to_numeric(parts[0], errors="coerce")
        second = pd.to_numeric(parts[1], errors="coerce")
        dayfirst = bool((first > 12).any() and not (second > 12).any())
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
    return parsed.dt.tz_localize(None)


def prepare_frame(df):
    """Return (typed_copy, notes). notes maps column -> explanation of any conversion."""
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    notes = {}
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            values = pd.to_numeric(s, errors="coerce").astype("float64")
            if np.isinf(values).any():
                out[col] = values.replace([np.inf, -np.inf], np.nan)
                notes[col] = "Infinite values are treated as missing."
            continue
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        cleaned = [None if pd.isna(v) or str(v).strip().lower() in _MISSING_TOKENS else str(v).strip()
                   for v in s.to_numpy(dtype=object)]
        text = pd.Series(cleaned, index=s.index, dtype=object)
        present = text.dropna()
        if present.empty:
            out[col] = text
            continue
        sample = present.head(500)
        if sample.map(lambda v: bool(_DATE_RE.match(v))).mean() >= 0.9:
            parsed = _parse_dates(text.astype("string"))
            if parsed.notna().sum() >= 0.9 * len(present):
                out[col] = parsed
                notes[col] = "Text recognised as dates."
                continue
        # Leading zeros mean a code (postcode, ID), not a quantity.
        if (sample.map(lambda v: bool(_NUM_RE.match(v))).mean() >= 0.95
                and not sample.str.match(r"^0\d").any()):
            stripped = text.astype("string").str.replace(r"[$€£₹,%\s]", "", regex=True)
            parsed = pd.to_numeric(stripped, errors="coerce")
            if parsed.notna().sum() >= 0.95 * len(present):
                out[col] = parsed.astype("float64")
                notes[col] = "Numeric-looking text (currency, commas or %) read as numbers."
                continue
        out[col] = text
    return out, notes
