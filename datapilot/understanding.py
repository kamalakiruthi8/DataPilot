"""Phase 5: rule-based dataset understanding (domain, column roles, KPIs, analyses).

Everything here is a transparent heuristic. Column *names* are treated as hints and
combined with data types and values, so no fixed column name is required.
"""
import math
import re

import numpy as np
import pandas as pd

from .typing_utils import prepare_frame

UNKNOWN = "General / Unknown"

# token or two-token phrase -> weight. 3 = very specific, 1 = weak hint.
DOMAIN_KEYWORDS = {
    "Sales and Retail": {
        "sales": 3, "revenue": 2, "store": 2, "product": 1.5, "sku": 3, "unit price": 2.5, "quantity": 1.5,
        "qty": 1.5, "discount": 1.5, "retail": 3, "invoice": 1.5, "category": .5, "profit": 1.5,
        "customer": .5, "salesperson": 3, "sold": 2},
    "Finance": {
        "loan": 3, "credit": 2, "debit": 2, "balance": 2, "interest": 2, "transaction": 1.5, "account": 1.5,
        "expense": 2, "income": 1.5, "investment": 2.5, "asset": 2, "liability": 3, "stock": 1, "portfolio": 3,
        "close": 1, "volume": 1, "dividend": 3, "credit score": 3, "emi": 2.5, "budget": 1, "bank": 2,
        "fraud": 2, "default": 1.5},
    "Education": {
        "student": 3, "exam": 3, "grade": 2, "gpa": 3, "cgpa": 3, "attendance": 1.5, "course": 2,
        "semester": 3, "school": 2.5, "teacher": 2.5, "marks": 2.5, "assignment": 2.5, "study": 2,
        "class": 1, "enrollment": 2, "pass": 1, "library": 1.5, "tuition": 2},
    "Healthcare": {
        "patient": 3, "diagnosis": 3, "disease": 3, "hospital": 2.5, "admission": 1.5, "discharge": 2.5,
        "blood": 2.5, "bmi": 2.5, "glucose": 3, "cholesterol": 3, "heart rate": 2.5, "treatment": 2,
        "medication": 3, "doctor": 2.5, "symptom": 3, "insulin": 3, "readmission": 3, "length of stay": 3,
        "smoker": 1.5, "systolic": 3, "diastolic": 3},
    "Marketing": {
        "campaign": 3, "impressions": 3, "clicks": 3, "ctr": 3, "conversion": 2, "conversions": 2.5,
        "ad": 2, "spend": 1.5, "leads": 2.5, "channel": 1.5, "engagement": 2, "reach": 2, "cpc": 3,
        "roas": 3, "bounce": 2, "audience": 2.5, "open rate": 2.5},
    "Human Resources": {
        "employee": 3, "attrition": 3, "salary": 2, "hire": 2.5, "hiring": 2.5, "job": 1.5, "department": 1,
        "tenure": 2, "performance rating": 2.5, "manager": 1.5, "overtime": 2.5, "years at": 2.5,
        "promotion": 2, "leave": 1, "resignation": 3, "recruitment": 3, "designation": 2.5},
    "E-commerce": {
        "cart": 3, "shipping": 2, "order": 1.5, "order status": 2.5, "delivery": 2, "payment method": 2,
        "checkout": 3, "session": 1.5, "review": 1.5, "rating": .5, "seller": 2.5, "coupon": 2.5,
        "return": 1, "returned": 1.5, "wishlist": 3, "browsing": 2.5, "customer": .5, "shipped": 2},
}

# value hints: (domain, weight, set of lower-case values, minimum number that must appear)
VALUE_HINTS = [
    ("E-commerce", 2, {"delivered", "shipped", "returned", "cancelled", "pending", "processing"}, 3),
    ("E-commerce", 1.5, {"cod", "cash on delivery", "upi", "paypal", "net banking", "wallet"}, 2),
    ("Marketing", 2, {"email", "social media", "social", "search", "display", "paid search", "seo", "referral"}, 3),
    ("Education", 1.5, {"pass", "fail"}, 2),
    ("Sales and Retail", 1.5, {"electronics", "clothing", "grocery", "furniture", "office supplies", "toys"}, 3),
    ("Finance", 2, {"credit", "debit", "withdrawal", "deposit", "transfer"}, 2),
    ("Healthcare", 2, {"diabetes", "hypertension", "asthma", "cancer", "emergency", "outpatient", "inpatient"}, 2),
]

_GEO_TOKENS = {"country", "state", "city", "region", "province", "county", "district", "zip",
               "zipcode", "postal", "postcode", "pincode", "latitude", "longitude", "lat", "lon", "lng"}
_COUNTRIES = {"india", "usa", "united states", "uk", "united kingdom", "china", "japan", "germany", "france",
              "canada", "australia", "brazil", "italy", "spain", "mexico", "singapore", "uae", "russia"}
_ID_TOKENS = {"id", "uuid", "guid", "key", "code", "number", "no", "email", "phone", "mobile", "sku",
              "serial", "index", "roll", "name"}
_COUNT_TOKENS = {"quantity", "qty", "units", "price", "amount", "cost", "count", "visits", "clicks", "orders"}
_STRONG_ID = {"id", "uuid", "guid"}
_OUTCOME_TOKENS = {"target", "label", "outcome", "churn", "churned", "attrition", "default", "fraud", "result",
                   "status", "pass", "passed", "converted", "returned", "survived", "diagnosis", "band", "grade",
                   "final", "price", "sales", "revenue", "profit", "score", "salary", "charges", "class",
                   "readmitted", "response", "purchased"}
_RATE_TOKENS = {"percent", "pct", "percentage", "rate", "ratio", "score", "age", "price", "rating", "gpa",
                "cgpa", "bmi", "avg", "average", "mean", "temperature", "margin", "year", "month", "tenure",
                "latitude", "longitude", "lat", "lon", "pressure", "level", "per", "balance", "experience"}
_KPI_TOKENS = {"revenue", "sales", "profit", "cost", "amount", "spend", "income", "expense", "quantity", "qty",
               "clicks", "impressions", "conversions", "salary", "score", "rating", "attendance", "charges",
               "balance", "total", "price", "orders", "units"}


def tokens(name):
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def _phrases(name):
    toks = tokens(name)
    out = set(toks)
    out |= {t[:-1] for t in toks if len(t) > 3 and t.endswith("s")}
    out |= {" ".join(toks[i:i + n]) for n in (2, 3) for i in range(len(toks) - n + 1)}
    return out


def is_additive(name):
    """Whether summing a numeric column is meaningful (rates, ages and scores are not)."""
    return not (set(tokens(name)) & _RATE_TOKENS) and "%" not in str(name)


# ---------------------------------------------------------------- column roles
def classify_column(name, s, rows):
    toks = set(tokens(name))
    present = s.dropna()
    n, unique = len(present), int(present.nunique())
    ratio = unique / n if n else 0
    missing = 1 - n / rows if rows else 0
    info = {"Column": name, "Role": "Categorical variable", "Reason": "", "Confidence": "Medium",
            "Data type": str(s.dtype), "Missing %": round(missing * 100, 1), "Unique": unique,
            "Geographic": False, "Target candidate": False, "Potential KPI": False}

    def done(role, reason, confidence="High"):
        info.update({"Role": role, "Reason": reason, "Confidence": confidence})
        return info

    if unique <= 1:
        return done("Constant / empty", "Has at most one distinct non-missing value, so it cannot explain differences.")
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    integral = is_num and bool(np.all(np.mod(present.to_numpy(dtype=float), 1) == 0))

    if pd.api.types.is_datetime64_any_dtype(s):
        return done("Date / Time", "Values are dates or timestamps.")
    if integral and toks & {"year", "yr"} and present.between(1900, 2100).all():
        return done("Date / Time", "Whole numbers in the 1900-2100 range with 'year' in the name.")

    geo_name = bool(toks & _GEO_TOKENS)
    geo_value = (not is_num) and present.astype(str).str.lower().head(300).isin(_COUNTRIES).mean() >= .8
    if geo_name or geo_value:
        info["Geographic"] = True
        return done("Geographic field", "Column name refers to a location." if geo_name
                    else "Most values are recognised country names.", "Medium")

    if toks & _STRONG_ID and unique > 2 and (not is_num or integral):
        return done("Identifier", "Name contains an ID marker and values are codes or whole numbers.")
    if toks & _ID_TOKENS and ratio >= .9 and unique > 10 and (not is_num or integral):
        return done("Identifier", f"Name suggests a key or label and {ratio:.0%} of values are unique.")
    if integral and unique == n and n > 20:
        step = np.diff(np.sort(present.to_numpy(dtype=float)))
        if np.all(step == 1) and present.is_monotonic_increasing:
            return done("Identifier", "Unique consecutive whole numbers in row order, which looks like a row index.")
    if not is_num and ratio >= .95 and unique > 20:
        text = present.astype(str).head(300)
        if text.str.contains(r"\d").mean() > .9 and text.str.contains(r"\s").mean() < .1:
            return done("Identifier", "Almost every value is a unique code-like string.")
        return done("Free text / label", "Almost every value is different text, so it is not a usable category.")

    if is_num:
        if unique == 2:
            return done("Categorical variable", "Numeric column with only two values (a flag).")
        if integral and unique <= 10 and not toks & _COUNT_TOKENS:
            return done("Categorical variable",
                        f"Only {unique} distinct whole numbers, which usually encodes levels or groups.", "Medium")
        return done("Numerical measure", f"Numeric with {unique:,} distinct values.")
    if unique > 50 and ratio > .5:
        return done("Free text / label", "Too many distinct text values to treat as categories.", "Medium")
    return done("Categorical variable", f"Text / boolean values with {unique:,} distinct groups.")


def profile_columns(typed, notes):
    rows = len(typed)
    out = []
    for i, col in enumerate(typed.columns):
        s = typed[col]
        info = classify_column(col, s, rows)
        if col in notes:
            info["Reason"] += " " + notes[col]
        toks = set(tokens(col))
        usable = info["Role"] in ("Numerical measure", "Categorical variable") and info["Missing %"] <= 40
        why = []
        if usable and toks & _OUTCOME_TOKENS:
            why.append("name sounds like an outcome")
        if usable and i == len(typed.columns) - 1:
            why.append("it is the last column, a common place for outcomes")
        if why:
            info["Target candidate"] = True
            info["Reason"] += " Possible prediction target because " + " and ".join(why) + "."
        if info["Role"] == "Numerical measure" and toks & _KPI_TOKENS:
            info["Potential KPI"] = True
            info["Reason"] += " Name suggests a business metric."
        out.append(info)
    return out


# ---------------------------------------------------------------- domain
def detect_domain(typed, profile=None):
    scores = {d: 0.0 for d in DOMAIN_KEYWORDS}
    evidence = {d: [] for d in DOMAIN_KEYWORDS}
    hits = {d: set() for d in DOMAIN_KEYWORDS}
    for col in typed.columns:
        found = _phrases(col)
        for domain, words in DOMAIN_KEYWORDS.items():
            matched = [w for w in words if w in found]
            if matched:
                best = max(matched, key=words.get)
                # repeating the same word across columns adds little
                weight = words[best] * (1 if best not in hits[domain] else .25)
                hits[domain].add(best)
                scores[domain] += weight
                evidence[domain].append(f"column '{col}' matches '{best}'")
        s = typed[col].dropna()
        if len(s) and not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            values = {str(v).strip().lower() for v in s.head(2000).unique()}
            if len(values) <= 60:
                for domain, weight, vocab, need in VALUE_HINTS:
                    if len(values & vocab) >= need:
                        scores[domain] += weight
                        evidence[domain].append(f"values in '{col}' include {', '.join(sorted(values & vocab)[:4])}")
    # statistical shape: a date plus several measures is typical of transactional data (weak hint only)
    has_date = any(pd.api.types.is_datetime64_any_dtype(typed[c]) for c in typed.columns)
    if has_date and len(typed.select_dtypes("number").columns) >= 2:
        for domain in ("Sales and Retail", "Finance", "E-commerce", "Marketing"):
            if scores[domain] > 0:
                scores[domain] += .5
                evidence[domain].append("dated records with several numeric measures")

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (top, top_score), (second, second_score) = ranked[0], ranked[1]
    enough = top_score >= 3 and len(evidence[top]) >= 2
    if enough:
        strength = 1 - math.exp(-top_score / 4)
        share = top_score / (top_score + second_score)
        confidence = min(.95, strength * (.4 + .6 * share))
        enough = confidence >= .35
    if not enough:
        return {"domain": UNKNOWN, "confidence": 0.0, "evidence": evidence[top][:4],
                "alternatives": [(d, s) for d, s in ranked[:3] if s > 0]}
    return {"domain": top, "confidence": round(confidence, 2), "evidence": evidence[top][:8],
            "alternatives": [(d, s) for d, s in ranked[1:4] if s > 0]}


DOMAINS = list(DOMAIN_KEYWORDS) + [UNKNOWN]


# ---------------------------------------------------------------- KPIs
def _find(typed, profile, patterns, roles=("Numerical measure",), exclude=()):
    """First column whose name matches a pattern (in pattern priority order)."""
    for pattern in patterns:
        for p in profile:
            if p["Role"] not in roles:
                continue
            found = _phrases(p["Column"])
            if pattern in found and not (set(exclude) & found):
                return p["Column"]
    return None


def _positive_rate(s):
    """Share of 'yes' values for a recognisably binary column, else None."""
    values = s.dropna()
    if values.nunique() != 2:
        return None
    text = values.map(lambda v: str(v).strip().lower().removesuffix(".0"))
    positive = {"1", "yes", "y", "true", "churned", "left", "returned", "pass", "passed", "converted",
                "defaulted", "readmitted", "fraud"}
    negative = {"0", "no", "n", "false", "stayed", "active", "kept", "fail", "failed", "not returned",
                "retained", "not converted", "paid", "not readmitted", "legit", "genuine"}
    labels = set(text.unique())
    if len(labels & positive) == 1 and len(labels & negative) == 1:
        return float(text.isin(positive).mean())
    return None


def discover_kpis(typed, profile, domain):
    """Return (kpis, skipped). A KPI is only produced when its required columns exist."""
    kpis, skipped, used = [], [], set()

    def add(name, value, how, cols, fmt="number"):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            skipped.append({"KPI": name, "Reason": "The required values are empty or would divide by zero."})
            return
        kpis.append({"KPI": name, "Value": float(value), "Format": fmt, "How calculated": how,
                     "Columns": ", ".join(cols)})
        used.update(cols)

    def skip(name, need):
        skipped.append({"KPI": name, "Reason": f"Not calculated: needs {need}."})

    def total(name, patterns, label=None, exclude=("unit", "per", "rate", "price")):
        col = _find(typed, profile, patterns, exclude=exclude)
        if col:
            add(label or f"Total {name}", typed[col].sum(min_count=1), f"Sum of '{col}'", [col])
        else:
            skip(label or f"Total {name}", f"a {name} column")
        return col

    def mean(label, patterns, roles=("Numerical measure",), fmt="number"):
        col = _find(typed, profile, patterns, roles=roles)
        if col and pd.api.types.is_numeric_dtype(typed[col]):
            add(label, typed[col].mean(), f"Mean of non-missing '{col}'", [col], fmt)
        else:
            skip(label, f"a column such as '{patterns[0]}'")
        return col

    def ratio(label, a, b, need, fmt="percent"):
        if a and b:
            both = typed[[a, b]].dropna()
            den = both[b].sum()
            add(label, both[a].sum() / den if den else None,
                f"Sum of '{a}' ÷ sum of '{b}' (rows with both)", [a, b], fmt)
        else:
            skip(label, need)

    def rate(label, patterns):
        col = _find(typed, profile, patterns, roles=("Categorical variable",))
        value = _positive_rate(typed[col]) if col else None
        if value is None:
            skip(label, f"a yes/no column such as '{patterns[0]}'")
        else:
            add(label, value, f"Share of positive values in '{col}' (missing excluded)", [col], "percent")

    def distinct(label, patterns):
        col = _find(typed, profile, patterns, roles=("Identifier", "Categorical variable", "Free text / label"))
        if col:
            add(label, typed[col].nunique(), f"Distinct values of '{col}'", [col], "count")
        else:
            skip(label, f"an identifier such as '{patterns[0]} id'")
        return col

    add("Records", len(typed), "Number of rows in the analysed data", [], "count")

    if domain in ("Sales and Retail", "E-commerce"):
        revenue = _find(typed, profile, ["revenue", "sales amount", "total sales", "sales", "total amount",
                                         "order value", "amount", "total price"], exclude=("unit", "per", "rate"))
        if revenue:
            values = typed[revenue]
            add("Total revenue", values.sum(min_count=1), f"Sum of '{revenue}'", [revenue])
        else:
            qty = _find(typed, profile, ["quantity", "qty", "units sold", "units"],
                        roles=("Numerical measure", "Categorical variable"))
            price = _find(typed, profile, ["unit price", "price"])
            if qty and price and pd.api.types.is_numeric_dtype(typed[qty]):
                values = typed[qty] * typed[price]
                add("Estimated gross revenue", values.sum(min_count=1),
                    f"Sum of '{qty}' × '{price}' (assumes price is per unit; discounts, tax and returns not applied)",
                    [qty, price])
            else:
                values = None
                skip("Total revenue", "a revenue column, or both quantity and unit price")
        order = _find(typed, profile, ["order id", "invoice id", "invoice no", "order number", "transaction id"],
                      roles=("Identifier",))
        if order and values is not None:
            count = typed.loc[values.notna(), order].nunique()
            add("Orders", typed[order].nunique(), f"Distinct values of '{order}'", [order], "count")
            add("Average order value", values[typed[order].notna()].sum() / count if count else None,
                f"Revenue ÷ distinct '{order}'", [order])
        else:
            skip("Average order value", "both an order identifier and revenue")
        profit = _find(typed, profile, ["profit"], exclude=("margin", "rate"))
        if profit:
            add("Total profit", typed[profit].sum(min_count=1), f"Sum of '{profit}'", [profit])
        ratio("Profit margin", profit, revenue, "both profit and revenue columns")
        total("quantity", ["quantity", "qty", "units sold", "units"], "Units sold")
        distinct("Unique customers", ["customer"])
        if domain == "E-commerce":
            rate("Return rate", ["returned", "return", "is returned"])
            mean("Average rating", ["rating", "review score"], ("Numerical measure", "Categorical variable"))
    elif domain == "Finance":
        income = total("income", ["income", "total income", "revenue"])
        expense = total("expense", ["expense", "expenses", "total expense", "cost"])
        if income and expense:
            both = typed[[income, expense]].dropna()
            add("Net (income - expense)", both[income].sum() - both[expense].sum(),
                f"Sum of '{income}' minus sum of '{expense}' (rows with both)", [income, expense])
        mean("Average loan amount", ["loan amount"])
        mean("Average balance", ["balance"])
        mean("Average credit score", ["credit score"])
        rate("Default rate", ["default", "defaulted", "loan default"])
        rate("Fraud rate", ["fraud", "is fraud"])
    elif domain == "Education":
        distinct("Unique students", ["student"])
        mean("Average exam score", ["final exam score", "exam score", "final score", "marks", "score", "gpa", "cgpa"])
        mean("Average attendance", ["attendance percent", "attendance"])
        mean("Average study time", ["study hours", "study time", "study"])
        mean("Average assignment completion", ["assignment completion", "assignment"])
        rate("Pass rate", ["passed", "pass", "result"])
    elif domain == "Healthcare":
        distinct("Unique patients", ["patient"])
        mean("Average patient age", ["age"])
        mean("Average length of stay", ["length of stay", "los", "stay"])
        mean("Average BMI", ["bmi"])
        mean("Average charges", ["charges", "bill", "billing amount", "cost"])
        rate("Readmission rate", ["readmitted", "readmission"])
    elif domain == "Marketing":
        spend = total("spend", ["spend", "cost", "ad spend", "budget"], "Total spend")
        impressions = total("impression", ["impressions"], "Total impressions")
        clicks = total("click", ["clicks"], "Total clicks")
        conversions = total("conversion", ["conversions"], "Total conversions", exclude=("rate",))
        revenue = _find(typed, profile, ["revenue", "sales"], exclude=("rate",))
        ratio("Click-through rate", clicks, impressions, "clicks and impressions")
        ratio("Conversion rate", conversions, clicks, "conversions and clicks")
        ratio("Cost per click", spend, clicks, "spend and clicks", "number")
        ratio("Cost per conversion", spend, conversions, "spend and conversions", "number")
        ratio("Return on ad spend", revenue, spend, "revenue and spend", "number")
    elif domain == "Human Resources":
        distinct("Headcount", ["employee", "emp"])
        mean("Average salary", ["salary", "monthly income", "monthly salary", "annual salary"])
        mean("Average tenure", ["tenure", "years at company", "years at"],
             ("Numerical measure", "Categorical variable"))
        mean("Average performance rating", ["performance rating", "performance score", "performance"],
             ("Numerical measure", "Categorical variable"))
        mean("Average age", ["age"])
        rate("Attrition rate", ["attrition", "left", "resigned", "churn"])

    if len(kpis) <= 2:  # unknown domain, or too little matched: describe the measures honestly
        measures = [p["Column"] for p in profile if p["Role"] == "Numerical measure" and p["Column"] not in used]
        for col in sorted(measures, key=lambda c: not (set(tokens(c)) & _KPI_TOKENS))[:4]:
            add(f"Average {col}", typed[col].mean(), f"Mean of non-missing '{col}' (generic summary)", [col])
            if is_additive(col) and set(tokens(col)) & _KPI_TOKENS:
                add(f"Total {col}", typed[col].sum(min_count=1), f"Sum of '{col}' (generic summary)", [col])
    return kpis, skipped


def format_kpi(kpi):
    value, fmt = kpi["Value"], kpi["Format"]
    if fmt == "percent":
        return f"{value:.1%}"
    if fmt == "count":
        return f"{value:,.0f}"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


# ---------------------------------------------------------------- visual recommendations
def recommend_charts(typed, profile, limit=8):
    by_role = lambda role: [p["Column"] for p in profile if p["Role"] == role]
    measures = sorted(by_role("Numerical measure"),
                      key=lambda c: next(not p["Potential KPI"] for p in profile if p["Column"] == c))
    cats = [c for c in by_role("Categorical variable") if typed[c].nunique() <= 30]
    geos = [c for c in by_role("Geographic field") if not pd.api.types.is_numeric_dtype(typed[c])]
    dates = [c for c in by_role("Date / Time") if pd.api.types.is_datetime64_any_dtype(typed[c])]
    charts = []

    def add(kind, title, why, **kw):
        charts.append({"kind": kind, "title": title, "why": why, **kw})

    if dates and measures:
        y = measures[0]
        agg = "sum" if is_additive(y) else "mean"
        add("line", f"{'Total' if agg == 'sum' else 'Average'} {y} over {dates[0]}",
            f"'{dates[0]}' is a date and '{y}' is a measure, so this shows trend and seasonality.",
            x=dates[0], y=y, agg=agg)
    elif dates:
        add("line", f"Records over {dates[0]}", "Shows when records were collected and any gaps.",
            x=dates[0], y=None, agg="count")
    if measures:
        add("histogram", f"Distribution of {measures[0]}",
            f"Shows the typical range, skew and unusual values of the measure '{measures[0]}'.", x=measures[0])
    if cats and measures:
        add("bar", f"Average {measures[0]} by {cats[0]}",
            f"Compares the measure across the groups in '{cats[0]}'. Check group sizes before concluding.",
            x=cats[0], y=measures[0], agg="mean")
    if geos:
        y = measures[0] if measures else None
        agg = "count" if y is None else ("sum" if is_additive(y) else "mean")
        add("bar", f"{y or 'Records'} by {geos[0]}", f"'{geos[0]}' is geographic, so ranking places shows where values concentrate.",
            x=geos[0], y=y, agg=agg)
    if len(measures) >= 2:
        corr = typed[measures].corr().abs()
        values = corr.where(~np.eye(len(corr), dtype=bool)).stack().dropna()
        if len(values):
            a, b = values.idxmax()
            add("scatter", f"{b} vs {a}",
                f"This pair has the strongest linear association (|r| = {values.max():.2f}); "
                "the points show whether it is real or driven by outliers. It does not imply causation.",
                x=a, y=b)
    if cats:
        add("bar", f"Records per {cats[-1]}", f"Shows whether the groups in '{cats[-1]}' are balanced.",
            x=cats[-1], y=None, agg="count")
    if cats and len(measures) >= 2:
        add("box", f"{measures[1]} by {cats[0]}",
            "Compares spread and outliers between groups, which averages hide.", x=cats[0], y=measures[1])
    if len(measures) >= 3:
        add("heatmap", "Correlation between measures", "Summarises all pairwise linear associations at once.",
            columns=measures[:12])
    return charts[:limit]


# ---------------------------------------------------------------- everything together
def understand(df, domain_override=None):
    typed, notes = prepare_frame(df)
    profile = profile_columns(typed, notes)
    detected = detect_domain(typed, profile)
    domain = domain_override or detected["domain"]
    kpis, skipped = discover_kpis(typed, profile, domain)
    charts = recommend_charts(typed, profile)

    by_role = lambda role: [p["Column"] for p in profile if p["Role"] == role]
    measures, cats = by_role("Numerical measure"), by_role("Categorical variable")
    dates, targets = by_role("Date / Time"), [p["Column"] for p in profile if p["Target candidate"]]
    targets.sort(key=lambda c: not set(tokens(c)) & {"target", "label", "outcome", "final", "churn", "attrition"})

    analyses = []
    if dates and measures:
        analyses.append(f"Trend analysis of {measures[0]} over {dates[0]}.")
    if cats and measures:
        analyses.append(f"Segment comparison of {measures[0]} across {cats[0]}.")
    if len(measures) >= 2:
        analyses.append("Correlation and scatter-plot review of numeric measures.")
    if by_role("Geographic field"):
        analyses.append(f"Regional comparison using {by_role('Geographic field')[0]}.")
    if targets and len(typed) >= 30:
        analyses.append(f"Predictive modelling of {targets[0]} (check suitability on the Predictive Modelling page).")
    if not analyses:
        analyses.append("Frequency counts and data-quality review; the structure supports little more.")

    limitations = ["Domain, roles and KPIs are inferred from names, types and values. Confirm them with someone "
                   "who knows the data.",
                   "Confidence is a heuristic score, not a calibrated probability."]
    if detected["domain"] == UNKNOWN:
        limitations.append("No domain had enough evidence, so only generic summaries are offered "
                           "unless you choose a domain.")
    if domain_override and domain_override != detected["domain"]:
        limitations.append("The domain was set manually; KPI matching follows your choice.")
    if len(typed) < 100:
        limitations.append(f"Only {len(typed):,} rows, so patterns may not hold on new data.")
    if typed.isna().any().any():
        limitations.append(f"{int(typed.isna().sum().sum()):,} missing cells are excluded from the affected calculations.")
    if df.duplicated().any():
        limitations.append(f"{int(df.duplicated().sum()):,} duplicate rows are included in KPI totals. "
                           "Remove them in the Cleaning Studio and analyse the cleaned copy if they are errors.")

    return {"detected": detected, "domain": domain, "profile": profile, "kpis": kpis, "skipped_kpis": skipped,
            "charts": charts, "analyses": analyses, "limitations": limitations, "notes": notes, "typed": typed,
            "characteristics": {"Rows": len(typed), "Columns": typed.shape[1], "Numerical measures": len(measures),
                                "Categorical variables": len(cats), "Date / time columns": len(dates),
                                "Identifiers": len(by_role("Identifier")),
                                "Geographic fields": len(by_role("Geographic field")),
                                "Missing cells": int(typed.isna().sum().sum()),
                                "Duplicate rows": int(df.duplicated().sum())}}
