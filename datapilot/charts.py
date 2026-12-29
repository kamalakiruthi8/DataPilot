"""One chart specification, two renderers: Plotly for the app, Matplotlib for PDF reports."""
import io

import numpy as np
import pandas as pd
import plotly.express as px

TEAL = "#147d78"


def chart_data(typed, spec):
    """The (possibly aggregated) table a chart is drawn from."""
    kind, x, y = spec["kind"], spec.get("x"), spec.get("y")
    if kind == "heatmap":
        return typed[spec["columns"]].corr()
    if kind == "histogram":
        return typed[[x]].dropna()
    if kind in ("scatter", "box"):
        data = typed[[x, y]].dropna()
        return data.sample(min(len(data), 5000), random_state=0)
    agg = spec["agg"]
    label = y if y else "Records"
    if kind == "line":
        data = typed[[c for c in (x, y) if c]].dropna(subset=[x])
        span = (data[x].max() - data[x].min()).days if len(data) else 0
        freq = "MS" if span > 180 else ("W" if span > 60 else "D")
        grouped = data.set_index(x).resample(freq)
        if agg == "count":
            out = grouped.size()
        elif agg == "sum":
            out = grouped[y].sum(min_count=1)
        else:
            out = grouped[y].mean()
        return out.rename(label).dropna().reset_index()
    keys = typed[x].astype("string").fillna("(Missing)")
    if agg == "count":
        out = keys.value_counts()
    elif agg == "sum":
        out = typed[y].groupby(keys).sum(min_count=1)
    else:
        out = typed[y].groupby(keys).mean()
    return out.dropna().sort_values(ascending=False).head(20).rename(label).rename_axis(x).reset_index()


def plotly_chart(typed, spec):
    data, kind = chart_data(typed, spec), spec["kind"]
    if kind == "heatmap":
        fig = px.imshow(data, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    elif kind == "histogram":
        fig = px.histogram(data, x=spec["x"], nbins=30, color_discrete_sequence=[TEAL])
    elif kind == "scatter":
        fig = px.scatter(data, x=spec["x"], y=spec["y"], opacity=.65, color_discrete_sequence=[TEAL])
    elif kind == "box":
        fig = px.box(data, x=spec["x"], y=spec["y"], color_discrete_sequence=[TEAL])
    elif kind == "line":
        fig = px.line(data, x=data.columns[0], y=data.columns[1], markers=True, color_discrete_sequence=[TEAL])
    else:
        fig = px.bar(data, x=data.columns[0], y=data.columns[1], color_discrete_sequence=[TEAL])
    fig.update_layout(title=spec["title"], margin=dict(t=55, b=20, l=10, r=10))
    return fig


def png_chart(typed, spec):
    """Static PNG of the same chart, for PDF export."""
    from matplotlib.figure import Figure  # object API: no global state, safe under Streamlit threads

    data, kind = chart_data(typed, spec), spec["kind"]
    fig = Figure(figsize=(7, 3.6), dpi=150)
    ax = fig.subplots()
    short = lambda v: (str(v)[:22] + "…") if len(str(v)) > 23 else str(v)
    plain = lambda v: str(v).replace("$", r"\$")  # '$' would start math mode
    if kind == "heatmap":
        im = ax.imshow(data.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        labels = [plain(short(c)) for c in data.columns]
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        fig.colorbar(im)
    elif kind == "histogram":
        ax.hist(data[spec["x"]].to_numpy(dtype=float), bins=30, color=TEAL)
    elif kind == "scatter":
        ax.scatter(data[spec["x"]], data[spec["y"]], s=10, alpha=.55, color=TEAL)
    elif kind == "box":
        groups = data.groupby(data[spec["x"]].astype(str))[spec["y"]]
        names = sorted(groups.groups)[:12]
        ax.boxplot([groups.get_group(n).to_numpy(dtype=float) for n in names])
        ax.set_xticks(range(1, len(names) + 1), [plain(short(n)) for n in names], rotation=30, ha="right", fontsize=7)
    elif kind == "line":
        ax.plot(data.iloc[:, 0], data.iloc[:, 1], marker="o", ms=3, color=TEAL)
        fig.autofmt_xdate()
    else:
        positions = np.arange(len(data))
        ax.bar(positions, data.iloc[:, 1].to_numpy(dtype=float), color=TEAL)
        ax.set_xticks(positions, [plain(short(v)) for v in data.iloc[:, 0]], rotation=35, ha="right", fontsize=7)
    if kind != "heatmap":
        if spec.get("x"):
            ax.set_xlabel(plain(spec["x"]), fontsize=8)
        ylabel = spec.get("y") or "Records"
        ax.set_ylabel(plain("Records" if kind == "histogram" else ylabel), fontsize=8)
        ax.tick_params(labelsize=7)
    ax.set_title(plain(spec["title"]), fontsize=10)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()
