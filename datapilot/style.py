"""Visual styling (the original theme, plus fixes)."""
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f3f7f6;color:#18383b;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#10383b 0%,#0b2c32 100%);}
[data-testid="stSidebar"] * {color:#edf7f5;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#bed3cf;}
h1,h2,h3 {font-family:'Manrope',sans-serif !important;color:#173b40 !important;}
.block-container {padding-top:3.8rem;padding-bottom:3rem;max-width:1500px;}
div[data-testid="stMetric"] {background:white;border:1px solid #dce8e5;padding:16px 18px;border-radius:14px;}
div[data-testid="stMetricLabel"] {color:#536b6b;}
div[data-testid="stMetricValue"] {color:#143e40;font-family:'Manrope',sans-serif;font-weight:800;}
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid #dce7e4;border-radius:12px;}
[data-testid="stPlotlyChart"] {background:white;border:1px solid #e1eae7;border-radius:14px;padding:8px;}
div.stButton>button, div.stDownloadButton>button {background:#147d78;color:white;border:0;border-radius:9px;font-weight:700;}
.eyebrow {color:#147d78;font-weight:700;font-size:.76rem;letter-spacing:.12em;text-transform:uppercase;}
.insight {background:white;border:1px solid #dce8e5;border-left:4px solid #147d78;border-radius:10px;padding:13px 16px;margin:8px 0;}
.small-note {color:#536b6b;font-size:.9rem;}
/* sidebar inputs sit on light boxes, so their text must be dark */
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] *, [data-testid="stSidebar"] [data-testid="stFileChips"] *,
[data-testid="stSidebar"] button * {color:#18383b !important;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {background:#f3f7f6;}
div[data-testid="stFormSubmitButton"]>button {background:#147d78;color:white;border:0;font-weight:700;}
div.stButton>button *, div.stDownloadButton>button *, div[data-testid="stFormSubmitButton"]>button * {color:white !important;}
[data-testid="stSidebar"] div.stButton>button * {color:white !important;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {color:#18383b !important;-webkit-text-fill-color:#18383b !important;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"] svg {color:#18383b !important;}
[data-testid="stSidebar"] [data-testid="stFileChip"] > div:first-child svg, [data-testid="stSidebar"] [data-testid="stFileChip"] > div:first-child svg * {color:#ffffff !important;}
@media (max-width: 700px) { .block-container {padding-left:1rem;padding-right:1rem;} }
</style>
"""
