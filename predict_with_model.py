"""Score new rows with an exported DataPilot model.

    python predict_with_model.py model.joblib new_rows.csv [predictions.csv]

Only load .joblib files you trust: loading one can execute code.
"""
import sys

import joblib
import pandas as pd


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bundle = joblib.load(sys.argv[1])
    data = pd.read_csv(sys.argv[2])
    missing = [c for c in bundle["features"] if c not in data.columns]
    if missing:
        sys.exit(f"The input file lacks these columns: {', '.join(missing)}")
    out = sys.argv[3] if len(sys.argv) > 3 else "predictions.csv"
    data[f"predicted_{bundle['target']}"] = bundle["pipeline"].predict(data[bundle["features"]])
    data.to_csv(out, index=False)
    print(f"Wrote {len(data):,} predictions to {out}")


if __name__ == "__main__":
    main()
