"""Regenerate the synthetic sample datasets (no real people or companies)."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "sample_data"


def retail(n=600):
    r = np.random.default_rng(1)
    qty = r.integers(1, 9, n)
    price = r.choice([199, 349, 499, 899, 1499], n)
    discount = r.choice([0, .05, .1, .2], n)
    revenue = (qty * price * (1 - discount)).round(2)
    return pd.DataFrame({
        "Order_ID": [f"ORD{100000 + i}" for i in range(n)],
        "Order_Date": pd.date_range("2025-01-01", "2025-12-31", periods=n).strftime("%Y-%m-%d"),
        "Region": r.choice(["North", "South", "East", "West"], n),
        "Product_Category": r.choice(["Electronics", "Clothing", "Grocery", "Furniture"], n),
        "Quantity": qty, "Unit_Price": price, "Discount": discount, "Sales": revenue,
        "Profit": (revenue * r.normal(.18, .07, n)).round(2)})


def hr(n=500):
    r = np.random.default_rng(2)
    tenure = r.integers(0, 16, n)
    overtime = r.choice(["Yes", "No"], n, p=[.3, .7])
    satisfaction = r.integers(1, 6, n)
    salary = (30000 + tenure * 3500 + r.normal(0, 6000, n)).round(-2)
    logit = -1.2 + 1.3 * (overtime == "Yes") - .55 * (satisfaction - 3) - .12 * tenure
    attrition = np.where(r.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return pd.DataFrame({
        "Employee_ID": np.arange(5001, 5001 + n), "Age": r.integers(21, 60, n),
        "Department": r.choice(["Engineering", "Sales", "Support", "Finance"], n),
        "Years_At_Company": tenure, "Monthly_Salary": salary, "Overtime": overtime,
        "Job_Satisfaction": satisfaction, "Attrition": attrition})


def unknown(n=80):
    r = np.random.default_rng(3)
    return pd.DataFrame({"alpha": r.normal(10, 2, n).round(3), "beta": r.choice(["x", "y", "z"], n),
                         "gamma": r.exponential(3, n).round(3), "delta": r.integers(0, 1000, n)})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, frame in [("retail_sales", retail()), ("hr_attrition", hr()), ("unknown_domain", unknown())]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
        print(name, frame.shape)
