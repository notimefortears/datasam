"""Run this script once to generate sample datasets: python examples/generate_sample_data.py"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

np.random.seed(42)
OUT = Path(__file__).parent


def ecommerce(n: int = 5000) -> None:
    base = datetime(2023, 1, 1)
    dates = [base + timedelta(days=int(np.random.randint(0, 730))) for _ in range(n)]
    users = [f"U{np.random.randint(1, 800):04d}" for _ in range(n)]
    cats = np.random.choice(["Electronics", "Clothing", "Food", "Books", "Home"], n,
                             p=[0.2, 0.30, 0.20, 0.15, 0.15])
    regions = np.random.choice(["North", "South", "East", "West"], n)

    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    seasonal = 1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)
    amounts = np.random.lognormal(3.5, 0.8, n) * seasonal
    # Inject ~1 % realistic price anomalies
    idx = np.random.choice(n, int(n * 0.01), replace=False)
    amounts[idx] *= np.random.uniform(8, 25, len(idx))

    df = pd.DataFrame({
        "order_id": [f"ORD{i:06d}" for i in range(n)],
        "user_id": users,
        "order_date": dates,
        "amount": amounts.round(2),
        "quantity": np.random.randint(1, 10, n),
        "category": cats,
        "region": regions,
        "discount_pct": np.random.choice([0, 5, 10, 15, 20], n, p=[0.5, 0.2, 0.15, 0.1, 0.05]),
    })
    df["order_date"] = pd.to_datetime(df["order_date"])
    df = df.sort_values("order_date").reset_index(drop=True)
    df.to_csv(OUT / "ecommerce.csv", index=False)
    print(f"  ecommerce.csv  — {len(df):,} rows")


def finance(n_days: int = 730) -> None:
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    rows = []
    for ticker in ["ALPHA", "BETA", "GAMMA"]:
        prices = [100.0]
        for _ in range(n_days - 1):
            prices.append(prices[-1] * (1 + np.random.normal(0.0005, 0.015)))
        prices = np.array(prices)
        spike_idx = np.random.choice(n_days, 20, replace=False)
        prices[spike_idx] *= np.random.uniform(0.82, 1.28, 20)
        volume = np.random.lognormal(15, 0.5, n_days).astype(int)
        for i, d in enumerate(dates):
            rows.append({
                "date": d,
                "ticker": ticker,
                "close_price": round(prices[i], 2),
                "volume": int(volume[i]),
                "market_cap": round(prices[i] * 1e7, 0),
                "pe_ratio": round(max(5, np.random.normal(20, 5)), 2),
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "finance.csv", index=False)
    print(f"  finance.csv    — {len(df):,} rows")


def saas(n_users: int = 1500, months: int = 24) -> None:
    base = datetime(2023, 1, 1)
    rows = []
    plans = ["Starter", "Pro", "Enterprise"]
    mrrs = [29, 99, 499]
    plan_probs = [0.55, 0.35, 0.10]

    for i in range(n_users):
        signup_offset = np.random.randint(0, months - 1)
        signup = base + timedelta(days=30 * signup_offset + np.random.randint(0, 28))
        retention_q = np.random.beta(3, 2)
        for m in range(months - signup_offset):
            if np.random.random() > retention_q ** (m * 0.3 + 1):
                break
            event_date = signup + timedelta(days=30 * m + np.random.randint(0, 28))
            if event_date >= base + timedelta(days=30 * months):
                break
            plan = np.random.choice(plans, p=plan_probs)
            rows.append({
                "user_id": f"SU{i:05d}",
                "event_date": event_date.date(),
                "plan": plan,
                "mrr": mrrs[plans.index(plan)],
                "sessions": np.random.randint(1, 60),
                "features_used": np.random.randint(1, 12),
            })

    df = pd.DataFrame(rows)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values("event_date").reset_index(drop=True)
    df.to_csv(OUT / "saas.csv", index=False)
    print(f"  saas.csv       — {len(df):,} rows")


if __name__ == "__main__":
    print("Generating sample datasets …")
    ecommerce()
    finance()
    saas()
    print("Done. Files saved in examples/")
