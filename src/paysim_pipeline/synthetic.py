"""Small PaySim-shaped fake dataset for tests, CI and quick smoke runs.

It has the same columns and value ranges as the real file. Fraud is placed on large
TRANSFER and CASH_OUT amounts (as in PaySim), so the model has something to find.
It is never used to train a real model.

    python -m paysim_pipeline.synthetic --rows 50000 --out data/sample.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
TYPE_PROBABILITIES = [0.22, 0.35, 0.01, 0.34, 0.08]


def make_transactions(
    n_rows: int = 50_000, seed: int = 0, fraud_rate: float = 0.01
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tx_type = rng.choice(TYPES, size=n_rows, p=TYPE_PROBABILITIES)
    step = rng.integers(1, 745, size=n_rows)
    amount = np.round(rng.lognormal(mean=10, sigma=1.2, size=n_rows), 2)

    can_be_fraud = np.isin(tx_type, ["TRANSFER", "CASH_OUT"])
    # 0.43 = share of TRANSFER + CASH_OUT rows, so the overall fraud rate is about fraud_rate
    is_fraud = (can_be_fraud & (rng.random(n_rows) < fraud_rate / 0.43)).astype(int)
    # Fraud empties accounts: large amounts, often at night.
    amount[is_fraud == 1] = np.round(rng.lognormal(mean=13.5, sigma=0.8, size=is_fraud.sum()), 2)
    night = rng.integers(0, 6, size=is_fraud.sum())
    step[is_fraud == 1] = (step[is_fraud == 1] // 24) * 24 + night
    step = np.clip(step, 1, 744)

    old_org = np.round(rng.lognormal(mean=10, sigma=1.5, size=n_rows), 2)
    old_dest = np.round(rng.lognormal(mean=11, sigma=1.5, size=n_rows), 2)
    df = pd.DataFrame(
        {
            "step": step,
            "type": tx_type,
            "amount": amount,
            "nameOrig": [f"C{n}" for n in rng.integers(10**8, 10**9, size=n_rows)],
            "oldbalanceOrg": old_org,
            "newbalanceOrig": np.maximum(old_org - amount, 0).round(2),
            "nameDest": [f"M{n}" for n in rng.integers(10**8, 10**9, size=n_rows)],
            "oldbalanceDest": old_dest,
            "newbalanceDest": (old_dest + amount).round(2),
            "isFraud": is_fraud,
            "isFlaggedFraud": 0,
        }
    )
    return df.sort_values("step", kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = make_transactions(args.rows, args.seed)
    if args.out.suffix == ".parquet":
        df.to_parquet(args.out, index=False)
    else:
        df.to_csv(args.out, index=False)
    print(f"Wrote {args.rows} rows to {args.out}")


if __name__ == "__main__":
    main()
