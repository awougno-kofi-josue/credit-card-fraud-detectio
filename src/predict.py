"""CLI inference utility for the trained credit card fraud pipeline."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import FraudFeatureEngineer  # noqa: F401, E402


def score_dataframe(df: pd.DataFrame, model_path: Path, meta_path: Path, mode: str = "cost") -> pd.DataFrame:
    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cols = meta["raw_input_columns"]
    threshold = meta["recommended_threshold_cost"] if mode == "cost" else meta["recommended_threshold_f1"]

    probs = pipe.predict_proba(df[cols])[:, 1]
    out = df.copy()
    out["fraud_probability"] = probs.round(6)
    out["predicted_fraud"] = (probs >= threshold).astype(int)
    out["threshold_used"] = threshold
    out["risk_tier"] = pd.cut(
        probs,
        bins=[-0.01, 0.10, 0.30, 0.70, 1.01],
        labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
    ).astype(str)
    return out


def main():
    parser = argparse.ArgumentParser(description="Score transactions with the saved fraud pipeline.")
    parser.add_argument("--input", required=True, help="CSV file with Time, V1..V28, Amount.")
    parser.add_argument("--output", default="scored_transactions.csv")
    parser.add_argument("--model", default="models/fraud_rf_pipeline.joblib")
    parser.add_argument("--meta", default="models/model_metadata.json")
    parser.add_argument("--mode", choices=["cost", "f1"], default="cost")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    scored = score_dataframe(df, Path(args.model), Path(args.meta), mode=args.mode)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} rows -> {args.output} | Flagged: {int(scored['predicted_fraud'].sum()):,}")


if __name__ == "__main__":
    main()
