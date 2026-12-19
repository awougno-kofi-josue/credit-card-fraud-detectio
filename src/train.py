"""End-to-end leak-free training & evaluation pipeline for credit card fraud detection."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

# Support running both as `python -m src.train` and `python src/train.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import MODEL_FEATURE_COLS, FraudFeatureEngineer  # noqa: E402

RAW_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray, max_thresh: float = 0.9999) -> tuple[float, float]:
    """Compute F1-optimal threshold while avoiding degenerate threshold=1.0 saturation."""
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns len(thr) == len(prec) - 1
    p = prec[:-1]
    r = rec[:-1]
    f1 = 2.0 * p * r / (p + r + 1e-12)
    valid = thr <= max_thresh
    if not np.any(valid):
        idx = int(np.argmax(f1))
    else:
        masked_f1 = np.where(valid, f1, -1.0)
        idx = int(np.argmax(masked_f1))
    return float(thr[idx]), float(f1[idx])


def optimize_cost_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fn_cost: float,
    fp_cost: float = 5.0,
) -> dict:
    """Grid search classification threshold minimizing expected total dollar cost."""
    grid = np.linspace(0.01, 0.95, 189)
    best = {"threshold": 0.5, "total_cost": float("inf"), "fn": 0, "fp": 0, "tp": 0, "tn": 0}
    for t in grid:
        pred = (y_score >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        cost = fn * fn_cost + fp * fp_cost
        if cost < best["total_cost"]:
            best = {
                "threshold": round(float(t), 4),
                "total_cost": round(float(cost), 2),
                "fn": int(fn),
                "fp": int(fp),
                "tp": int(tp),
                "tn": int(tn),
                "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
                "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
            }
    return best


def evaluate_scores(y_true: np.ndarray, y_score: np.ndarray, fn_cost: float, fp_cost: float = 5.0) -> dict:
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    opt_t, opt_f1 = best_f1_threshold(y_true, y_score)
    pred_05 = (y_score >= 0.5).astype(int)
    pred_opt = (y_score >= opt_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred_opt).ravel()

    # Alert queue recall @ top 0.5%
    k = max(1, int(round(len(y_true) * 0.005)))
    top_idx = np.argsort(-y_score)[:k]
    recall_top_05pct = float(y_true[top_idx].sum() / max(y_true.sum(), 1))

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1_at_050": round(float(f1_score(y_true, pred_05, zero_division=0)), 4),
        "recall_at_050": round(float(recall_score(y_true, pred_05, zero_division=0)), 4),
        "precision_at_050": round(float(precision_score(y_true, pred_05, zero_division=0)), 4),
        "opt_f1_threshold": round(opt_t, 4),
        "f1_at_opt": round(opt_f1, 4),
        "recall_at_opt": round(float(recall_score(y_true, pred_opt, zero_division=0)), 4),
        "precision_at_opt": round(float(precision_score(y_true, pred_opt, zero_division=0)), 4),
        "recall_top_0_5pct_alerts": round(recall_top_05pct, 4),
        "confusion_at_opt": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost_optimal": optimize_cost_threshold(y_true, y_score, fn_cost=fn_cost, fp_cost=fp_cost),
    }


def build_pipelines(contamination: float) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("model", RandomForestClassifier(
                n_estimators=150,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("model", HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=6,
                learning_rate=0.05,
                random_state=42,
            )),
        ]),
        "Isolation Forest": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("scaler", RobustScaler()),
            ("model", IsolationForest(
                n_estimators=150,
                contamination=contamination,
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description="Train credit card fraud detection pipelines.")
    parser.add_argument("--data", type=str, default="extracted_data/creditcard.csv")
    parser.add_argument("--out-dir", type=str, default="fraud_pro/models")
    parser.add_argument("--deduplicate", action="store_true", help="Drop exact duplicate rows before split.")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--fp-cost", type=float, default=5.0)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    raw_rows = len(df)
    dup_count = int(df.duplicated(keep="first").sum())
    dup_frauds = int(df.loc[df.duplicated(keep="first"), "Class"].sum())

    if args.deduplicate:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)

    X = df[RAW_COLS]
    y = df["Class"].to_numpy(dtype=int)

    # Cost matrix: FN = mean fraudulent transaction amount on training set (no leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    train_fraud_amounts = X_train.loc[y_train == 1, "Amount"]
    fn_cost = float(train_fraud_amounts.mean())
    contamination = float(y_train.mean())

    # 1. Stratified Cross-Validation (supervised models)
    pipelines = build_pipelines(contamination=contamination)
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
    cv_summary = {}
    for name in ["Logistic Regression", "Random Forest", "HistGradientBoosting"]:
        res = cross_validate(
            pipelines[name],
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision"],
            n_jobs=1,
        )
        cv_summary[name] = {
            "cv_roc_auc_mean": round(float(res["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(res["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(res["test_average_precision"].mean()), 4),
            "cv_pr_auc_std": round(float(res["test_average_precision"].std()), 4),
        }
        print(f"[CV {args.cv_folds}F] {name:22s} | ROC-AUC: {cv_summary[name]['cv_roc_auc_mean']:.4f} +/- {cv_summary[name]['cv_roc_auc_std']:.4f} | PR-AUC: {cv_summary[name]['cv_pr_auc_mean']:.4f} +/- {cv_summary[name]['cv_pr_auc_std']:.4f}")

    # 2. Fit all 4 pipelines on full train split & evaluate on stratified holdout
    holdout_metrics = {}
    fitted = {}
    for name, pipe in pipelines.items():
        if name == "Isolation Forest":
            pipe.fit(X_train)
            raw_scores = -pipe.decision_function(X_test)
            # Min-max scale score into [0, 1] using train range for threshold comparability
            tr_scores = -pipe.decision_function(X_train)
            s_min, s_max = float(tr_scores.min()), float(tr_scores.max())
            y_score = np.clip((raw_scores - s_min) / max(s_max - s_min, 1e-12), 0.0, 1.0)
        else:
            pipe.fit(X_train, y_train)
            y_score = pipe.predict_proba(X_test)[:, 1]
        fitted[name] = pipe
        holdout_metrics[name] = evaluate_scores(y_test, y_score, fn_cost=fn_cost, fp_cost=args.fp_cost)
        m = holdout_metrics[name]
        print(f"[Holdout] {name:22s} | ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | F1@opt({m['opt_f1_threshold']:.4f}): {m['f1_at_opt']:.4f} | CostMin: ${m['cost_optimal']['total_cost']:,.0f} (t={m['cost_optimal']['threshold']:.2f})")

    # 3. Temporal Holdout Verification (train on first 80% of Time, test on last 20% of Time)
    df_time = df.sort_values("Time").reset_index(drop=True)
    split_idx = int(len(df_time) * 0.8)
    Xt_tr, Xt_te = df_time.loc[: split_idx - 1, RAW_COLS], df_time.loc[split_idx:, RAW_COLS]
    yt_tr, yt_te = df_time.loc[: split_idx - 1, "Class"].to_numpy(dtype=int), df_time.loc[split_idx:, "Class"].to_numpy(dtype=int)
    rf_temporal = build_pipelines(contamination=float(yt_tr.mean()))["Random Forest"]
    rf_temporal.fit(Xt_tr, yt_tr)
    yt_score = rf_temporal.predict_proba(Xt_te)[:, 1]
    temporal_metrics = {
        "train_time_range_sec": [float(Xt_tr["Time"].min()), float(Xt_tr["Time"].max())],
        "test_time_range_sec": [float(Xt_te["Time"].min()), float(Xt_te["Time"].max())],
        "test_frauds": int(yt_te.sum()),
        "roc_auc": round(float(roc_auc_score(yt_te, yt_score)), 4),
        "pr_auc": round(float(average_precision_score(yt_te, yt_score)), 4),
    }
    print(f"[Temporal 80/20] Random Forest | Test Frauds: {temporal_metrics['test_frauds']} | ROC-AUC: {temporal_metrics['roc_auc']:.4f} | PR-AUC: {temporal_metrics['pr_auc']:.4f}")

    # 4. Persist champion Random Forest pipeline & metadata
    champion = fitted["Random Forest"]
    joblib.dump(champion, out_dir / "fraud_rf_pipeline.joblib")

    metadata = {
        "champion_model": "Random Forest (balanced_subsample, leak-free Pipeline)",
        "raw_input_columns": RAW_COLS,
        "engineered_feature_columns": MODEL_FEATURE_COLS,
        "deduplicated": bool(args.deduplicate),
        "dataset_audit": {
            "raw_rows": raw_rows,
            "rows_used": int(len(df)),
            "exact_duplicates_found": dup_count,
            "duplicate_frauds": dup_frauds,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_frauds": int(y_train.sum()),
            "test_frauds": int(y_test.sum()),
            "fn_cost_usd_train_mean": round(fn_cost, 2),
            "fp_cost_usd": float(args.fp_cost),
            "high_amount_q95_train": round(float(champion.named_steps["features"].high_amount_threshold_), 2),
        },
        "cv_folds": args.cv_folds,
        "cv_results": cv_summary,
        "holdout_metrics": holdout_metrics,
        "temporal_holdout_rf": temporal_metrics,
        "recommended_threshold_f1": holdout_metrics["Random Forest"]["opt_f1_threshold"],
        "recommended_threshold_cost": holdout_metrics["Random Forest"]["cost_optimal"]["threshold"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(out_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved pipeline & metadata to {out_dir} in {metadata['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
