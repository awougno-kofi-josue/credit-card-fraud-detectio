"""FastAPI real-time credit card fraud scoring microservice."""
import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.features import engineer_features

app = FastAPI(title='Credit Card Fraud Scoring API', version='1.0.0')

MODEL = joblib.load(ROOT / 'models/best_fraud_model.joblib')
with open(ROOT / 'models/model_metadata.json') as f:
    META = json.load(f)

class Transaction(BaseModel):
    Time: float = Field(..., ge=0)
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0)

@app.get('/health')
def health():
    return {'status': 'ok', 'model': META['best_model'], 'pr_auc': META['metrics'][META['best_model']]['pr_auc']}

@app.post('/predict')
def predict_fraud(tx: Transaction):
    df = engineer_features(pd.DataFrame([tx.model_dump()]))
    prob = float(MODEL.predict_proba(df[META['feature_cols']])[0, 1])
    opt_t = META['metrics'][META['best_model']]['opt_threshold']
    decision = 'BLOCK_OR_REVIEW' if prob >= opt_t else 'APPROVE'
    return {
        'fraud_probability': round(prob, 4),
        'threshold_used': opt_t,
        'decision': decision,
        'risk_tier': 'CRITICAL' if prob >= 0.80 else ('HIGH' if prob >= opt_t else 'LOW')
    }
