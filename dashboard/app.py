import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.features import engineer_features

st.set_page_config(page_title='Fraud Detection Monitor', layout='wide')

@st.cache_data
def load_sample():
    # Uses full CSV if downloaded locally, otherwise falls back to 1,000-row sample
    full_path = ROOT / 'data/raw/creditcard.csv'
    if full_path.exists():
        return pd.read_csv(full_path), 'Full Dataset (284,807 rows)'
    return pd.read_csv(ROOT / 'data/sample/creditcard_sample.csv'), 'GitHub Demo Sample (1,000 rows)'

@st.cache_resource
def load_model():
    model = joblib.load(ROOT / 'models/best_fraud_model.joblib')
    with open(ROOT / 'models/model_metadata.json') as f:
        meta = json.load(f)
    return model, meta

df, data_label = load_sample()
model, meta = load_model()

st.title('Credit Card Fraud & Anomaly Intelligence')
st.caption(f'Source: {data_label} | Champion Model: {meta["best_model"]} (PR-AUC: {meta["metrics"][meta["best_model"]]["pr_auc"]})')

c1, c2, c3, c4 = st.columns(4)
c1.metric('Transactions Loaded', f'{len(df):,}')
c2.metric('Fraudulent Cases', f'{int(df["Class"].sum()):,}')
c3.metric('Fraud Exposure ($)', f'${df.loc[df["Class"]==1,"Amount"].sum():,.2f}')
c4.metric('Champion Recall @ Opt', f'{meta["metrics"][meta["best_model"]]["recall_opt"]*100:.1f}%')

tab1, tab2, tab3 = st.tabs(['Model Performance', 'Cost & Alert Queue', 'Sample Transaction Scorer'])

with tab1:
    st.subheader('Benchmark Comparison (Holdout n=56,962)')
    st.dataframe(pd.DataFrame(meta['metrics']).T[['roc_auc', 'pr_auc', 'precision_opt', 'recall_opt', 'f1_opt', 'opt_threshold', 'cost_opt_usd']], use_container_width=True)
    st.image(str(ROOT / 'reports/figures/08_roc_and_pr_curves.png'), caption='ROC vs Precision-Recall Curves')
    st.image(str(ROOT / 'reports/figures/09_confusion_matrices_rf.png'), caption='Confusion Matrices')

with tab2:
    colA, colB = st.columns(2)
    with colA:
        st.image(str(ROOT / 'reports/figures/10_cost_curve_threshold.png'), caption='Cost Curve vs Decision Threshold')
    with colB:
        st.image(str(ROOT / 'reports/figures/12_alert_queue_recall_curve.png'), caption='Alert Queue Recall Efficiency')
    st.image(str(ROOT / 'reports/figures/11_feature_importance_rf.png'), caption='Top 15 Feature Importances')

with tab3:
    st.subheader('Score a Sample Transaction')
    idx = st.slider('Pick transaction row index from sample', 0, len(df)-1, 0)
    row = df.iloc[[idx]]
    true_label = 'FRAUD' if int(row['Class'].iloc[0]) == 1 else 'LEGITIMATE'
    row_fe = engineer_features(row.drop(columns=['Class']))
    prob = float(model.predict_proba(row_fe[meta['feature_cols']])[0, 1])
    opt_t = meta['metrics'][meta['best_model']]['opt_threshold']
    st.write(f'**Amount:** ${row["Amount"].iloc[0]:.2f} | **True Label:** `{true_label}`')
    st.metric('Predicted Fraud Probability', f'{prob*100:.2f}%', delta='FLAGGED FOR REVIEW' if prob >= opt_t else 'APPROVED')
