# Credit Card Fraud & Anomaly Intelligence (End-to-End Portfolio)

Production-structured Machine Learning portfolio project tackling **extreme class imbalance (`0.1727%` fraud)** across **284,807 credit card transactions** with **PostgreSQL Analytics**, **4 Separated Jupyter Notebooks**, **12 High-Resolution Figures**, a **FastAPI Scoring Microservice (Dockerized)**, and an **Interactive Streamlit Monitor**.

## Repository Structure
```text
credit-card-fraud-detection-portfolio/
├── data/
│   ├── raw/                        # Git-ignored (150.8 MB) — fetch via src/download_data.py
│   └── sample/creditcard_sample.csv# 1,000-row stratified sample committed for instant demo
├── sql/                            # PostgreSQL / pgAdmin scripts (DDL, Audit, KPIs, Views)
├── src/                            # Reusable modules (download_data.py, features.py, train.py)
├── notebooks/                      # 4 modular notebooks (Audit -> EDA -> Modeling -> Cost)
├── models/                         # Serialized Random Forest pipeline + model_metadata.json
├── api/main.py                     # FastAPI real-time fraud scoring endpoint (/predict, /health)
├── dashboard/app.py                # Interactive Streamlit monitoring dashboard
├── reports/figures/                # 12 publication-grade figures
├── docs/interview_cheat_sheet.md
├── Dockerfile
├── requirements.txt
└── README.md
```

## Holdout Performance (`n = 56,962` transactions, `98` frauds)
| Model | ROC-AUC | PR-AUC | Precision (opt.) | Recall (opt.) | F1 (opt.) | Threshold | Cost (FN=$122, FP=$5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Balanced)** | **0.9631** | **0.8405** | **82.18%** | **84.69%** | **0.8342** | **0.4819** | **$1,920** |
| HistGradientBoosting (Balanced) | 0.9743 | 0.7241 | 82.80% | 78.57% | 0.8063 | 0.9609 | $2,642 |
| Logistic Regression (Balanced) | 0.9715 | 0.7116 | 84.95% | 80.61% | 0.8272 | 1.0000 | $2,388 |
| Isolation Forest (Unsupervised) | 0.9543 | 0.2303 | 29.00% | 29.59% | 0.2929 | 0.0000 | $8,773 |

## Quickstart
```bash
pip install -r requirements.txt
python src/download_data.py       # Optional: pull full 284k CSV from OpenML
uvicorn api.main:app --reload     # Launch FastAPI scoring API at /docs
streamlit run dashboard/app.py    # Launch monitoring dashboard
```
