"""Download full Credit Card Fraud dataset (150.8 MB) from OpenML without needing a Kaggle key."""
from pathlib import Path
from sklearn.datasets import fetch_openml

def download(out_path: str = 'data/raw/creditcard.csv'):
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print('Fetching OpenML dataset ID 1597 (Credit Card Fraud Detection)...')
    df = fetch_openml(data_id=1597, as_frame=True, parser='auto').frame
    df.to_csv(dest, index=False)
    print(f'Saved {len(df):,} rows to {dest}')

if __name__ == '__main__':
    download()
