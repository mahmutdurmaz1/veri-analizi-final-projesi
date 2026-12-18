"""
Veri Setlerini İndirme ve Doğrulama Betiği
------------------------------------------
1. Regresyon Veri Seti: Medical Cost Personal Dataset (insurance.csv)
   Kaynak: Brett Lantz - Machine Learning with R Datasets
2. Sınıflandırma Veri Seti: IBM Telco Customer Churn Dataset (telco_churn.csv)
   Kaynak: IBM Sample Data Sets (Telco Customer Churn)
"""

from pathlib import Path
import requests
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "insurance.csv": [
        "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv",
    ],
    "telco_churn.csv": [
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
        "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn-by-IBM.csv",
    ],
}


def download_file(filename: str, urls: list[str]) -> Path:
    dest = DATA_DIR / filename
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[MEVCUT] {dest} ({dest.stat().st_size:,} bayt)")
        return dest

    last_err = None
    for url in urls:
        try:
            print(f"[İNDİRİLİYOR] {filename} <- {url}")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            print(f"[TAMAMLANDI] {dest} ({dest.stat().st_size:,} bayt)")
            return dest
        except Exception as exc:
            last_err = exc
            print(f"[UYARI] {url} indirilemedi: {exc}")

    raise RuntimeError(f"{filename} indirilemedi: {last_err}")


def main() -> None:
    for filename, urls in DATASETS.items():
        path = download_file(filename, urls)
        df = pd.read_csv(path)
        print(f"  -> {filename}: {df.shape[0]} satır, {df.shape[1]} sütun")
        print(f"  -> Sütunlar: {list(df.columns)}\n")


if __name__ == "__main__":
    main()
