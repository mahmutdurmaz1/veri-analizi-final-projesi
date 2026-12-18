"""
Veri Analizi Final Projesi — Tüm Süreci Tek Komutla Çalıştırma Betiği
----------------------------------------------------------------------
Kullanım:
    python run_all.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "src/download_datasets.py",
    "src/regression_analysis.py",
    "src/classification_analysis.py",
    "src/generate_notebooks.py",
    "src/generate_report.py",
]


def main() -> None:
    for rel_script in SCRIPTS:
        script_path = ROOT / rel_script
        print(f"\n{'=' * 70}\nÇalıştırılıyor: {rel_script}\n{'=' * 70}")
        result = subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT))
        if result.returncode != 0:
            sys.exit(result.returncode)
    print("\nTüm adımlar başarıyla tamamlandı!")


if __name__ == "__main__":
    main()
