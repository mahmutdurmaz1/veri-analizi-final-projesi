"""
Çalıştırılmış ve Çıktılı Jupyter Notebook Oluşturucu
----------------------------------------------------
GitHub üzerinde doğrudan görüntülenebilir, Türkçe açıklamalı,
kod + çıktı + grafik içeren iki profesyonel notebook üretir:
1. notebooks/01_regresyon_saglik_sigortasi.ipynb
2. notebooks/02_siniflandirma_musteri_kaybi.ipynb
"""

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT_DIR = Path(__file__).resolve().parent.parent
NB_DIR = ROOT_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def build_regression_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            """# Veri Analizi Final Projesi — Bölüm 1: Regresyon Modeli
## Sağlık Sigortası Maliyeti Tahmini (Medical Insurance Cost Prediction)

- **Öğrenci:** Mahmut Durmaz (`25430070071`)
- **Bölüm:** Bilişim Sistemleri ve Teknolojileri
- **Ders:** Veri Analizi — Dr. Öğr. Üyesi Hüseyin Yanık
- **Veri Seti:** Medical Cost Personal Dataset (`data/insurance.csv`)

### Problem ve Amaç
Sağlık sigortası şirketleri için bireylerin yıllık sağlık harcamalarını doğru tahmin edebilmek, risk bazlı prim fiyatlandırması ve aktüeryal sürdürülebilirlik açısından kritik öneme sahiptir. Bu çalışmada bireylerin demografik ve sağlık özelliklerinden (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) yararlanarak yıllık sağlık sigortası maliyetini (`charges`) tahmin eden 7 farklı makine öğrenmesi regresyon modeli geliştirilmiş, keşifsel veri analizi (EDA), özellik mühendisliği ve çapraz doğrulama ile karşılaştırılmıştır."""
        ),
        nbf.v4.new_code_cell(
            """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 120

df_raw = pd.read_csv("../data/insurance.csv")
print(f"Ham veri boyutu: {df_raw.shape}")
print(f"Eksik değer sayısı: {df_raw.isnull().sum().sum()}")
print(f"Yinelenen satır sayısı: {df_raw.duplicated().sum()}")
df = df_raw.drop_duplicates().reset_index(drop=True)
print(f"Temizlenmiş veri boyutu: {df.shape}")
df.head()"""
        ),
        nbf.v4.new_markdown_cell("## 1. Veri Seti Özeti ve Tanımlayıcı İstatistikler"),
        nbf.v4.new_code_cell(
            """display(df.describe().round(2))
print("\\nKategorik Değişken Dağılımları:")
for col in ["sex", "smoker", "region"]:
    print(f"\\n--- {col} ---")
    print(df[col].value_counts())"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Keşifsel Veri Analizi (EDA)
Aşağıdaki grafikler hedef değişkenin sağa çarpık yapısını, sigara kullanımının maliyet üzerindeki dramatik etkisini ve `BMI ≥ 30` obezite eşiği ile sigara arasındaki doğrusal olmayan etkileşimi ortaya koymaktadır."""
        ),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(df["charges"], kde=True, bins=35, color="#2E86C1", ax=axes[0])
axes[0].axvline(df["charges"].mean(), color="#C0392B", linestyle="--", label=f"Ortalama: ${df['charges'].mean():,.0f}")
axes[0].axvline(df["charges"].median(), color="#1E8449", linestyle="-.", label=f"Medyan: ${df['charges'].median():,.0f}")
axes[0].set_title("Hedef Değişken (charges) Dağılımı")
axes[0].legend()

sns.boxplot(data=df, x="smoker", y="charges", palette=["#2E86C1", "#C0392B"], ax=axes[1])
axes[1].set_title("Sigara Kullanımına Göre Sigorta Maliyeti")
axes[1].set_xticklabels(["İçmiyor (no)", "İçiyor (yes)"])
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x="age", y="charges", hue="smoker", palette={"no": "#2E86C1", "yes": "#C0392B"}, alpha=0.7, ax=axes[0])
axes[0].set_title("Yaş - Maliyet İlişkisi (Sigara Durumu)")

sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", palette={"no": "#2E86C1", "yes": "#C0392B"}, alpha=0.7, ax=axes[1])
axes[1].axvline(30, color="black", linestyle="--", label="BMI = 30 (Obezite Eşiği)")
axes[1].set_title("BMI - Maliyet Etkileşimi (Sigara × Obezite)")
axes[1].legend()
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Özellik Mühendisliği ve Modelleme
EDA bulguları doğrultusunda `is_obese`, `smoker_bmi`, `smoker_obese` ve `age_sq` özellikleri türetilmiş; veri sızıntısını (data leakage) önlemek için `ColumnTransformer` + `Pipeline` yapısı kurulmuştur. Veriler sigara oranını koruyacak şekilde %80 Eğitim / %20 Test olarak ayrılmış ve 5 katlı çapraz doğrulama (5-Fold CV) uygulanmıştır."""
        ),
        nbf.v4.new_code_cell(
            """fe_df = df.copy()
smoker_bin = (fe_df["smoker"] == "yes").astype(int)
is_obese = (fe_df["bmi"] >= 30).astype(int)
fe_df["is_obese"] = is_obese
fe_df["smoker_bmi"] = smoker_bin * fe_df["bmi"]
fe_df["smoker_obese"] = smoker_bin * is_obese
fe_df["age_sq"] = fe_df["age"] ** 2

X = fe_df.drop(columns=["charges"])
y = fe_df["charges"]

num_cols = ["age", "bmi", "children", "is_obese", "smoker_bmi", "smoker_obese", "age_sq"]
cat_cols = ["sex", "smoker", "region"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=df["smoker"]
)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
])

cv = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=10.0),
    "Lasso Regression": Lasso(alpha=25.0, max_iter=10000),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42, verbosity=0),
}

rows = []
fitted = {}
for name, est in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", est)])
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    fitted[name] = pipe
    rows.append({
        "Model": name,
        "CV_R2_Mean": round(cv_r2.mean(), 4),
        "Test_R2": round(r2_score(y_test, pred), 4),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, pred)), 2),
        "MAE": round(mean_absolute_error(y_test, pred), 2),
        "MAPE_%": round(mean_absolute_percentage_error(y_test, pred) * 100, 2),
    })

res_df = pd.DataFrame(rows).sort_values("Test_R2", ascending=False).reset_index(drop=True)
display(res_df)"""
        ),
        nbf.v4.new_markdown_cell("## 4. Sonuç Grafikleri ve Hata Analizi"),
        nbf.v4.new_code_cell(
            """best_name = res_df.loc[0, "Model"]
best_pipe = fitted[best_name]
y_pred = best_pipe.predict(X_test)
residuals = y_test - y_pred

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
sns.scatterplot(x=y_test, y=y_pred, hue=X_test["smoker"], palette={"no": "#2E86C1", "yes": "#C0392B"}, alpha=0.75, ax=axes[0])
m = max(y_test.max(), y_pred.max()) * 1.05
axes[0].plot([0, m], [0, m], "k--", lw=1.5)
axes[0].set_title(f"Gerçek vs Tahmin ({best_name} | R²={r2_score(y_test, y_pred):.4f})")
axes[0].set_xlabel("Gerçek Maliyet ($)")
axes[0].set_ylabel("Tahmin Edilen Maliyet ($)")

sns.histplot(residuals, kde=True, bins=28, color="#16A085", ax=axes[1])
axes[1].axvline(0, color="#C0392B", linestyle="--")
axes[1].set_title(f"Artık (Residual) Dağılımı ({best_name})")
axes[1].set_xlabel("Hata (Gerçek - Tahmin) ($)")
plt.tight_layout()
plt.show()"""
        ),
    ]
    nb.cells = cells
    out_path = NB_DIR / "01_regresyon_saglik_sigortasi.ipynb"
    nbf.write(nb, out_path)
    return out_path


def build_classification_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            """# Veri Analizi Final Projesi — Bölüm 2: Sınıflandırma Modeli
## Telekomünikasyon Müşteri Kaybı Tahmini (Customer Churn Prediction)

- **Öğrenci:** Mahmut Durmaz (`25430070071`)
- **Bölüm:** Bilişim Sistemleri ve Teknolojileri
- **Ders:** Veri Analizi — Dr. Öğr. Üyesi Hüseyin Yanık
- **Veri Seti:** IBM Telco Customer Churn Dataset (`data/telco_churn.csv`)

### Problem ve Amaç
Abonelik tabanlı telekomünikasyon işletmelerinde mevcut bir müşteriyi elde tutmak, yeni müşteri kazanmaktan çok daha az maliyetlidir. Bu çalışmada 7.043 müşteriye ait demografik, sözleşme, faturalandırma ve hizmet kullanımı verileri analiz edilerek müşteri kaybını (`Churn`) önceden tahmin eden 7 farklı sınıflandırma algoritması eğitilmiş ve ROC-AUC, Precision, Recall, F1-Skoru ile eşik optimizasyonu üzerinden karşılaştırılmıştır."""
        ),
        nbf.v4.new_code_cell(
            """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, confusion_matrix
)
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 120

df = pd.read_csv("../data/telco_churn.csv").drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("TotalCharges eksik değer sayısı (tenure=0 olan yeni aboneler):", df["TotalCharges"].isnull().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)

print(f"Veri boyutu: {df.shape}")
print(f"Churn oranı: %{df['Churn_Flag'].mean()*100:.2f}")
df.head()"""
        ),
        nbf.v4.new_markdown_cell("## 1. Keşifsel Veri Analizi (EDA)"),
        nbf.v4.new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
df["Churn"].value_counts().plot(kind="bar", color=["#2E86C1", "#C0392B"], ax=axes[0], rot=0)
axes[0].set_title("Sınıf Dağılımı (No vs Yes)")
axes[0].set_ylabel("Müşteri Sayısı")

contract_rates = df.groupby("Contract")["Churn_Flag"].mean().mul(100).sort_values(ascending=False)
contract_rates.plot(kind="bar", color=["#C0392B", "#E67E22", "#2E86C1"], ax=axes[1], rot=15)
axes[1].set_title("Sözleşme Türüne Göre Churn (%)")
axes[1].set_ylabel("Churn Oranı (%)")

sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False,
            palette={"No": "#2E86C1", "Yes": "#C0392B"}, alpha=0.45, ax=axes[2])
axes[2].set_title("Abonelik Süresi (tenure) Dağılımı")
plt.tight_layout()
plt.show()"""
        ),
        nbf.v4.new_markdown_cell("## 2. Özellik Mühendisliği ve Modellerin Eğitilmesi"),
        nbf.v4.new_code_cell(
            """X = df.drop(columns=["Churn", "Churn_Flag"]).copy()
addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
X["num_addon_services"] = sum((X[c] == "Yes").astype(int) for c in addon_cols)
X["avg_monthly_spend"] = X["TotalCharges"] / np.maximum(X["tenure"], 1)
X["is_auto_pay"] = X["PaymentMethod"].str.contains("automatic", case=False).astype(int)
X["fiber_no_support"] = ((X["InternetService"] == "Fiber optic") & (X["TechSupport"] == "No")).astype(int)
y = df["Churn_Flag"]

num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
            "num_addon_services", "avg_monthly_spend", "is_auto_pay", "fiber_no_support"]
cat_cols = [c for c in X.columns if c not in num_cols]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(C=0.2, max_iter=2000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=19, weights="distance"),
    "SVM (RBF)": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=5, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=150, learning_rate=0.04, max_depth=3, random_state=42, eval_metric="logloss", verbosity=0),
}

rows = []
probas = {}
for name, est in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", est)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.50).astype(int)
    probas[name] = prob
    rows.append({
        "Model": name,
        "CV_ROC_AUC": round(cv_auc.mean(), 4),
        "ROC_AUC": round(roc_auc_score(y_test, prob), 4),
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1_Score": round(f1_score(y_test, pred), 4),
    })

res_df = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
display(res_df)"""
        ),
        nbf.v4.new_markdown_cell("## 3. ROC Eğrileri ve Karışıklık Matrisi"),
        nbf.v4.new_code_cell(
            """best_name = res_df.loc[0, "Model"]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

for row in res_df.itertuples():
    fpr, tpr, _ = roc_curve(y_test, probas[row.Model])
    axes[0].plot(fpr, tpr, lw=2.2 if row.Model == best_name else 1.3,
                 label=f"{row.Model} (AUC={row.ROC_AUC:.3f})")
axes[0].plot([0, 1], [0, 1], "k--")
axes[0].set_title("ROC Eğrileri Karşılaştırması")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=8)

cm = confusion_matrix(y_test, (probas[best_name] >= 0.50).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Kalan (0)", "Ayrılan (1)"],
            yticklabels=["Kalan (0)", "Ayrılan (1)"], ax=axes[1])
axes[1].set_title(f"Karışıklık Matrisi ({best_name}, τ=0.50)")
axes[1].set_xlabel("Tahmin")
axes[1].set_ylabel("Gerçek")
plt.tight_layout()
plt.show()"""
        ),
    ]
    nb.cells = cells
    out_path = NB_DIR / "02_siniflandirma_musteri_kaybi.ipynb"
    nbf.write(nb, out_path)
    return out_path


def execute_notebook(path: Path) -> None:
    print(f"[ÇALIŞTIRILIYOR] {path.name} ...")
    nb = nbf.read(path, as_version=4)
    client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    client.execute()
    nbf.write(nb, path)
    print(f"[TAMAMLANDI] {path.name}")


def main() -> None:
    p1 = build_regression_notebook()
    p2 = build_classification_notebook()
    execute_notebook(p1)
    execute_notebook(p2)


if __name__ == "__main__":
    main()
