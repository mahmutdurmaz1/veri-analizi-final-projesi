"""
Veri Analizi Final Projesi - Bölüm 2: Sınıflandırma Modeli
==========================================================
Problem: Telekomünikasyon Müşteri Kaybı Tahmini (Customer Churn Prediction)
Veri Seti: IBM Telco Customer Churn Dataset (telco_churn.csv)
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "telco_churn.csv"
FIG_DIR = ROOT_DIR / "figures" / "classification"
RES_DIR = ROOT_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
})


def load_and_clean_data() -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(DATA_PATH)
    n_raw = len(raw_df)
    n_cols_raw = raw_df.shape[1]

    df = raw_df.copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # TotalCharges metin formatında ve yeni müşterilerde (tenure=0) boşluk içeriyor
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing_total_charges = int(df["TotalCharges"].isnull().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    n_duplicates = int(df.duplicated().sum())
    df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)

    churn_rate = float(df["Churn_Flag"].mean() * 100)
    contract_rates = (
        df.groupby("Contract")["Churn_Flag"].mean().mul(100).round(2).to_dict()
    )
    internet_rates = (
        df.groupby("InternetService")["Churn_Flag"].mean().mul(100).round(2).to_dict()
    )

    summary = {
        "n_raw": n_raw,
        "n_clean": len(df),
        "n_cols_raw": n_cols_raw,
        "n_features_after_drop_id": df.shape[1] - 2,
        "n_missing_total_charges": n_missing_total_charges,
        "n_duplicates": n_duplicates,
        "churn_yes_count": int(df["Churn_Flag"].sum()),
        "churn_no_count": int((df["Churn_Flag"] == 0).sum()),
        "churn_rate_pct": round(churn_rate, 2),
        "retain_rate_pct": round(100 - churn_rate, 2),
        "mean_tenure_churn": round(float(df.loc[df["Churn_Flag"] == 1, "tenure"].mean()), 2),
        "mean_tenure_retain": round(float(df.loc[df["Churn_Flag"] == 0, "tenure"].mean()), 2),
        "mean_monthly_churn": round(float(df.loc[df["Churn_Flag"] == 1, "MonthlyCharges"].mean()), 2),
        "mean_monthly_retain": round(float(df.loc[df["Churn_Flag"] == 0, "MonthlyCharges"].mean()), 2),
        "contract_churn_rates_pct": contract_rates,
        "internet_churn_rates_pct": internet_rates,
        "describe_numeric": df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2).to_dict(),
    }
    return df, summary


def create_eda_plots(df: pd.DataFrame) -> None:
    df_plot = df.copy()
    df_plot["Durum"] = df_plot["Churn"].map({"No": "Kalan Müşteri (No)", "Yes": "Ayrılan Müşteri (Yes)"})

    # 1. Hedef Sınıf Dağılımı
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    counts = df_plot["Durum"].value_counts()
    colors = ["#2E86C1", "#C0392B"]

    bars = axes[0].bar(counts.index, counts.values, color=colors, width=0.55, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        pct = val / len(df_plot) * 100
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 90,
                     f"{val:,}\n(%{pct:.1f})", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[0].set_title("Müşteri Kaybı (Churn) Sınıf Sayıları")
    axes[0].set_ylabel("Müşteri Sayısı")

    axes[1].pie(
        counts.values, labels=counts.index, autopct="%%%1.1f", startangle=90,
        colors=colors, explode=(0, 0.06), textprops={"fontsize": 10, "fontweight": "bold"},
        wedgeprops={"edgecolor": "white", "linewidth": 1.5}
    )
    axes[1].set_title("Sınıf Oranları (Dengesiz Veri Yapısı)")

    fig.suptitle("Keşifsel Veri Analizi: Hedef Değişken (Müşteri Kaybı / Churn)", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_class_distribution.png")
    plt.close(fig)

    # 2. Sayısal Değişkenlerin Churn Durumuna Göre Dağılımı
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    palette = {"Kalan Müşteri (No)": "#2E86C1", "Ayrılan Müşteri (Yes)": "#C0392B"}
    num_cols = [
        ("tenure", "Abonelik Süresi (Ay)"),
        ("MonthlyCharges", "Aylık Ücret ($)"),
        ("TotalCharges", "Toplam Ödeme ($)"),
    ]
    for ax, (col, label) in zip(axes, num_cols):
        sns.kdeplot(data=df_plot, x=col, hue="Durum", fill=True, common_norm=False,
                    palette=palette, alpha=0.45, linewidth=2.0, ax=ax)
        ax.set_title(f"{label} Dağılımı")
        ax.set_xlabel(label)
        ax.set_ylabel("Yoğunluk")

    fig.suptitle("Keşifsel Veri Analizi: Sayısal Özelliklerin Müşteri Kaybına Göre Karşılaştırması",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_numerical_vs_churn.png")
    plt.close(fig)

    # 3. Kategorik Değişkenlere Göre Müşteri Kayıp Oranları
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    cat_specs = [
        ("Contract", "Sözleşme Türüne Göre Churn Oranı", {
            "Month-to-month": "Aylık Sözleşme",
            "One year": "1 Yıllık",
            "Two year": "2 Yıllık",
        }),
        ("InternetService", "İnternet Hizmetine Göre Churn Oranı", {
            "Fiber optic": "Fiber Optik",
            "DSL": "DSL",
            "No": "İnternet Yok",
        }),
        ("PaymentMethod", "Ödeme Yöntemine Göre Churn Oranı", {
            "Electronic check": "Elektronik Çek",
            "Mailed check": "Posta Çeki",
            "Bank transfer (automatic)": "Otomatik Banka",
            "Credit card (automatic)": "Otomatik Kredi Kartı",
        }),
        ("TechSupport", "Teknik Destek Durumuna Göre Churn Oranı", {
            "No": "Teknik Destek Yok",
            "Yes": "Teknik Destek Var",
            "No internet service": "İnternet Yok",
        }),
    ]

    for ax, (col, title, mapping) in zip(axes.flat, cat_specs):
        rates = (
            df.groupby(col)["Churn_Flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )
        labels = [mapping.get(k, k) for k in rates.index]
        bar_colors = ["#C0392B" if v > 30 else ("#E67E22" if v > 18 else "#2E86C1") for v in rates.values]
        bars = ax.bar(labels, rates.values, color=bar_colors, edgecolor="white", width=0.58)
        for bar, val in zip(bars, rates.values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0,
                    f"%{val:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(rates.values) * 1.2)
        ax.set_title(title)
        ax.set_ylabel("Müşteri Kayıp Oranı (%)")
        ax.tick_params(axis="x", rotation=12)

    fig.suptitle("Keşifsel Veri Analizi: Kategorik Değişkenlere Göre Müşteri Kayıp Oranları",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_categorical_churn_rates.png")
    plt.close(fig)

    # 4. Abonelik Süresi × Sözleşme Türü Churn Isı Haritası + Korelasyon
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))

    df_hm = df.copy()
    df_hm["Abonelik Grubu"] = pd.cut(
        df_hm["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12 Ay", "13-24 Ay", "25-48 Ay", "49-72 Ay"]
    )
    df_hm["Sözleşme"] = df_hm["Contract"].map({
        "Month-to-month": "Aylık",
        "One year": "1 Yıllık",
        "Two year": "2 Yıllık",
    })
    pivot = df_hm.pivot_table(values="Churn_Flag", index="Abonelik Grubu", columns="Sözleşme", aggfunc="mean") * 100
    pivot = pivot[["Aylık", "1 Yıllık", "2 Yıllık"]]

    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.8,
                cbar_kws={"label": "Churn Oranı (%)"}, ax=axes[0])
    axes[0].set_title("Abonelik Süresi × Sözleşme Türü Churn Oranı (%)")
    axes[0].set_xlabel("Sözleşme Türü")
    axes[0].set_ylabel("Abonelik Süresi")

    corr_df = pd.DataFrame({
        "Abonelik (tenure)": df["tenure"],
        "Aylık Ücret": df["MonthlyCharges"],
        "Toplam Ödeme": df["TotalCharges"],
        "65+ Yaş": df["SeniorCitizen"],
        "Aylık Sözleşme": (df["Contract"] == "Month-to-month").astype(int),
        "Fiber Optik": (df["InternetService"] == "Fiber optic").astype(int),
        "Elektronik Çek": (df["PaymentMethod"] == "Electronic check").astype(int),
        "Churn (Hedef)": df["Churn_Flag"],
    })
    corr = corr_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, linewidths=0.6, ax=axes[1])
    axes[1].set_title("Önemli Özellikler Korelasyon Isı Haritası")

    fig.suptitle("Keşifsel Veri Analizi: Segment Bazlı Churn Riski ve Korelasyon Analizi",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_tenure_contract_heatmap.png")
    plt.close(fig)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.drop(columns=["Churn", "Churn_Flag"]).copy()

    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    data["num_addon_services"] = sum((data[c] == "Yes").astype(int) for c in addon_cols)
    data["avg_monthly_spend"] = data["TotalCharges"] / np.maximum(data["tenure"], 1)
    data["is_auto_pay"] = data["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    data["fiber_no_support"] = (
        (data["InternetService"] == "Fiber optic") & (data["TechSupport"] == "No")
    ).astype(int)
    return data


def train_and_evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    X = engineer_features(df)
    y = df["Churn_Flag"]

    num_cols = [
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
        "num_addon_services", "avg_monthly_spend", "is_auto_pay", "fiber_no_support"
    ]
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    base_models = {
        "KNN": KNeighborsClassifier(n_neighbors=19, weights="distance"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42),
        "SVM (RBF)": SVC(C=1.0, kernel="rbf", probability=True, random_state=42),
    }

    tuned_specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=42),
            {
                "model__C": [0.1, 0.5, 1.0, 3.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                "model__n_estimators": [200],
                "model__max_depth": [6, 10, 14],
                "model__min_samples_leaf": [5, 10],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "model__n_estimators": [120, 180],
                "model__learning_rate": [0.03, 0.06],
                "model__max_depth": [2, 3],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0, n_jobs=1),
            {
                "model__n_estimators": [120, 180],
                "model__learning_rate": [0.03, 0.06],
                "model__max_depth": [2, 3],
            },
        ),
    }

    results = []
    fitted_models = {}
    probas = {}
    best_params_log = {}

    for name, est in base_models.items():
        print(f"  -> Eğitiliyor: {name}")
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        fitted_models[name] = pipe
        probas[name] = y_prob
        results.append(_compute_clf_metrics(name, y_test, y_pred, y_prob, cv_scores))

    for name, (est, param_grid) in tuned_specs.items():
        print(f"  -> GridSearchCV ile eğitiliyor: {name}")
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=1)
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        cv_scores = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        fitted_models[name] = best_pipe
        probas[name] = y_prob
        best_params_log[name] = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
        results.append(_compute_clf_metrics(name, y_test, y_pred, y_prob, cv_scores))

    results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
    best_model_name = results_df.loc[0, "Model"]
    best_model = fitted_models[best_model_name]
    best_probs = probas[best_model_name]

    # En iyi model için F1-optimal eşik analizi
    thresholds = np.linspace(0.15, 0.75, 121)
    f1_scores = [f1_score(y_test, (best_probs >= t).astype(int)) for t in thresholds]
    best_thresh_idx = int(np.argmax(f1_scores))
    opt_threshold = float(thresholds[best_thresh_idx])
    y_pred_default = (best_probs >= 0.50).astype(int)
    y_pred_opt = (best_probs >= opt_threshold).astype(int)

    # Sonuç grafikleri
    _create_result_plots(
        results_df, best_model_name, best_model, probas, X_test, y_test, opt_threshold
    )

    # Permütasyon önemi
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc")
    perm_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False)

    extra = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model": best_model_name,
        "best_params": best_params_log,
        "default_threshold_metrics": {
            "threshold": 0.50,
            "accuracy": round(float(accuracy_score(y_test, y_pred_default)), 4),
            "precision": round(float(precision_score(y_test, y_pred_default)), 4),
            "recall": round(float(recall_score(y_test, y_pred_default)), 4),
            "f1": round(float(f1_score(y_test, y_pred_default)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred_default).tolist(),
        },
        "optimal_threshold_metrics": {
            "threshold": round(opt_threshold, 3),
            "accuracy": round(float(accuracy_score(y_test, y_pred_opt)), 4),
            "precision": round(float(precision_score(y_test, y_pred_opt)), 4),
            "recall": round(float(recall_score(y_test, y_pred_opt)), 4),
            "f1": round(float(f1_score(y_test, y_pred_opt)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred_opt).tolist(),
        },
        "classification_report_default": classification_report(
            y_test, y_pred_default, target_names=["Kalan (0)", "Ayrılan (1)"], output_dict=True
        ),
        "top_features_permutation": perm_df.head(10).round(4).to_dict(orient="records"),
    }
    return results_df, extra, fitted_models


def _compute_clf_metrics(
    name: str, y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray, cv_scores: np.ndarray
) -> dict:
    return {
        "Model": name,
        "CV_ROC_AUC_Mean": round(float(cv_scores.mean()), 4),
        "CV_ROC_AUC_Std": round(float(cv_scores.std()), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred)), 4),
        "Recall": round(float(recall_score(y_true, y_pred)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred)), 4),
    }


def _create_result_plots(
    results_df: pd.DataFrame,
    best_name: str,
    best_model: Pipeline,
    probas: dict[str, np.ndarray],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    opt_threshold: float,
) -> None:
    # 5. Model Performans Karşılaştırması
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    df_ord = results_df.sort_values("ROC_AUC", ascending=True)
    colors = ["#1E8449" if m == best_name else "#2E86C1" for m in df_ord["Model"]]

    for ax, col, title, xlim_low in [
        (axes[0], "ROC_AUC", "ROC-AUC Skoru", 0.65),
        (axes[1], "Accuracy", "Doğruluk (Accuracy)", 0.65),
        (axes[2], "F1_Score", "F1-Skoru (Pozitif Sınıf)", 0.40),
    ]:
        ax.barh(df_ord["Model"], df_ord[col], color=colors, edgecolor="white")
        for idx, val in enumerate(df_ord[col]):
            ax.text(val + 0.005, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
        ax.set_xlim(xlim_low, min(1.0, df_ord[col].max() + 0.08))
        ax.set_title(title)
        ax.set_xlabel(col)
        if ax != axes[0]:
            ax.set_yticklabels([])

    fig.suptitle(f"Sınıflandırma Modelleri Karşılaştırması (En İyi Model: {best_name})",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_model_comparison.png")
    plt.close(fig)

    # 6. ROC ve Precision-Recall Eğrileri
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    palette = sns.color_palette("tab10", len(results_df))

    for color, row in zip(palette, results_df.itertuples()):
        y_prob = probas[row.Model]
        lw = 2.6 if row.Model == best_name else 1.5
        alpha = 1.0 if row.Model == best_name else 0.78

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[0].plot(fpr, tpr, lw=lw, alpha=alpha, color=color,
                     label=f"{row.Model} (AUC = {row.ROC_AUC:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        axes[1].plot(rec, prec, lw=lw, alpha=alpha, color=color,
                     label=f"{row.Model} (AP = {row.PR_AUC:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, label="Rastgele Tahmin (0.50)")
    axes[0].set_title("ROC Eğrileri (Receiver Operating Characteristic)")
    axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[0].set_ylabel("Doğru Pozitif Oranı (TPR / Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    baseline_pr = y_test.mean()
    axes[1].axhline(baseline_pr, color="black", linestyle="--", lw=1.2,
                    label=f"Rastgele Temel Çizgi ({baseline_pr:.2f})")
    axes[1].set_title("Precision - Recall (PR) Eğrileri")
    axes[1].set_xlabel("Duyarlılık (Recall)")
    axes[1].set_ylabel("Kesinlik (Precision)")
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Sınıflandırma Modelleri ROC ve Precision-Recall Analizi (Test Seti)",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_roc_and_pr_curves.png")
    plt.close(fig)

    # 7. Karışıklık Matrisleri (Varsayılan 0.50 vs F1-Optimal Eşik)
    best_probs = probas[best_name]
    cm_def = confusion_matrix(y_test, (best_probs >= 0.50).astype(int))
    cm_opt = confusion_matrix(y_test, (best_probs >= opt_threshold).astype(int))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    labels = ["Kalan (0)", "Ayrılan (1)"]

    for ax, cm, title in [
        (axes[0], cm_def, f"Varsayılan Eşik (τ = 0.50)"),
        (axes[1], cm_opt, f"F1-Optimize Eşik (τ = {opt_threshold:.2f})"),
    ]:
        cm_pct = cm / cm.sum() * 100
        annot = np.array([[f"{cm[i, j]:,}\n(%{cm_pct[i, j]:.1f})" for j in range(2)] for i in range(2)])
        sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels,
                    annot_kws={"size": 12, "fontweight": "bold"}, linewidths=1.2, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    fig.suptitle(f"Karışıklık Matrisi (Confusion Matrix) — {best_name}", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_confusion_matrices.png")
    plt.close(fig)

    # 8. Eşik Değeri (Threshold) Optimizasyon Grafiği
    thresholds = np.linspace(0.10, 0.85, 151)
    precs, recs, f1s, accs = [], [], [], []
    for t in thresholds:
        preds = (best_probs >= t).astype(int)
        precs.append(precision_score(y_test, preds, zero_division=0))
        recs.append(recall_score(y_test, preds, zero_division=0))
        f1s.append(f1_score(y_test, preds, zero_division=0))
        accs.append(accuracy_score(y_test, preds))

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(thresholds, precs, label="Precision (Kesinlik)", color="#2E86C1", lw=2.2)
    ax.plot(thresholds, recs, label="Recall (Duyarlılık)", color="#E67E22", lw=2.2)
    ax.plot(thresholds, f1s, label="F1-Skoru", color="#1E8449", lw=2.6)
    ax.plot(thresholds, accs, label="Accuracy (Doğruluk)", color="#7D3C98", lw=1.8, linestyle="--")
    ax.axvline(0.50, color="#7F8C8D", linestyle=":", lw=1.6, label="Varsayılan Eşik (0.50)")
    ax.axvline(opt_threshold, color="#C0392B", linestyle="--", lw=1.8,
               label=f"F1-Optimal Eşik ({opt_threshold:.2f})")
    ax.set_title(f"Karar Eşiği Optimizasyonu — {best_name}")
    ax.set_xlabel("Olasılık Eşik Değeri (τ)")
    ax.set_ylabel("Metrik Değeri")
    ax.set_ylim(0.2, 1.02)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_threshold_analysis.png")
    plt.close(fig)

    # 9. Özellik Önemi (Permutation Importance - İlk 12)
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc")
    feature_tr = {
        "Contract": "Sözleşme Türü",
        "tenure": "Abonelik Süresi (Ay)",
        "InternetService": "İnternet Hizmeti",
        "MonthlyCharges": "Aylık Ücret",
        "TotalCharges": "Toplam Ödeme",
        "PaymentMethod": "Ödeme Yöntemi",
        "PaperlessBilling": "Kağıtsız Fatura",
        "OnlineSecurity": "Çevrimiçi Güvenlik",
        "TechSupport": "Teknik Destek",
        "MultipleLines": "Çoklu Hat",
        "fiber_no_support": "Fiber + Desteksiz",
        "avg_monthly_spend": "Ort. Aylık Harcama",
        "num_addon_services": "Ek Hizmet Sayısı",
        "StreamingMovies": "Film Akışı",
        "StreamingTV": "TV Akışı",
        "SeniorCitizen": "65+ Yaş",
        "Dependents": "Bakmakla Yükümlü",
        "is_auto_pay": "Otomatik Ödeme",
        "OnlineBackup": "Çevrimiçi Yedekleme",
        "Partner": "Eş Durumu",
        "PhoneService": "Telefon Hizmeti",
        "DeviceProtection": "Cihaz Koruması",
        "gender": "Cinsiyet",
    }
    perm_df = pd.DataFrame({
        "Özellik": [feature_tr.get(c, c) for c in X_test.columns],
        "Önem": perm.importances_mean,
        "Std": perm.importances_std,
    }).sort_values("Önem", ascending=False).head(12).sort_values("Önem", ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.barh(perm_df["Özellik"], perm_df["Önem"], xerr=perm_df["Std"],
            color="#1B4F72", ecolor="#7F8C8D", capsize=3, edgecolor="white")
    for idx, val in enumerate(perm_df["Önem"]):
        ax.text(max(val, 0) + 0.001, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    ax.set_title(f"En Önemli 12 Özellik (Permutation Importance — {best_name})")
    ax.set_xlabel("ROC-AUC Skorundaki Ortalama Düşüş (Yüksek = Daha Önemli)")
    ax.set_xlim(min(0, perm_df["Önem"].min() - 0.002), perm_df["Önem"].max() * 1.22)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_feature_importance.png")
    plt.close(fig)


def main() -> None:
    print("=== SINIFLANDIRMA ANALİZİ BAŞLATILIYOR ===")
    df, summary = load_and_clean_data()
    print(f"Veri yüklendi: {summary['n_raw']} kayıt, Churn oranı: %{summary['churn_rate_pct']}")

    print("EDA grafikleri oluşturuluyor...")
    create_eda_plots(df)

    print("Modeller eğitiliyor ve değerlendiriliyor...")
    results_df, extra, _ = train_and_evaluate(df)
    print("\nSınıflandırma Model Sonuçları:")
    print(results_df.to_string(index=False))

    results_df.to_csv(RES_DIR / "classification_comparison.csv", index=False)
    payload = {
        "dataset_summary": summary,
        "training_info": extra,
        "results": results_df.to_dict(orient="records"),
    }
    (RES_DIR / "classification_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nEn İyi Model: {extra['best_model']}")
    print(f"F1-Optimal Eşik: {extra['optimal_threshold_metrics']['threshold']} "
          f"(F1={extra['optimal_threshold_metrics']['f1']}, Recall={extra['optimal_threshold_metrics']['recall']})")
    print("=== SINIFLANDIRMA ANALİZİ TAMAMLANDI ===")


if __name__ == "__main__":
    main()
