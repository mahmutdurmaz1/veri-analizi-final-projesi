"""
Veri Analizi Final Projesi - Bölüm 1: Regresyon Modeli
======================================================
Problem: Sağlık Sigortası Maliyeti Tahmini (Medical Insurance Cost Prediction)
Veri Seti: Medical Cost Personal Dataset (insurance.csv)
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

warnings.filterwarnings("ignore")

# Yollar
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "insurance.csv"
FIG_DIR = ROOT_DIR / "figures" / "regression"
RES_DIR = ROOT_DIR / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Grafik teması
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

PALETTE_MAIN = ["#1B4F72", "#2E86C1", "#E67E22", "#C0392B", "#1E8449", "#7D3C98", "#16A085"]


def load_and_clean_data() -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(DATA_PATH)
    n_raw = len(raw_df)
    n_missing = int(raw_df.isnull().sum().sum())
    n_duplicates = int(raw_df.duplicated().sum())

    df = raw_df.drop_duplicates().reset_index(drop=True)

    # Aykırı değer analizi (IQR yöntemi - charges)
    q1 = df["charges"].quantile(0.25)
    q3 = df["charges"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    n_outliers_charges = int((df["charges"] > upper_bound).sum())

    summary = {
        "n_raw": n_raw,
        "n_clean": len(df),
        "n_features_raw": raw_df.shape[1] - 1,
        "n_missing": n_missing,
        "n_duplicates_removed": n_duplicates,
        "charges_mean": float(df["charges"].mean()),
        "charges_median": float(df["charges"].median()),
        "charges_std": float(df["charges"].std()),
        "charges_min": float(df["charges"].min()),
        "charges_max": float(df["charges"].max()),
        "charges_skew": float(df["charges"].skew()),
        "charges_iqr_upper": float(upper_bound),
        "charges_n_outliers": n_outliers_charges,
        "smoker_yes_pct": float((df["smoker"] == "yes").mean() * 100),
        "smoker_mean_charges": float(df.loc[df["smoker"] == "yes", "charges"].mean()),
        "nonsmoker_mean_charges": float(df.loc[df["smoker"] == "no", "charges"].mean()),
        "obese_smoker_mean_charges": float(
            df.loc[(df["smoker"] == "yes") & (df["bmi"] >= 30), "charges"].mean()
        ),
        "nonobese_smoker_mean_charges": float(
            df.loc[(df["smoker"] == "yes") & (df["bmi"] < 30), "charges"].mean()
        ),
        "age_mean": float(df["age"].mean()),
        "bmi_mean": float(df["bmi"].mean()),
        "children_mean": float(df["children"].mean()),
        "describe": df.describe().round(2).to_dict(),
    }
    return df, summary


def create_eda_plots(df: pd.DataFrame) -> None:
    # 1. Hedef Değişken (charges) Dağılımı
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.histplot(df["charges"], kde=True, bins=35, color="#2E86C1", edgecolor="white", ax=axes[0])
    axes[0].axvline(df["charges"].mean(), color="#C0392B", linestyle="--", lw=1.8,
                    label=f"Ortalama: ${df['charges'].mean():,.0f}")
    axes[0].axvline(df["charges"].median(), color="#1E8449", linestyle="-.", lw=1.8,
                    label=f"Medyan: ${df['charges'].median():,.0f}")
    axes[0].set_title("Sigorta Maliyeti (charges) Dağılımı")
    axes[0].set_xlabel("Yıllık Maliyet ($)")
    axes[0].set_ylabel("Frekans")
    axes[0].legend(frameon=True, fontsize=9)

    sns.boxplot(x=df["charges"], color="#5DADE2", ax=axes[1], flierprops={"marker": "o", "markersize": 4, "alpha": 0.5})
    axes[1].set_title("Maliyet Kutu Grafiği (Aykırı Değerler)")
    axes[1].set_xlabel("Yıllık Maliyet ($)")

    sns.histplot(np.log1p(df["charges"]), kde=True, bins=35, color="#16A085", edgecolor="white", ax=axes[2])
    axes[2].set_title("Logaritmik Dönüşüm Sonrası Dağılım")
    axes[2].set_xlabel("log(1 + charges)")
    axes[2].set_ylabel("Frekans")

    fig.suptitle("Keşifsel Veri Analizi: Hedef Değişken (Sağlık Sigortası Maliyeti)", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "01_target_distribution.png")
    plt.close(fig)

    # 2. Sayısal Değişkenlerin Dağılımları
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    num_info = [
        ("age", "Yaş (age)", "#1B4F72", 20),
        ("bmi", "Vücut Kitle İndeksi (bmi)", "#E67E22", 28),
        ("children", "Bakmakla Yükümlü Çocuk Sayısı", "#1E8449", 6),
    ]
    for ax, (col, label, color, bins) in zip(axes, num_info):
        if col == "children":
            counts = df[col].value_counts().sort_index()
            sns.barplot(x=counts.index, y=counts.values, color=color, ax=ax)
            for idx, val in enumerate(counts.values):
                ax.text(idx, val + 10, str(val), ha="center", fontsize=9, fontweight="bold")
        else:
            sns.histplot(df[col], kde=True, bins=bins, color=color, edgecolor="white", ax=ax)
            ax.axvline(df[col].mean(), color="#C0392B", linestyle="--", lw=1.6,
                       label=f"Ort: {df[col].mean():.1f}")
            ax.legend(fontsize=9)
        ax.set_title(label)
        ax.set_xlabel(label)
        ax.set_ylabel("Kişi Sayısı")

    fig.suptitle("Keşifsel Veri Analizi: Sayısal Değişken Dağılımları", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "02_numerical_distributions.png")
    plt.close(fig)

    # 3. Kategorik Değişkenlere Göre Sigorta Maliyeti
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    df_plot = df.copy()
    df_plot["Sigara"] = df_plot["smoker"].map({"no": "İçmiyor", "yes": "İçiyor"})
    df_plot["Cinsiyet"] = df_plot["sex"].map({"female": "Kadın", "male": "Erkek"})
    df_plot["Bölge"] = df_plot["region"].map({
        "northeast": "Kuzeydoğu",
        "northwest": "Kuzeybatı",
        "southeast": "Güneydoğu",
        "southwest": "Güneybatı",
    })

    sns.boxplot(data=df_plot, x="Sigara", y="charges", palette=["#2E86C1", "#C0392B"], ax=axes[0])
    axes[0].set_title("Sigara Kullanımına Göre Maliyet")
    axes[0].set_xlabel("Sigara Durumu")
    axes[0].set_ylabel("Yıllık Maliyet ($)")

    sns.boxplot(data=df_plot, x="Cinsiyet", y="charges", palette=["#8E44AD", "#16A085"], ax=axes[1])
    axes[1].set_title("Cinsiyete Göre Maliyet")
    axes[1].set_xlabel("Cinsiyet")
    axes[1].set_ylabel("")

    sns.boxplot(data=df_plot, x="Bölge", y="charges", palette="Blues", ax=axes[2])
    axes[2].set_title("Bölgeye Göre Maliyet")
    axes[2].set_xlabel("Coğrafi Bölge")
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle("Keşifsel Veri Analizi: Kategorik Değişkenlerin Maliyete Etkisi", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "03_categorical_vs_charges.png")
    plt.close(fig)

    # 4. Etkileşim Analizi: Yaş & BMI x Sigara
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    palette_smoker = {"İçmiyor": "#2E86C1", "İçiyor": "#C0392B"}

    sns.scatterplot(
        data=df_plot, x="age", y="charges", hue="Sigara",
        palette=palette_smoker, alpha=0.72, s=48, edgecolor="white", linewidth=0.4, ax=axes[0]
    )
    axes[0].set_title("Yaş - Maliyet İlişkisi (Sigara Durumuna Göre)")
    axes[0].set_xlabel("Yaş")
    axes[0].set_ylabel("Yıllık Maliyet ($)")
    axes[0].legend(title="Sigara", frameon=True)

    sns.scatterplot(
        data=df_plot, x="bmi", y="charges", hue="Sigara",
        palette=palette_smoker, alpha=0.72, s=48, edgecolor="white", linewidth=0.4, ax=axes[1]
    )
    axes[1].axvline(30, color="#34495E", linestyle="--", lw=1.6, label="Obezite Eşiği (BMI = 30)")
    axes[1].set_title("Vücut Kitle İndeksi (BMI) - Maliyet Etkileşimi")
    axes[1].set_xlabel("BMI (kg/m²)")
    axes[1].set_ylabel("Yıllık Maliyet ($)")
    axes[1].legend(title="Sigara / Eşik", frameon=True)

    fig.suptitle("Doğrusal Olmayan Etkileşim: Sigara Kullanımı × Yaş ve Obezite", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_smoker_age_bmi_interaction.png")
    plt.close(fig)

    # 5. Korelasyon Isı Haritası
    corr_df = pd.DataFrame({
        "Yaş (age)": df["age"],
        "BMI": df["bmi"],
        "Çocuk Sayısı": df["children"],
        "Sigara (Evet=1)": (df["smoker"] == "yes").astype(int),
        "Cinsiyet (Erkek=1)": (df["sex"] == "male").astype(int),
        "Obezite (BMI>=30)": (df["bmi"] >= 30).astype(int),
        "Sigara × BMI": (df["smoker"] == "yes").astype(int) * df["bmi"],
        "Maliyet (charges)": df["charges"],
    })
    corr = corr_df.corr()

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.7, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Regresyon Veri Seti Korelasyon Matrisi Isı Haritası", pad=14)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_correlation_heatmap.png")
    plt.close(fig)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    smoker_bin = (data["smoker"] == "yes").astype(int)
    is_obese = (data["bmi"] >= 30).astype(int)
    data["is_obese"] = is_obese
    data["smoker_bmi"] = smoker_bin * data["bmi"]
    data["smoker_obese"] = smoker_bin * is_obese
    data["age_sq"] = data["age"] ** 2
    return data


def train_and_evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    fe_df = engineer_features(df)
    X = fe_df.drop(columns=["charges"])
    y = fe_df["charges"]

    num_cols = ["age", "bmi", "children", "is_obese", "smoker_bmi", "smoker_obese", "age_sq"]
    cat_cols = ["sex", "smoker", "region"]

    # Smoker oranını koruyarak %80 Eğitim / %20 Test bölme
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=df["smoker"]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # 1-4: Temel ve Düzenlileştirilmiş Modeller
    base_models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Lasso Regression": Lasso(alpha=25.0, max_iter=10000),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=42),
    }

    # 5-7: GridSearchCV ile Optimize Edilen Topluluk (Ensemble) Modelleri
    tuned_specs = {
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=1),
            {
                "model__n_estimators": [200, 350],
                "model__max_depth": [5, 8, 12],
                "model__min_samples_leaf": [3, 6],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__max_depth": [2, 3, 4],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=42, objective="reg:squarederror", verbosity=0, n_jobs=1),
            {
                "model__n_estimators": [100, 180],
                "model__learning_rate": [0.03, 0.08],
                "model__max_depth": [2, 3],
            },
        ),
    }

    results = []
    fitted_models = {}
    best_params_log = {}

    for name, est in base_models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        fitted_models[name] = pipe
        results.append(_compute_reg_metrics(name, y_test, y_pred, cv_scores, X_test.shape[1]))

    for name, (est, param_grid) in tuned_specs.items():
        pipe = Pipeline([("prep", preprocessor), ("model", est)])
        grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="r2", n_jobs=1)
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        cv_scores = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="r2")
        y_pred = best_pipe.predict(X_test)
        fitted_models[name] = best_pipe
        best_params_log[name] = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
        results.append(_compute_reg_metrics(name, y_test, y_pred, cv_scores, X_test.shape[1]))

    results_df = pd.DataFrame(results).sort_values("Test_R2", ascending=False).reset_index(drop=True)
    best_model_name = results_df.loc[0, "Model"]
    best_model = fitted_models[best_model_name]

    # Sonuç grafikleri
    _create_result_plots(results_df, best_model_name, best_model, fitted_models["Linear Regression"], X_test, y_test)

    # Permütasyon önemi
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=20, random_state=42, scoring="r2")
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
        "top_features_permutation": perm_df.round(4).to_dict(orient="records"),
    }
    return results_df, extra, fitted_models


def _compute_reg_metrics(name: str, y_true: pd.Series, y_pred: np.ndarray, cv_scores: np.ndarray, n_features: int) -> dict:
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj_r2 = float(1 - (1 - r2) * (n - 1) / (n - n_features - 1))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
    return {
        "Model": name,
        "CV_R2_Mean": round(float(cv_scores.mean()), 4),
        "CV_R2_Std": round(float(cv_scores.std()), 4),
        "Test_R2": round(r2, 4),
        "Adj_R2": round(adj_r2, 4),
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "MAPE_Pct": round(mape, 2),
    }


def _create_result_plots(
    results_df: pd.DataFrame,
    best_name: str,
    best_model: Pipeline,
    linear_model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    # 6. Model Karşılaştırma Grafiği
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    df_ord = results_df.sort_values("Test_R2", ascending=True)
    colors = ["#1E8449" if m == best_name else "#2E86C1" for m in df_ord["Model"]]

    axes[0].barh(df_ord["Model"], df_ord["Test_R2"], color=colors, edgecolor="white")
    for idx, (val, cv_m) in enumerate(zip(df_ord["Test_R2"], df_ord["CV_R2_Mean"])):
        axes[0].text(val + 0.003, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    axes[0].set_xlim(min(df_ord["Test_R2"].min() - 0.05, 0.75), 1.0)
    axes[0].set_title("Test R² Skoru (Yüksek Daha İyi)")
    axes[0].set_xlabel("R²")

    axes[1].barh(df_ord["Model"], df_ord["RMSE"], color=colors, edgecolor="white")
    for idx, val in enumerate(df_ord["RMSE"]):
        axes[1].text(val + 60, idx, f"${val:,.0f}", va="center", fontsize=9, fontweight="bold")
    axes[1].set_xlim(0, df_ord["RMSE"].max() * 1.18)
    axes[1].set_title("RMSE - Kök Ortalama Kare Hata (Düşük Daha İyi)")
    axes[1].set_xlabel("RMSE ($)")
    axes[1].set_yticklabels([])

    axes[2].barh(df_ord["Model"], df_ord["MAE"], color=colors, edgecolor="white")
    for idx, val in enumerate(df_ord["MAE"]):
        axes[2].text(val + 50, idx, f"${val:,.0f}", va="center", fontsize=9, fontweight="bold")
    axes[2].set_xlim(0, df_ord["MAE"].max() * 1.18)
    axes[2].set_title("MAE - Ortalama Mutlak Hata (Düşük Daha İyi)")
    axes[2].set_xlabel("MAE ($)")
    axes[2].set_yticklabels([])

    fig.suptitle(f"Regresyon Modelleri Performans Karşılaştırması (En İyi Model: {best_name})",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "06_model_comparison.png")
    plt.close(fig)

    # 7. Gerçek vs Tahmin Grafiği (En İyi Model vs Linear Regression)
    y_pred_best = best_model.predict(X_test)
    y_pred_lin = linear_model.predict(X_test)
    smoker_labels = X_test["smoker"].map({"no": "Sigara İçmiyor", "yes": "Sigara İçiyor"})

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    max_val = max(y_test.max(), y_pred_best.max(), y_pred_lin.max()) * 1.05

    for ax, preds, title in [
        (axes[0], y_pred_lin, "Linear Regression (Referans Model)"),
        (axes[1], y_pred_best, f"{best_name} (En İyi Model)"),
    ]:
        sns.scatterplot(
            x=y_test, y=preds, hue=smoker_labels,
            palette={"Sigara İçmiyor": "#2E86C1", "Sigara İçiyor": "#C0392B"},
            alpha=0.75, s=55, edgecolor="white", linewidth=0.5, ax=ax
        )
        ax.plot([0, max_val], [0, max_val], "k--", lw=1.6, label="Mükemmel Tahmin (y = x)")
        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        ax.text(
            0.04, 0.80,
            f"R² = {r2:.4f}\nRMSE = ${rmse:,.0f}\nMAE = ${mae:,.0f}",
            transform=ax.transAxes,
            fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9F9", edgecolor="#BDC3C7"),
        )
        ax.set_title(title)
        ax.set_xlabel("Gerçek Maliyet ($)")
        ax.set_ylabel("Tahmin Edilen Maliyet ($)")
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.legend(loc="lower right", frameon=True, fontsize=9)

    fig.suptitle("Gerçek ve Tahmin Edilen Değerlerin Karşılaştırılması (Test Seti)", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "07_actual_vs_predicted.png")
    plt.close(fig)

    # 8. Hata (Artık / Residual) Analizi
    residuals = y_test - y_pred_best
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    axes[0].scatter(y_pred_best, residuals, alpha=0.65, color="#2E86C1", edgecolor="white", s=45)
    axes[0].axhline(0, color="#C0392B", linestyle="--", lw=1.8)
    axes[0].set_title("Artıklar vs Tahmin Edilen Değerler")
    axes[0].set_xlabel("Tahmin Edilen Maliyet ($)")
    axes[0].set_ylabel("Artık (Gerçek - Tahmin) ($)")

    sns.histplot(residuals, kde=True, bins=30, color="#16A085", edgecolor="white", ax=axes[1])
    axes[1].axvline(0, color="#C0392B", linestyle="--", lw=1.6)
    axes[1].set_title("Artıkların Dağılımı")
    axes[1].set_xlabel("Artık ($)")
    axes[1].set_ylabel("Frekans")

    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].get_lines()[0].set_markerfacecolor("#2E86C1")
    axes[2].get_lines()[0].set_markeredgecolor("white")
    axes[2].get_lines()[0].set_markersize(5)
    axes[2].get_lines()[1].set_color("#C0392B")
    axes[2].set_title("Artıklar Normal Q-Q Grafiği")
    axes[2].set_xlabel("Teorik Kantiller")
    axes[2].set_ylabel("Gözlenen Artıklar")

    fig.suptitle(f"Artık (Residual) Analizi — {best_name}", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "08_residual_analysis.png")
    plt.close(fig)

    # 9. Özellik Önemi (Permutation Importance)
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=25, random_state=42, scoring="r2")
    feature_tr = {
        "smoker_obese": "Sigara × Obezite",
        "smoker_bmi": "Sigara × BMI",
        "smoker": "Sigara Kullanımı",
        "age": "Yaş",
        "age_sq": "Yaş² (Doğrusal Olmayan)",
        "bmi": "Vücut Kitle İndeksi (BMI)",
        "children": "Çocuk Sayısı",
        "is_obese": "Obezite (BMI ≥ 30)",
        "region": "Coğrafi Bölge",
        "sex": "Cinsiyet",
    }
    perm_df = pd.DataFrame({
        "Özellik": [feature_tr.get(c, c) for c in X_test.columns],
        "Önem": perm.importances_mean,
        "Std": perm.importances_std,
    }).sort_values("Önem", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(perm_df["Özellik"], perm_df["Önem"], xerr=perm_df["Std"],
            color="#1B4F72", ecolor="#7F8C8D", capsize=3, edgecolor="white")
    for idx, val in enumerate(perm_df["Önem"]):
        ax.text(max(val, 0) + 0.015, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    ax.set_title(f"Özellik Önemi (Permutation Importance — {best_name})")
    ax.set_xlabel("R² Skorundaki Ortalama Düşüş (Yüksek = Daha Önemli)")
    ax.set_xlim(0, perm_df["Önem"].max() * 1.2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "09_feature_importance.png")
    plt.close(fig)


def main() -> None:
    print("=== REGRESYON ANALİZİ BAŞLATILIYOR ===")
    df, summary = load_and_clean_data()
    print(f"Veri yüklendi: {summary['n_raw']} ham kayıt -> {summary['n_clean']} temiz kayıt.")

    print("EDA grafikleri oluşturuluyor...")
    create_eda_plots(df)

    print("Modeller eğitiliyor ve değerlendiriliyor...")
    results_df, extra, _ = train_and_evaluate(df)
    print("\nRegresyon Model Sonuçları:")
    print(results_df.to_string(index=False))

    results_df.to_csv(RES_DIR / "regression_comparison.csv", index=False)
    payload = {
        "dataset_summary": summary,
        "training_info": extra,
        "results": results_df.to_dict(orient="records"),
    }
    (RES_DIR / "regression_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nEn İyi Model: {extra['best_model']}")
    print("=== REGRESYON ANALİZİ TAMAMLANDI ===")


if __name__ == "__main__":
    main()
