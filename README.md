# Veri Analizi Dersi Final Projesi — Regresyon ve Sınıflandırma Modelleri

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189FDD?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Durum-Tamamlandı-1E8449?style=for-the-badge)

Bu depo, **Veri Analizi** dersi final projesi kapsamında iki farklı gerçek dünya problemi (**Regresyon** ve **Sınıflandırma**) üzerinde yürütülen uçtan uca keşifsel veri analizi (EDA), veri ön işleme, özellik mühendisliği, makine öğrenmesi modelleme, hiperparametre optimizasyonu ve teknik raporlama çalışmalarını içermektedir.

---

## Öğrenci ve Ders Bilgileri

| Alan | Bilgi |
| :--- | :--- |
| **Öğrenci Adı Soyadı** | Mahmut Durmaz |
| **Öğrenci Numarası** | `25430070071` |
| **Bölüm** | Bilişim Sistemleri ve Teknolojileri |
| **Ders** | Veri Analizi |
| **Öğretim Üyesi** | Dr. Öğr. Üyesi Hüseyin Yanık |
| **GitHub Deposu** | [https://github.com/mahmutdurmaz1/veri-analizi-final-projesi](https://github.com/mahmutdurmaz1/veri-analizi-final-projesi) |
| **Proje Raporu (DOCX)** | [rapor/Veri_Analizi_Final_Projesi_Mahmut_Durmaz.docx](rapor/Veri_Analizi_Final_Projesi_Mahmut_Durmaz.docx) |

---

## Yönetici Özeti (Executive Summary)

| Problem Türü | Veri Seti | Temiz Kayıt | Değerlendirilen Model | En İyi Model | Test Başarımı |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Regresyon** | Medical Cost Personal Dataset (`insurance.csv`) | 1.337 | 7 Regresyon Algoritması | **Lasso Regression** | **R² = 0.9223**, Adj. R² = 0.9193, RMSE = $3.346,25, MAE = $1.999,04 |
| **Sınıflandırma** | IBM Telco Customer Churn (`telco_churn.csv`) | 7.043 | 7 Sınıflandırma Algoritması | **Gradient Boosting** | **ROC-AUC = 0.8466**, PR-AUC = 0.6658, Acc = %79.99 *(τ=0.27'de Recall = %80.75, F1 = 0.6385)* |

---

## Mimari ve Metodoloji Diyagramları

### 1. Uçtan Uca Veri Analizi ve Makine Öğrenmesi İş Akışı

```mermaid
flowchart TD
    A["Veri Toplama<br/>download_datasets.py"] --> B["Veri Temizleme ve Doğrulama<br/>Eksik Değer, Yinelenen Kayıt, Tip Dönüşümü"]
    B --> C["Keşifsel Veri Analizi (EDA)<br/>Dağılım, Kutu, Etkileşim, Korelasyon Grafikleri"]
    C --> D["Özellik Mühendisliği<br/>Alan-Özgü Etkileşim ve Segment Özellikleri"]
    D --> E["Katmanlı Eğitim / Test Ayrımı<br/>%80 Eğitim - %20 Test (Stratified Split)"]
    E --> F["Sızıntısız Ön İşleme Pipeline<br/>ColumnTransformer: StandardScaler + OneHotEncoder"]
    F --> G["Model Eğitimi ve Optimizasyon<br/>7 Algoritma + 5-Katlı Çapraz Doğrulama + GridSearchCV"]
    G --> H["Değerlendirme ve Yorumlanabilirlik<br/>Metrikler, ROC/PR, Artık Analizi, Permutation Importance"]
    H --> I["Otomatik Raporlama<br/>Jupyter Notebooks + README.md + DOCX Rapor"]
```

### 2. Veri Sızıntısını Önleyen Pipeline ve Çapraz Doğrulama Tasarımı

```mermaid
flowchart LR
    RAW["Ham Veri (X, y)"] --> SPLIT{"Stratified Split<br/>80% / 20%"}
    SPLIT -->|"X_train, y_train"| CV["5-Fold Cross-Validation<br/>(KFold / StratifiedKFold)"]
    CV --> PIPE["scikit-learn Pipeline"]
    subgraph PIPE_INNER["Her CV Katmanında Bağımsız Fit"]
        SC["StandardScaler<br/>(Sayısal Sütunlar)"]
        OHE["OneHotEncoder<br/>(Kategorik Sütunlar)"]
        EST["ML Algoritması<br/>+ GridSearchCV"]
        SC --> EST
        OHE --> EST
    end
    PIPE --> PIPE_INNER
    PIPE_INNER --> BEST["En İyi Pipeline"]
    SPLIT -->|"X_test, y_test<br/>(Hiç Görülmemiş)"| EVAL["Nihai Test Değerlendirmesi<br/>& Sonuç Grafikleri"]
    BEST --> EVAL
```

---

## Bölüm 1: Regresyon Modeli — Sağlık Sigortası Maliyeti Tahmini

### 1.1 Problem ve Amaç
Sağlık sigortası kurumları, poliçe primlerini adil ve sürdürülebilir biçimde belirleyebilmek için bireylerin yıllık tıbbi harcamalarını (`charges`) öngörmek zorundadır. Bu bölümde bireylerin demografik ve sağlık özelliklerinden yararlanarak yıllık sağlık sigortası maliyetini en düşük hata payıyla tahmin eden modeller geliştirilmiş ve maliyetin temel risk faktörleri analiz edilmiştir.

### 1.2 Veri Seti Tanıtımı ve Ön İşleme
- **Kaynak:** Brett Lantz — *Medical Cost Personal Dataset* (`data/insurance.csv`)
- **Boyut:** 1.338 ham gözlem, 7 sütun (6 bağımsız değişken + 1 hedef değişken)
- **Veri Temizliği:** Eksik değer sayısı **0**'dır. **1 adet birebir yinelenen kayıt** tespit edilerek çıkarılmış ve **1.337 temiz gözlem** ile çalışılmıştır.
- **Hedef Değişken (`charges`):** Ortalama **$13.279,12**, Medyan **$9.386,16**, Standart Sapma **$12.110,36**, Çarpıklık **1.52** (sağa çarpık dağılım).

| Değişken | Tip | Rol | Açıklama |
| :--- | :---: | :---: | :--- |
| `age` | Sayısal (int) | Bağımsız | Sigortalı yaşı (18 – 64, Ort: 39.22) |
| `sex` | Kategorik | Bağımsız | Cinsiyet (`female`, `male`) |
| `bmi` | Sayısal (float) | Bağımsız | Vücut Kitle İndeksi (15.96 – 53.13, Ort: 30.66) |
| `children` | Sayısal (int) | Bağımsız | Kapsam dahilindeki çocuk sayısı (0 – 5) |
| `smoker` | Kategorik | Bağımsız | Sigara kullanımı (`yes`: %20.49, `no`: %79.51) |
| `region` | Kategorik | Bağımsız | İkamet bölgesi (`northeast`, `northwest`, `southeast`, `southwest`) |
| `charges` | Sayısal (float) | **Hedef (y)** | Yıllık bireysel sağlık sigortası maliyeti (USD) |

**Özellik Mühendisliği:** EDA aşamasında gözlemlenen doğrusal olmayan kırılmaları yakalamak için 4 yeni özellik üretilmiştir:
- `is_obese`: `BMI ≥ 30` için 1, aksi halde 0
- `smoker_bmi`: Sigara (0/1) × BMI etkileşim terimi
- `smoker_obese`: Obez sigara içicilerini (ortalama maliyet **$41.557,99**) ayırt eden etkileşim değişkeni
- `age_sq`: Yaşın karesel maliyet artışını yakalayan terim (`age²`)

### 1.3 Keşifsel Veri Analizi (EDA) Bulguları ve Grafikleri
- Sigara içenlerin ortalama yıllık maliyeti **$32.050,23**, içmeyenlerin ise **$8.440,66**'dır (**~3.8 kat fark**).
- Sigara içicileri içinde `BMI < 30` grubunun ortalaması **$21.363,22** iken, `BMI ≥ 30` (obez sigara içicisi) grubunda maliyet **$41.557,99**'a sıçramaktadır.

| Hedef Değişken Dağılımı | Sayısal Değişken Dağılımları |
| :---: | :---: |
| ![Hedef Dağılımı](figures/regression/01_target_distribution.png) | ![Sayısal Dağılımlar](figures/regression/02_numerical_distributions.png) |

| Kategorik Değişkenler vs Maliyet | Yaş & BMI × Sigara Etkileşimi |
| :---: | :---: |
| ![Kategorik Değişkenler](figures/regression/03_categorical_vs_charges.png) | ![Etkileşim Analizi](figures/regression/04_smoker_age_bmi_interaction.png) |

![Regresyon Korelasyon Matrisi](figures/regression/05_correlation_heatmap.png)

### 1.4 Regresyon Modelleri Karşılaştırması ve Sonuçlar
Veri seti sigara oranı korunarak %80 Eğitim (**1.069**) / %20 Test (**268**) olarak ayrılmış; 7 algoritma 5 katlı çapraz doğrulama (5-Fold CV) ve `GridSearchCV` ile değerlendirilmiştir:

| Sıra | Model | 5-Fold CV R² | Test R² | Düzeltilmiş R² | RMSE ($) | MAE ($) | MAPE (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Lasso Regression** | **0.8499 ± 0.0382** | **0.9223** | **0.9193** | **$3.346,25** | **$1.999,04** | **%29.10** |
| 2 | Ridge Regression | 0.8494 ± 0.0383 | 0.9222 | 0.9191 | $3.349,70 | $1.998,52 | %28.50 |
| 3 | Linear Regression | 0.8495 ± 0.0387 | 0.9211 | 0.9181 | $3.371,66 | $2.005,77 | %28.91 |
| 4 | Gradient Boosting | 0.8417 ± 0.0358 | 0.9203 | 0.9172 | $3.389,88 | $2.115,92 | %32.51 |
| 5 | Random Forest | 0.8396 ± 0.0401 | 0.9194 | 0.9163 | $3.408,03 | $2.143,26 | %30.45 |
| 6 | XGBoost | 0.8450 ± 0.0357 | 0.9187 | 0.9155 | $3.424,37 | $2.131,01 | %30.31 |
| 7 | Decision Tree | 0.8273 ± 0.0409 | 0.9081 | 0.9046 | $3.638,98 | $2.297,26 | %30.59 |

> **Temel Çıkarım:** Alan bilgisine dayalı etkileşim özelliklerinin (`smoker_bmi`, `smoker_obese`, `age_sq`) eklenmesiyle L1 düzenlileştirmeli **Lasso Regression** modeli gereksiz değişkenlerin katsayılarını sıfırlayarak tüm topluluk modellerini geride bırakmış ve **Test R² = 0.9223** ile en yüksek doğruluğa ulaşmıştır.

| Model Karşılaştırması | Gerçek vs Tahmin |
| :---: | :---: |
| ![Regresyon Model Karşılaştırma](figures/regression/06_model_comparison.png) | ![Gerçek vs Tahmin](figures/regression/07_actual_vs_predicted.png) |

| Artık (Residual) Analizi | Özellik Önemi (Permutation Importance) |
| :---: | :---: |
| ![Artık Analizi](figures/regression/08_residual_analysis.png) | ![Regresyon Özellik Önemi](figures/regression/09_feature_importance.png) |

---

## Bölüm 2: Sınıflandırma Modeli — Telekomünikasyon Müşteri Kaybı (Churn) Tahmini

### 2.1 Problem ve Amaç
Telekomünikasyon şirketlerinde mevcut aboneleri elde tutmak, yeni müşteri kazanmaktan çok daha ekonomiktir. Bu bölümde 7.043 müşteriye ait demografik, sözleşme, hizmet ve faturalandırma verileri analiz edilerek abonelikten ayrılma riski taşıyan müşterileri (`Churn = Yes`) erken tespit eden sınıflandırma modelleri geliştirilmiştir.

### 2.2 Veri Seti Tanıtımı ve Ön İşleme
- **Kaynak:** IBM Sample Data Sets — *Telco Customer Churn* (`data/telco_churn.csv`)
- **Boyut:** 7.043 müşteri kaydı, 21 sütun (`customerID` çıkarıldıktan sonra 19 ham özellik + 1 hedef değişken)
- **Veri Temizliği:** `TotalCharges` sütunu metin formatında olup `tenure = 0` olan **11 yeni müşteride** boşluk karakteri içermektedir. Sayısal tipe dönüştürülerek bu 11 kayıt alan bilgisine uygun olarak `0.0` ile doldurulmuştur.
- **Sınıf Dağılımı:** Kalan Müşteri (`No`) = **5.174 (%73.46)**, Ayrılan Müşteri (`Yes`) = **1.869 (%26.54)** — orta düzey sınıf dengesizliği.

**Özellik Mühendisliği:** 4 alan-özgü değişken türetilmiştir:
- `num_addon_services`: Kullanılan ek hizmet sayısı (0 – 6)
- `avg_monthly_spend`: `TotalCharges / max(tenure, 1)`
- `is_auto_pay`: Otomatik ödeme talimatı göstergesi (0/1)
- `fiber_no_support`: Fiber optik internet kullanıp teknik destek almayan yüksek riskli segment *(Permutation Importance sıralamasında ilk 3'e girmiştir!)*

### 2.3 Keşifsel Veri Analizi (EDA) Bulguları ve Grafikleri
- Ayrılan müşterilerin ortalama abonelik süresi **17.98 ay** iken, kalan müşterilerde **37.57 ay**dır.
- Ayrılan müşterilerin ortalama aylık faturası **$74.44**, kalan müşterilerin **$61.27**'dir.
- **Sözleşme Türü Etkisi:** Aylık sözleşmelerde kayıp oranı **%42.71**, 1 yıllık sözleşmelerde **%11.27**, 2 yıllık sözleşmelerde yalnızca **%2.83**'tür.
- **İnternet Hizmeti Etkisi:** Fiber optik abonelerinde Churn oranı **%41.89** iken DSL abonelerinde **%18.96**'dır.

| Sınıf Dağılımı | Sayısal Özellikler vs Churn |
| :---: | :---: |
| ![Sınıf Dağılımı](figures/classification/01_class_distribution.png) | ![Sayısal Churn](figures/classification/02_numerical_vs_churn.png) |

| Kategorik Değişkenlere Göre Churn | Abonelik Süresi × Sözleşme Isı Haritası |
| :---: | :---: |
| ![Kategorik Churn](figures/classification/03_categorical_churn_rates.png) | ![Churn Isı Haritası](figures/classification/04_tenure_contract_heatmap.png) |

### 2.4 Sınıflandırma Modelleri Karşılaştırması ve Karar Eşiği Optimizasyonu
Veri seti katmanlı (stratified) %80 Eğitim (**5.634**) / %20 Test (**1.409**) olarak bölünmüş ve 7 algoritma 5-Katlı Stratified CV ile karşılaştırılmıştır:

| Sıra | Model | 5-Fold CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Gradient Boosting** | **0.8494 ± 0.0133** | **0.8466** | **0.6658** | **%79.99** | **0.6631** | **0.5000** | **0.5701** |
| 2 | XGBoost | 0.8492 ± 0.0130 | 0.8460 | 0.6632 | %79.91 | 0.6596 | 0.5027 | 0.5706 |
| 3 | Random Forest | 0.8454 ± 0.0115 | 0.8442 | 0.6566 | %80.48 | 0.6813 | 0.4973 | 0.5750 |
| 4 | Logistic Regression | 0.8458 ± 0.0125 | 0.8411 | 0.6309 | %80.41 | 0.6541 | 0.5561 | 0.6012 |
| 5 | Decision Tree | 0.8179 ± 0.0139 | 0.8209 | 0.6049 | %78.92 | 0.6055 | 0.5909 | 0.5981 |
| 6 | KNN | 0.8086 ± 0.0121 | 0.8007 | 0.5821 | %76.72 | 0.5693 | 0.5053 | 0.5354 |
| 7 | SVM (RBF) | 0.7980 ± 0.0165 | 0.7946 | 0.6230 | %79.42 | 0.6680 | 0.4465 | 0.5353 |

#### Karar Eşiği (Threshold) Optimizasyonu — Gradient Boosting
Sınıf dengesizliği nedeniyle varsayılan `τ = 0.50` eşiği ayrılan müşterilerin yalnızca %50'sini yakalayabilmektedir. Karar eşiği F1-optimal değer olan `τ = 0.27` seviyesine çekildiğinde:

| Karar Eşiği (τ) | Accuracy | Precision | Recall (Yakalama Oranı) | F1-Score | Yakalanan Ayrılan Müşteri (TP / 374) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Varsayılan (`τ = 0.50`) | %79.99 | 0.6631 | %50.00 | 0.5701 | 187 / 374 |
| **F1-Optimize (`τ = 0.27`)** | %75.73 | 0.5280 | **%80.75** | **0.6385** | **302 / 374 (+115 müşteri!)** |

| Model Karşılaştırması | ROC ve Precision-Recall Eğrileri |
| :---: | :---: |
| ![Sınıflandırma Karşılaştırma](figures/classification/05_model_comparison.png) | ![ROC ve PR Eğrileri](figures/classification/06_roc_and_pr_curves.png) |

| Karışıklık Matrisleri (τ=0.50 vs τ=0.27) | Karar Eşiği Optimizasyonu |
| :---: | :---: |
| ![Karışıklık Matrisleri](figures/classification/07_confusion_matrices.png) | ![Eşik Analizi](figures/classification/08_threshold_analysis.png) |

![Sınıflandırma Özellik Önemi](figures/classification/09_feature_importance.png)

---

## Proje Dizin Yapısı

```text
veri-analizi-final-projesi/
├── README.md                                            # Teknik dokümantasyon, diyagramlar ve sonuçlar
├── requirements.txt                                     # Python paket bağımlılıkları
├── run_all.py                                           # Tüm analiz, notebook ve rapor üretimini tek komutla çalıştırır
├── data/
│   ├── insurance.csv                                    # Regresyon veri seti (1.338 kayıt)
│   └── telco_churn.csv                                  # Sınıflandırma veri seti (7.043 kayıt)
├── src/
│   ├── download_datasets.py                             # Veri setlerini indiren ve doğrulayan betik
│   ├── regression_analysis.py                           # Regresyon EDA, 7 model + GridSearchCV + 9 grafik
│   ├── classification_analysis.py                       # Sınıflandırma EDA, 7 model + GridSearchCV + 9 grafik
│   ├── generate_notebooks.py                            # Çalıştırılmış Jupyter Notebook oluşturucu
│   └── generate_report.py                               # Profesyonel DOCX rapor oluşturucu
├── notebooks/
│   ├── 01_regresyon_saglik_sigortasi.ipynb              # Çalıştırılmış Regresyon Notebook'u
│   └── 02_siniflandirma_musteri_kaybi.ipynb             # Çalıştırılmış Sınıflandırma Notebook'u
├── figures/
│   ├── regression/                                      # 9 yüksek çözünürlüklü Regresyon EDA & Sonuç grafiği
│   └── classification/                                  # 9 yüksek çözünürlüklü Sınıflandırma EDA & Sonuç grafiği
├── results/
│   ├── regression_comparison.csv                        # Regresyon model sonuç tablosu
│   ├── regression_metrics.json                          # Regresyon istatistik ve metrik çıktıları
│   ├── classification_comparison.csv                    # Sınıflandırma model sonuç tablosu
│   └── classification_metrics.json                      # Sınıflandırma istatistik ve metrik çıktıları
└── rapor/
    └── Veri_Analizi_Final_Projesi_Mahmut_Durmaz.docx    # Final sınavında teslim edilecek Word raporu
```

---

## Kurulum ve Yeniden Üretilebilirlik (Reproducibility)

Projeyi kendi bilgisayarınızda baştan sona çalıştırıp tüm grafikleri, notebook çıktılarını ve DOCX raporunu yeniden üretmek için:

```bash
# 1. Depoyu klonlayın
git clone https://github.com/mahmutdurmaz1/veri-analizi-final-projesi.git
cd veri-analizi-final-projesi

# 2. Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 3. Tüm veri indirme, modelleme, görselleştirme ve rapor üretimini çalıştırın
python run_all.py
```

---

## Lisans ve Akademik Not
Bu çalışma, **Bilişim Sistemleri ve Teknolojileri Bölümü — Veri Analizi** dersi final projesi kapsamında **Mahmut Durmaz (25430070071)** tarafından akademik amaçlarla hazırlanmıştır.
