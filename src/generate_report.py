"""
Profesyonel DOCX Proje Raporu Oluşturucu
----------------------------------------
Hocanın istediği tüm bölümleri, gerçek deney sonuçlarını, karşılaştırma tablolarını
ve yüksek çözünürlüklü EDA + Sonuç grafiklerini içeren teslime hazır Word (.docx)
raporunu üretir.
"""

from pathlib import Path
import json
import docx
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT_DIR = Path(__file__).resolve().parent.parent
RES_DIR = ROOT_DIR / "results"
FIG_REG = ROOT_DIR / "figures" / "regression"
FIG_CLF = ROOT_DIR / "figures" / "classification"
REPORT_DIR = ROOT_DIR / "rapor"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

GITHUB_URL = "https://github.com/mahmutdurmaz1/veri-analizi-final-projesi"

NAVY = RGBColor(0x1B, 0x4F, 0x72)
BLUE = RGBColor(0x2E, 0x86, 0xC1)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)
GREEN = RGBColor(0x1E, 0x84, 0x49)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_color="CCCCCC") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B4F72"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_to_run(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_styled_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True

    run = p.add_run(text)
    run.font.name = "Calibri"
    run.bold = True
    if level == 1:
        run.font.size = Pt(16)
        run.font.color.rgb = NAVY
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="1B4F72"/></w:pBdr>'
        )
        p._p.get_or_add_pPr().append(pBdr)
    elif level == 2:
        run.font.size = Pt(13)
        run.font.color.rgb = BLUE
    else:
        run.font.size = Pt(11.5)
        run.font.color.rgb = DARK


def add_body_p(doc: Document, text: str, bold_prefix: str = "", space_after: float = 6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Calibri"
        r0.font.size = Pt(10.5)
        r0.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    r0 = p.add_run(bold_prefix)
    r0.bold = True
    r0.font.name = "Calibri"
    r0.font.size = Pt(10.2)
    r0.font.color.rgb = DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = DARK


def add_callout_box(doc: Document, title: str, body: str, fill="EBF5FB", border="2E86C1") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title + "\n")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = NAVY
    rb = p.add_run(body)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10)
    rb.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], highlight_row: int | None = None) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header
    hdr_cells = tbl.rows[0].cells
    for idx, h in enumerate(headers):
        set_cell_shading(hdr_cells[idx], "1B4F72")
        set_cell_margins(hdr_cells[idx], top=90, bottom=90, left=90, right=90)
        hdr_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Rows
    for r_idx, row_vals in enumerate(rows):
        row_cells = tbl.rows[r_idx + 1].cells
        bg = "D4EFDF" if highlight_row == r_idx else ("F8F9F9" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row_vals):
            set_cell_shading(row_cells[c_idx], bg)
            set_cell_margins(row_cells[c_idx], top=65, bottom=65, left=90, right=90)
            row_cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = row_cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.3)
            if highlight_row == r_idx:
                r.bold = True
                r.font.color.rgb = RGBColor(0x14, 0x5A, 0x32)
            else:
                r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.2) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.2)
    rc.font.color.rgb = MUTED


def build_report() -> Path:
    reg_data = json.loads((RES_DIR / "regression_metrics.json").read_text(encoding="utf-8"))
    clf_data = json.loads((RES_DIR / "classification_metrics.json").read_text(encoding="utf-8"))

    reg_sum = reg_data["dataset_summary"]
    reg_info = reg_data["training_info"]
    reg_res = reg_data["results"]
    reg_best = reg_res[0]

    clf_sum = clf_data["dataset_summary"]
    clf_info = clf_data["training_info"]
    clf_res = clf_data["results"]
    clf_best = clf_res[0]
    clf_opt = clf_info["optimal_threshold_metrics"]
    clf_def = clf_info["default_threshold_metrics"]

    doc = Document()

    # Sayfa ayarları (A4)
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.0)
        section.right_margin = Cm(2.0)
        section.different_first_page_header_footer = True

        # Üstbilgi
        hdr = section.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        rh = hdr.add_run("Veri Analizi Dersi Final Projesi  |  Mahmut Durmaz (25430070071)")
        rh.font.name = "Calibri"
        rh.font.size = Pt(8.5)
        rh.font.color.rgb = MUTED

        # Altbilgi
        ftr = section.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rf1 = ftr.add_run(f"GitHub: {GITHUB_URL}   |   Sayfa ")
        rf1.font.name = "Calibri"
        rf1.font.size = Pt(8.5)
        rf1.font.color.rgb = MUTED
        rf_pg = ftr.add_run()
        rf_pg.font.name = "Calibri"
        rf_pg.font.size = Pt(8.5)
        rf_pg.font.color.rgb = MUTED
        add_page_number_to_run(rf_pg)

    # =========================================================================
    # KAPAK SAYFASI
    # =========================================================================
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bcell = banner.cell(0, 0)
    set_cell_shading(bcell, "1B4F72")
    set_cell_margins(bcell, top=220, bottom=220, left=200, right=200)
    bp = bcell.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dept = bp.add_run("BİLİŞİM SİSTEMLERİ VE TEKNOLOJİLERİ BÖLÜMÜ\n")
    r_dept.font.name = "Calibri"
    r_dept.font.size = Pt(12)
    r_dept.font.color.rgb = RGBColor(0xD6, 0xEA, 0xF8)
    r_dept.bold = True

    r_title = bp.add_run("VERİ ANALİZİ DERSİ FİNAL PROJESİ")
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(22)
    r_title.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    r_title.bold = True

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(24)
    p_sub.paragraph_format.space_after = Pt(10)
    rs = p_sub.add_run(
        "Regresyon ve Sınıflandırma Problemleri Üzerine\n"
        "Keşifsel Veri Analizi, Özellik Mühendisliği ve Makine Öğrenmesi Uygulaması"
    )
    rs.font.name = "Calibri"
    rs.font.size = Pt(14)
    rs.bold = True
    rs.font.color.rgb = NAVY

    p_sub2 = doc.add_paragraph()
    p_sub2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub2.paragraph_format.space_after = Pt(28)
    rs2 = p_sub2.add_run(
        "1. Regresyon Modeli: Sağlık Sigortası Maliyeti Tahmini (Medical Insurance Cost)\n"
        "2. Sınıflandırma Modeli: Telekomünikasyon Müşteri Kaybı Tahmini (Telco Customer Churn)"
    )
    rs2.font.name = "Calibri"
    rs2.font.size = Pt(11)
    rs2.font.color.rgb = MUTED

    # Öğrenci & Proje Bilgi Tablosu
    info_rows = [
        ["Öğrenci Adı Soyadı", "Mahmut Durmaz"],
        ["Öğrenci Numarası", "25430070071"],
        ["Bölüm", "Bilişim Sistemleri ve Teknolojileri"],
        ["Ders", "Veri Analizi"],
        ["Öğretim Üyesi", "Dr. Öğr. Üyesi Hüseyin Yanık"],
        ["GitHub Deposu", GITHUB_URL],
        ["Teslim Türü", "Final Sınavı Proje Raporu ve GitHub Kod Deposu"],
    ]
    info_tbl = doc.add_table(rows=len(info_rows), cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(info_tbl, "AEB6BF")
    for idx, (k, v) in enumerate(info_rows):
        c0, c1 = info_tbl.rows[idx].cells
        c0.width = Cm(5.5)
        c1.width = Cm(11.0)
        set_cell_shading(c0, "EBF5FB")
        set_cell_shading(c1, "FFFFFF" if idx % 2 == 0 else "F8F9F9")
        set_cell_margins(c0, top=100, bottom=100, left=140, right=120)
        set_cell_margins(c1, top=100, bottom=100, left=140, right=120)
        p0 = c0.paragraphs[0]
        rk = p0.add_run(k)
        rk.bold = True
        rk.font.name = "Calibri"
        rk.font.size = Pt(10.5)
        rk.font.color.rgb = NAVY
        p1 = c1.paragraphs[0]
        rv = p1.add_run(v)
        rv.font.name = "Calibri"
        rv.font.size = Pt(10.5)
        rv.font.color.rgb = BLUE if "github.com" in v else DARK
        if "github.com" in v:
            rv.bold = True

    doc.add_paragraph().paragraph_format.space_after = Pt(20)

    # Yönetici Özeti Kutusu (Kapak altı)
    add_callout_box(
        doc,
        "PROJE ÖZETİ",
        f"Bu proje kapsamında iki gerçek dünya veri seti üzerinde uçtan uca veri analizi ve makine öğrenmesi "
        f"süreçleri uygulanmıştır. Regresyon probleminde (n={reg_sum['n_clean']:,}) 7 farklı algoritma karşılaştırılmış "
        f"ve en iyi performans {reg_best['Model']} modeliyle Test R² = {reg_best['Test_R2']:.4f}, RMSE = ${reg_best['RMSE']:,.2f} "
        f"olarak elde edilmiştir. Sınıflandırma probleminde (n={clf_sum['n_clean']:,}) 7 farklı sınıflandırıcı eğitilmiş ve "
        f"en yüksek ayırt edicilik {clf_best['Model']} modeliyle ROC-AUC = {clf_best['ROC_AUC']:.4f}, "
        f"Doğruluk = %{clf_best['Accuracy']*100:.2f} (F1-optimize eşikte F1 = {clf_opt['f1']:.4f}, Recall = %{clf_opt['recall']*100:.1f}) "
        f"seviyesine ulaşmıştır. Tüm kaynak kodlar, Jupyter Notebook dosyaları ve grafikler GitHub deposunda paylaşılmıştır."
    )

    doc.add_page_break()

    # =========================================================================
    # GENEL BAKIŞ VE ÖZET TABLO
    # =========================================================================
    add_styled_heading(doc, "GENEL BAKIŞ VE ÇALIŞMA PLANI", level=1)
    add_body_p(
        doc,
        "Bu proje, Veri Analizi dersi kapsamında iki temel denetimli öğrenme (supervised learning) paradigması olan "
        "Regresyon ve Sınıflandırma problemlerini gerçek dünya veri setleri üzerinde bilimsel yöntemlerle çözmeyi amaçlamaktadır. "
        "Her iki problem için de standart bir veri bilimi yaşam döngüsü izlenmiştir: (1) Problem ve Amaç Tanımlama, "
        "(2) Veri Seti Tanıtımı ve Temizleme, (3) Keşifsel Veri Analizi (EDA) ve Görselleştirme, "
        "(4) Özellik Mühendisliği ve Sızıntısız Ön İşleme (Pipeline), (5) Çoklu Model Eğitimi, Çapraz Doğrulama ve "
        "Hiperparametre Optimizasyonu, (6) Sonuç Grafikleri ve Yorumlama."
    )

    add_styled_table(
        doc,
        ["Problem Türü", "Veri Seti", "Örnek Sayısı", "En İyi Model", "Temel Başarı Metriği"],
        [
            [
                "Regresyon",
                "Medical Insurance Cost",
                f"{reg_sum['n_clean']:,} kayıt",
                reg_best["Model"],
                f"Test R² = {reg_best['Test_R2']:.4f} | RMSE = ${reg_best['RMSE']:,.0f}",
            ],
            [
                "Sınıflandırma",
                "IBM Telco Customer Churn",
                f"{clf_sum['n_clean']:,} kayıt",
                clf_best["Model"],
                f"ROC-AUC = {clf_best['ROC_AUC']:.4f} | Acc = %{clf_best['Accuracy']*100:.2f}",
            ],
        ],
    )

    # =========================================================================
    # BÖLÜM 1: REGRESYON PROBLEMİ
    # =========================================================================
    add_styled_heading(doc, "BÖLÜM 1: REGRESYON MODELİ — SAĞLIK SİGORTASI MALİYETİ TAHMİNİ", level=1)

    add_styled_heading(doc, "1.1 Problem ve Amaç", level=2)
    add_body_p(
        doc,
        "Sağlık sigortası kuruluşları, sigortalılara uygulanacak yıllık poliçe primlerini belirlerken bireylerin "
        "beklenen tıbbi harcamalarını yüksek doğrulukla tahmin etmek zorundadır. Hatalı fiyatlandırma; primlerin gereğinden "
        "düşük kalması halinde sigorta şirketinin mali zarar etmesine, gereğinden yüksek belirlenmesi halinde ise müşteri "
        "kaybına yol açmaktadır. Sağlık harcamaları; yaş, vücut kitle indeksi (BMI), sigara kullanımı ve aile büyüklüğü "
        "gibi faktörler arasında karmaşık ve doğrusal olmayan etkileşimler barındırır."
    )
    add_body_p(
        doc,
        "Bu çalışmanın temel amacı; bireylerin demografik ve sağlık bilgilerini kullanarak yıllık sağlık sigortası "
        "maliyetini (charges) en düşük hata payıyla tahmin eden bir regresyon modeli geliştirmek, maliyet üzerindeki "
        "temel risk sürücülerini Keşifsel Veri Analizi (EDA) ile ortaya çıkarmak ve 7 farklı regresyon algoritmasını "
        "objektif metriklerle (R², Düzeltilmiş R², RMSE, MAE, MAPE ve 5-Katlı Çapraz Doğrulama) karşılaştırmaktır."
    )

    add_styled_heading(doc, "1.2 Veri Seti Tanımı ve Ön İşleme", level=2)
    add_body_p(
        doc,
        f"Çalışmada Brett Lantz tarafından literatüre kazandırılan Medical Cost Personal Dataset (insurance.csv) "
        f"kullanılmıştır. Ham veri seti {reg_sum['n_raw']:,} gözlem ve 7 sütundan (6 bağımsız değişken + 1 sürekli hedef değişken) "
        f"oluşmaktadır. Veri kalitesi incelemesinde eksik değer (null) sayısının {reg_sum['n_missing']} olduğu, ancak "
        f"{reg_sum['n_duplicates_removed']} adet birebir yinelenen (duplicate) kayıt bulunduğu tespit edilmiş ve temizlenerek "
        f"{reg_sum['n_clean']:,} tekil gözlem ile analize devam edilmiştir."
    )

    add_styled_table(
        doc,
        ["Değişken Adı", "Veri Tipi", "Rol", "Açıklama"],
        [
            ["age", "Sayısal (int)", "Bağımsız", "Sigortalının yaşı (18 – 64)"],
            ["sex", "Kategorik", "Bağımsız", "Cinsiyet (female, male)"],
            ["bmi", "Sayısal (float)", "Bağımsız", "Vücut Kitle İndeksi (kg/m²; ideal aralık 18.5 – 24.9)"],
            ["children", "Sayısal (int)", "Bağımsız", "Sağlık sigortası kapsamındaki çocuk sayısı (0 – 5)"],
            ["smoker", "Kategorik", "Bağımsız", "Sigara kullanım durumu (yes, no)"],
            ["region", "Kategorik", "Bağımsız", "ABD ikamet bölgesi (northeast, northwest, southeast, southwest)"],
            ["charges", "Sayısal (float)", "Hedef (y)", "Yıllık bireysel sağlık sigortası maliyeti (USD)"],
        ],
    )

    add_body_p(
        doc,
        "Keşifsel veri analizi bulguları doğrultusunda, özellikle obezite eşiği (BMI ≥ 30) ile sigara kullanımı "
        "arasındaki sıçramalı etkileşimi yakalayabilmek için 4 yeni özellik türetilmiştir:",
        bold_prefix="Özellik Mühendisliği ve Ön İşleme: "
    )
    add_bullet(doc, "is_obese: ", "BMI ≥ 30 olan bireyler için 1, diğerleri için 0 değerini alan ikili obezite göstergesi.")
    add_bullet(doc, "smoker_bmi: ", "Sigara kullanımı (0/1) ile BMI değerinin çarpımından oluşan etkileşim terimi.")
    add_bullet(doc, "smoker_obese: ", "Hem sigara içen hem de obez (BMI ≥ 30) olan yüksek riskli grubu tanımlayan etkileşim özelliği.")
    add_bullet(doc, "age_sq: ", "Yaşın maliyet üzerindeki doğrusal olmayan artış etkisini modelleyen karesel terim (age²).")
    add_body_p(
        doc,
        f"Veri seti, sigara kullanım oranını koruyacak şekilde (stratified) %80 eğitim ({reg_info['train_size']:,} kayıt) ve "
        f"%20 test ({reg_info['test_size']:,} kayıt) olarak bölünmüştür. Veri sızıntısını (data leakage) önlemek için "
        f"sayısal değişkenlerde StandardScaler, kategorik değişkenlerde OneHotEncoder işlemleri scikit-learn ColumnTransformer "
        f"ve Pipeline içerisine gömülerek yalnızca eğitim katmanlarında fit edilmiştir."
    )

    add_styled_heading(doc, "1.3 Keşifsel Veri Analizi (EDA) ve Grafikleri", level=2)
    add_body_p(
        doc,
        f"Hedef değişken olan yıllık maliyet (charges) ortalama ${reg_sum['charges_mean']:,.2f}, medyan "
        f"${reg_sum['charges_median']:,.2f} ve standart sapma ${reg_sum['charges_std']:,.2f} değerlerine sahiptir. "
        f"Çarpıklık (skewness) katsayısı {reg_sum['charges_skew']:.2f} olup dağılım belirgin biçimde sağa çarpıktır. "
        f"IQR yöntemine göre ${reg_sum['charges_iqr_upper']:,.0f} üzerinde yer alan {reg_sum['charges_n_outliers']} kayıt "
        f"yüksek maliyetli risk grubunu (ağırlıklı olarak sigara içen bireyleri) temsil ettiği için veri setinden çıkarılmamış, "
        f"modelin bu risk segmentini öğrenmesi sağlanmıştır."
    )

    add_figure(
        doc,
        FIG_REG / "01_target_distribution.png",
        "Şekil 1.1: Yıllık sağlık sigortası maliyetinin (charges) ham dağılımı, kutu grafiği ve logaritmik dönüşüm sonrası dağılımı."
    )
    add_figure(
        doc,
        FIG_REG / "02_numerical_distributions.png",
        "Şekil 1.2: Yaş, Vücut Kitle İndeksi (BMI) ve çocuk sayısı sayısal değişkenlerinin dağılımları."
    )
    add_body_p(
        doc,
        f"Kategorik değişkenler incelendiğinde en çarpıcı ayrım sigara kullanımında ortaya çıkmaktadır. Veri setinin "
        f"%{reg_sum['smoker_yes_pct']:.1f}'ini oluşturan sigara içicilerinin ortalama yıllık maliyeti "
        f"${reg_sum['smoker_mean_charges']:,.2f} iken, sigara içmeyenlerde bu değer yalnızca "
        f"${reg_sum['nonsmoker_mean_charges']:,.2f}'dır (yaklaşık {reg_sum['smoker_mean_charges']/reg_sum['nonsmoker_mean_charges']:.1f} kat fark). "
        f"Cinsiyet ve coğrafi bölge değişkenlerinin tek başına maliyet ortalamaları üzerindeki etkisi oldukça sınırlıdır."
    )
    add_figure(
        doc,
        FIG_REG / "03_categorical_vs_charges.png",
        "Şekil 1.3: Sigara kullanımı, cinsiyet ve coğrafi bölge değişkenlerine göre yıllık sigorta maliyeti kutu grafikleri."
    )
    add_body_p(
        doc,
        f"İki değişkenli etkileşim analizinde kritik bir yapısal kırılma gözlenmiştir: Sigara içen bireyler kendi içinde "
        f"BMI = 30 obezite sınırına göre iki keskin kümeye ayrılmaktadır. BMI < 30 olan sigara içicilerinin ortalama maliyeti "
        f"${reg_sum['nonobese_smoker_mean_charges']:,.2f} iken, BMI ≥ 30 olan obez sigara içicilerinde ortalama maliyet "
        f"${reg_sum['obese_smoker_mean_charges']:,.2f} seviyesine sıçramaktadır. Ayrıca korelasyon ısı haritası, türetilen "
        f"Sigara × BMI etkileşim teriminin maliyet ile en yüksek doğrusal ilişkiye sahip olduğunu doğrulamaktadır."
    )
    add_figure(
        doc,
        FIG_REG / "04_smoker_age_bmi_interaction.png",
        "Şekil 1.4: Yaş-maliyet ve BMI-maliyet ilişkilerinde sigara kullanımı ile BMI=30 obezite eşiğinin oluşturduğu doğrusal olmayan etkileşim."
    )
    add_figure(
        doc,
        FIG_REG / "05_correlation_heatmap.png",
        "Şekil 1.5: Regresyon veri seti değişkenleri ve etkileşim terimleri korelasyon ısı haritası.",
        width_inches=5.2,
    )

    add_styled_heading(doc, "1.4 Regresyon Algoritmaları ve Sonuçlar", level=2)
    add_body_p(
        doc,
        "Modelleme aşamasında doğrusal (Linear, Ridge, Lasso), tek ağaç tabanlı (Decision Tree) ve topluluk öğrenmesi "
        "(Random Forest, Gradient Boosting, XGBoost) yaklaşımlarını temsil eden toplam 7 algoritma eğitilmiştir. "
        "Topluluk modellerinin hiperparametreleri 5 katlı çapraz doğrulama (GridSearchCV) ile optimize edilmiştir."
    )

    reg_table_rows = [
        [
            r["Model"],
            f"{r['CV_R2_Mean']:.4f} ± {r['CV_R2_Std']:.4f}",
            f"{r['Test_R2']:.4f}",
            f"{r['Adj_R2']:.4f}",
            f"${r['RMSE']:,.2f}",
            f"${r['MAE']:,.2f}",
            f"%{r['MAPE_Pct']:.2f}",
        ]
        for r in reg_res
    ]
    add_styled_table(
        doc,
        ["Model", "5-Fold CV R²", "Test R²", "Adj. R²", "RMSE ($)", "MAE ($)", "MAPE (%)"],
        reg_table_rows,
        highlight_row=0,
    )

    best_reg_params = reg_info["best_params"].get(reg_best["Model"], {})
    params_str = ", ".join(f"{k}={v}" for k, v in best_reg_params.items()) if best_reg_params else "Varsayılan"
    add_callout_box(
        doc,
        f"REGRESYON EN İYİ MODEL BULGUSU: {reg_best['Model']}",
        f"En yüksek genelleme başarısına {reg_best['Model']} modeli ulaşmıştır (Optimal hiperparametreler: {params_str}). "
        f"Test setinde açıklanan varyans oranı R² = {reg_best['Test_R2']:.4f} (Düzeltilmiş R² = {reg_best['Adj_R2']:.4f}), "
        f"RMSE = ${reg_best['RMSE']:,.2f} ve MAE = ${reg_best['MAE']:,.2f} olarak gerçekleşmiştir. 5 katlı çapraz doğrulama "
        f"skoru ({reg_best['CV_R2_Mean']:.4f} ± {reg_best['CV_R2_Std']:.4f}) ile test skoru arasındaki tutarlılık, modelin "
        f"aşırı öğrenme (overfitting) yapmadan genelleme sağladığını göstermektedir.",
        fill="EAFAF1",
        border="1E8449",
    )

    add_figure(
        doc,
        FIG_REG / "06_model_comparison.png",
        "Şekil 1.6: 7 farklı regresyon modelinin Test R², RMSE ve MAE metrikleri açısından karşılaştırılması."
    )
    add_figure(
        doc,
        FIG_REG / "07_actual_vs_predicted.png",
        "Şekil 1.7: Referans Linear Regression modeli ile en iyi regresyon modelinin gerçek ve tahmin değerlerinin karşılaştırılması."
    )
    add_figure(
        doc,
        FIG_REG / "08_residual_analysis.png",
        "Şekil 1.8: En iyi regresyon modeli için artık (residual) dağılımı, tahminlere karşı artıklar ve Normal Q-Q grafiği."
    )
    add_figure(
        doc,
        FIG_REG / "09_feature_importance.png",
        "Şekil 1.9: Permutation Importance yöntemiyle en iyi regresyon modelinde özellik önem sıralaması.",
        width_inches=5.6,
    )

    doc.add_page_break()

    # =========================================================================
    # BÖLÜM 2: SINIFLANDIRMA PROBLEMİ
    # =========================================================================
    add_styled_heading(doc, "BÖLÜM 2: SINIFLANDIRMA MODELİ — TELEKOMÜNİKASYON MÜŞTERİ KAYBI (CHURN) TAHMİNİ", level=1)

    add_styled_heading(doc, "2.1 Problem ve Amaç", level=2)
    add_body_p(
        doc,
        "Abonelik ekonomisinin hâkim olduğu telekomünikasyon sektöründe rekabet oldukça yoğundur. Sektör araştırmaları, "
        "yeni bir müşteri kazanmanın maliyetinin mevcut bir müşteriyi elde tutma maliyetinden 5 ila 7 kat daha yüksek "
        "olduğunu göstermektedir. Müşteri kaybı (Customer Churn), bir abonenin mevcut hizmet sağlayıcıyla sözleşmesini "
        "sonlandırması anlamına gelir. Ayrılma riski taşıyan müşterilerin önceden tespit edilebilmesi; hedefli sadakat "
        "kampanyaları, sözleşme yenileme teklifleri ve proaktif teknik destek müdahaleleri ile gelir kaybını önler."
    )
    add_body_p(
        doc,
        "Bu çalışmanın amacı; 7.043 telekomünikasyon müşterisinin demografik bilgileri, kullandıkları ek hizmetler, "
        "sözleşme türleri ve faturalandırma verileri üzerinden müşteri kaybını (Churn: Yes/No) yüksek ayırt edicilikle "
        "tahmin eden sınıflandırma modelleri geliştirmek, 7 farklı sınıflandırma algoritmasını dengesiz veri yapısına uygun "
        "metriklerle (ROC-AUC, PR-AUC, F1-Skoru, Precision, Recall, Accuracy) kıyaslamak ve iş hedeflerine uygun karar "
        "eşiği (threshold) optimizasyonu yapmaktır."
    )

    add_styled_heading(doc, "2.2 Veri Seti Tanımı ve Ön İşleme", level=2)
    add_body_p(
        doc,
        f"Sınıflandırma aşamasında IBM tarafından sağlanan gerçekçi telekomünikasyon abonelik verisi (IBM Telco Customer "
        f"Churn Dataset — telco_churn.csv) kullanılmıştır. Veri seti {clf_sum['n_raw']:,} müşteri kaydı ve "
        f"{clf_sum['n_cols_raw']} sütundan oluşmaktadır. Kimlik numarası niteliğindeki customerID sütunu tahmin gücü "
        f"taşımadığı için çıkarılmıştır. Veri tipleri incelendiğinde TotalCharges sütununun metin (object) olarak saklandığı "
        f"ve abonelik süresi tenure = 0 olan {clf_sum['n_missing_total_charges']} yeni müşteride boşluk karakteri içerdiği "
        f"tespit edilmiştir. Bu sütun sayısal tipe dönüştürülmüş ve henüz fatura kesilmemiş bu {clf_sum['n_missing_total_charges']} "
        f"kayıt alan bilgisine uygun biçimde 0.0 olarak doldurulmuştur."
    )

    add_styled_table(
        doc,
        ["Özellik Grubu", "Değişkenler", "Tip", "Açıklama"],
        [
            ["Demografik", "gender, SeniorCitizen, Partner, Dependents", "Kategorik / İkili", "Müşterinin cinsiyet, 65+ yaş, eş ve bakmakla yükümlü durumu"],
            ["Abonelik & Sözleşme", "tenure, Contract, PaperlessBilling, PaymentMethod", "Sayısal & Kategorik", "Abonelik süresi (ay), sözleşme tipi ve ödeme yöntemi"],
            ["Hizmet Kullanımı", "PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies", "Kategorik", "Alınan temel ve katma değerli telekomünikasyon hizmetleri"],
            ["Finansal", "MonthlyCharges, TotalCharges", "Sayısal (float)", "Aylık fatura tutarı ($) ve kümülatif toplam ödeme ($)"],
            ["Hedef Değişken", "Churn (Yes=1, No=0)", "İkili (Binary)", "Müşterinin son ay içerisinde hizmeti terk etme durumu"],
        ],
    )

    add_body_p(
        doc,
        "Müşteri bağlılığını ve risk segmentlerini daha iyi temsil edebilmek için 4 alan-özgü özellik türetilmiştir:",
        bold_prefix="Özellik Mühendisliği ve Ön İşleme: "
    )
    add_bullet(doc, "num_addon_services: ", "Müşterinin abone olduğu toplam ek hizmet sayısı (0 – 6 arası); hizmet derinliğini ölçer.")
    add_bullet(doc, "avg_monthly_spend: ", "Toplam ödemenin abonelik süresine oranı (TotalCharges / max(tenure, 1)).")
    add_bullet(doc, "is_auto_pay: ", "Otomatik banka veya kredi kartı ödeme talimatı bulunup bulunmadığını gösteren ikili değişken.")
    add_bullet(doc, "fiber_no_support: ", "Fiber optik internet kullanıp teknik destek almayan en yüksek riskli segmenti işaretleyen değişken.")
    add_body_p(
        doc,
        f"Veri seti sınıf oranlarını koruyacak şekilde (stratified) %80 eğitim ({clf_info['train_size']:,} kayıt) ve "
        f"%20 test ({clf_info['test_size']:,} kayıt) olarak bölünmüş; sayısal değişkenler StandardScaler, kategorik "
        f"değişkenler OneHotEncoder ile sızıntısız Pipeline içinde dönüştürülmüştür."
    )

    add_styled_heading(doc, "2.3 Keşifsel Veri Analizi (EDA) ve Grafikleri", level=2)
    add_body_p(
        doc,
        f"Hedef değişken analizinde {clf_sum['churn_no_count']:,} müşterinin (%{clf_sum['retain_rate_pct']:.1f}) hizmette "
        f"kaldığı, {clf_sum['churn_yes_count']:,} müşterinin ise (%{clf_sum['churn_rate_pct']:.1f}) abonelikten ayrıldığı "
        f"görülmektedir. Bu orta düzey sınıf dengesizliği (yaklaşık 3:1), model değerlendirmesinde yalnızca Doğruluk (Accuracy) "
        f"yerine ROC-AUC, PR-AUC, Recall ve F1-Skoru metriklerinin birlikte izlenmesini zorunlu kılmaktadır."
    )
    add_figure(
        doc,
        FIG_CLF / "01_class_distribution.png",
        "Şekil 2.1: Telekomünikasyon müşteri kaybı (Churn) hedef değişkeninin sınıf sayıları ve yüzdesel dağılımı.",
        width_inches=5.8,
    )
    add_body_p(
        doc,
        f"Sayısal özelliklerin yoğunluk grafikleri çok net davranışsal örüntüler ortaya koymaktadır: Ayrılan müşterilerin "
        f"ortalama abonelik süresi {clf_sum['mean_tenure_churn']:.1f} ay iken, kalan müşterilerde bu süre "
        f"{clf_sum['mean_tenure_retain']:.1f} aydır. Benzer şekilde ayrılan müşterilerin ortalama aylık faturası "
        f"${clf_sum['mean_monthly_churn']:.2f} olup, kalan müşterilerin (${clf_sum['mean_monthly_retain']:.2f}) belirgin "
        f"biçimde üzerindedir. Kısacası ilk 12 ay içindeki yüksek faturalı aboneler en kırılgan grubu oluşturmaktadır."
    )
    add_figure(
        doc,
        FIG_CLF / "02_numerical_vs_churn.png",
        "Şekil 2.2: Abonelik süresi (tenure), aylık ücret (MonthlyCharges) ve toplam ödeme (TotalCharges) dağılımlarının Churn durumuna göre karşılaştırılması."
    )
    add_body_p(
        doc,
        f"Kategorik değişken analizinde sözleşme türü en güçlü ayrıştırıcı olarak öne çıkmaktadır: Aylık (Month-to-month) "
        f"sözleşmeli müşterilerde kayıp oranı %{clf_sum['contract_churn_rates_pct'].get('Month-to-month', 0):.1f} iken, "
        f"1 yıllık sözleşmelerde %{clf_sum['contract_churn_rates_pct'].get('One year', 0):.1f}'e ve 2 yıllık sözleşmelerde "
        f"%{clf_sum['contract_churn_rates_pct'].get('Two year', 0):.1f}'e düşmektedir. Ayrıca Fiber Optik internet kullanıcıları "
        f"(%{clf_sum['internet_churn_rates_pct'].get('Fiber optic', 0):.1f}), Elektronik Çek ile ödeme yapanlar ve teknik "
        f"destek almayan aboneler en yüksek kayıp riskini taşımaktadır."
    )
    add_figure(
        doc,
        FIG_CLF / "03_categorical_churn_rates.png",
        "Şekil 2.3: Sözleşme türü, internet hizmeti, ödeme yöntemi ve teknik destek durumuna göre müşteri kayıp oranları."
    )
    add_figure(
        doc,
        FIG_CLF / "04_tenure_contract_heatmap.png",
        "Şekil 2.4: Abonelik süresi × sözleşme türü bazlı Churn risk ısı haritası ve önemli özelliklerin korelasyon matrisi."
    )

    add_styled_heading(doc, "2.4 Sınıflandırma Algoritmaları ve Sonuçlar", level=2)
    add_body_p(
        doc,
        "Sınıflandırma problemi için doğrusal (Logistic Regression), mesafe tabanlı (KNN), çekirdek tabanlı (SVM - RBF), "
        "karar ağacı (Decision Tree) ve topluluk öğrenmesi (Random Forest, Gradient Boosting, XGBoost) ailelerinden toplam "
        "7 algoritma 5 katlı katmanlı çapraz doğrulama (Stratified 5-Fold CV) ve GridSearchCV ile değerlendirilmiştir."
    )

    clf_table_rows = [
        [
            r["Model"],
            f"{r['CV_ROC_AUC_Mean']:.4f} ± {r['CV_ROC_AUC_Std']:.4f}",
            f"{r['ROC_AUC']:.4f}",
            f"{r['PR_AUC']:.4f}",
            f"%{r['Accuracy']*100:.2f}",
            f"{r['Precision']:.4f}",
            f"{r['Recall']:.4f}",
            f"{r['F1_Score']:.4f}",
        ]
        for r in clf_res
    ]
    add_styled_table(
        doc,
        ["Model", "5-Fold CV AUC", "Test ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1-Score"],
        clf_table_rows,
        highlight_row=0,
    )

    best_clf_params = clf_info["best_params"].get(clf_best["Model"], {})
    clf_params_str = ", ".join(f"{k}={v}" for k, v in best_clf_params.items()) if best_clf_params else "Varsayılan"
    add_callout_box(
        doc,
        f"SINIFLANDIRMA EN İYİ MODEL VE KARAR EŞİĞİ ANALİZİ: {clf_best['Model']}",
        f"En yüksek ayırt etme gücüne {clf_best['Model']} modeli ulaşmıştır (Optimal hiperparametreler: {clf_params_str}). "
        f"Test setinde ROC-AUC = {clf_best['ROC_AUC']:.4f}, PR-AUC = {clf_best['PR_AUC']:.4f} ve Doğruluk = %{clf_best['Accuracy']*100:.2f} "
        f"elde edilmiştir. Varsayılan τ = 0.50 eşiğinde Recall = %{clf_def['recall']*100:.1f} ve F1 = {clf_def['f1']:.4f} iken, "
        f"karar eşiği F1-optimal değer olan τ = {clf_opt['threshold']:.2f} seviyesine çekildiğinde ayrılacak müşterileri "
        f"yakalama oranı (Recall) %{clf_opt['recall']*100:.1f}'e, F1-Skoru ise {clf_opt['f1']:.4f}'e yükselmektedir. "
        f"Müşteri kaybının maliyeti kampanya maliyetinden yüksek olduğundan optimize edilmiş eşik iş açısından çok daha değerlidir.",
        fill="EAFAF1",
        border="1E8449",
    )

    add_figure(
        doc,
        FIG_CLF / "05_model_comparison.png",
        "Şekil 2.5: 7 farklı sınıflandırma modelinin ROC-AUC, Doğruluk (Accuracy) ve F1-Skoru metrikleriyle karşılaştırılması."
    )
    add_figure(
        doc,
        FIG_CLF / "06_roc_and_pr_curves.png",
        "Şekil 2.6: Tüm sınıflandırma modelleri için test seti ROC ve Precision-Recall (PR) eğrileri."
    )
    add_figure(
        doc,
        FIG_CLF / "07_confusion_matrices.png",
        "Şekil 2.7: En iyi sınıflandırma modeli için varsayılan (τ=0.50) ve F1-optimize karar eşiklerinde karışıklık matrisleri.",
        width_inches=5.9,
    )
    add_figure(
        doc,
        FIG_CLF / "08_threshold_analysis.png",
        "Şekil 2.8: Olasılık eşik değerine (τ) bağlı olarak Precision, Recall, F1-Skoru ve Accuracy değişimi.",
        width_inches=5.5,
    )
    add_figure(
        doc,
        FIG_CLF / "09_feature_importance.png",
        "Şekil 2.9: Permutation Importance yöntemiyle müşteri kaybını en çok etkileyen ilk 12 özellik.",
        width_inches=5.7,
    )

    doc.add_page_break()

    # =========================================================================
    # BÖLÜM 3: GENEL DEĞERLENDİRME VE TESLİM BİLGİLERİ
    # =========================================================================
    add_styled_heading(doc, "BÖLÜM 3: GENEL DEĞERLENDİRME VE SONUÇ", level=1)
    add_body_p(
        doc,
        "Bu çalışmada iki farklı sektöre ait gerçek dünya veri seti üzerinde kapsamlı keşifsel veri analizi, "
        "alan bilgisine dayalı özellik mühendisliği, veri sızıntısına karşı korumalı Pipeline mimarisi ve sistematik "
        "model karşılaştırması gerçekleştirilmiştir. Elde edilen temel bulgular ve stratejik öneriler aşağıda özetlenmiştir:"
    )
    add_bullet(
        doc,
        "Regresyon Çalışması (Sağlık Sigortası): ",
        f"Sigara kullanımı ile obezite (BMI ≥ 30) arasındaki doğrusal olmayan etkileşimin modellenmesi performansı belirgin "
        f"biçimde artırmıştır. {reg_best['Model']} modeli R² = {reg_best['Test_R2']:.4f} ve MAE = ${reg_best['MAE']:,.0f} "
        f"ile en güvenilir maliyet tahminini sağlamıştır. Sigorta kurumları sigarayı bırakma ve sağlıklı yaşam teşvik "
        f"programlarıyla özellikle obez sigara içicisi segmentindeki yüksek hasar maliyetlerini azaltabilir."
    )
    add_bullet(
        doc,
        "Sınıflandırma Çalışması (Müşteri Kaybı): ",
        f"Sözleşme türü, abonelik süresi ve fiber internet/teknik destek eksikliği müşteri kaybının ana belirleyicileridir. "
        f"{clf_best['Model']} modeli ROC-AUC = {clf_best['ROC_AUC']:.4f} başarımına ulaşmış; karar eşiği τ = {clf_opt['threshold']:.2f} "
        f"olarak optimize edildiğinde ayrılma riski taşıyan müşterilerin %{clf_opt['recall']*100:.1f}'i önceden yakalanabilmiştir. "
        f"İşletmeler aylık sözleşmeli ve ilk 12 ayındaki fiber abonelerine uzun vadeli indirimli geçiş ve ücretsiz teknik "
        f"destek paketleri sunarak kayıp oranını önemli ölçüde düşürebilir."
    )
    add_bullet(
        doc,
        "Kullanılan Teknolojiler ve Tekrarlanabilirlik: ",
        "Python 3.10, Pandas, NumPy, Scikit-Learn, XGBoost, SciPy, Matplotlib ve Seaborn kütüphaneleri kullanılmıştır. "
        "Tüm rastgelelik çekirdekleri (random_state=42) sabitlenmiş, analiz betikleri, çalıştırılmış Jupyter Notebook "
        "dosyaları, veri setleri ve yüksek çözünürlüklü grafikler aşağıdaki GitHub deposunda eksiksiz paylaşılmıştır."
    )

    add_callout_box(
        doc,
        "GITHUB DEPOSU VE KOD ERİŞİMİ",
        f"Öğrenci: Mahmut Durmaz (25430070071) — Bilişim Sistemleri ve Teknolojileri\n"
        f"GitHub Deposu: {GITHUB_URL}\n"
        f"Depo İçeriği: README.md (Teknik Dokümantasyon ve Diyagramlar), data/ (Veri Setleri), "
        f"src/ (Python Analiz Kodları), notebooks/ (Çalıştırılmış Jupyter Notebook'lar), "
        f"figures/ (18 adet EDA ve Sonuç Grafiği), results/ (Model Metrikleri) ve rapor/ (DOCX Proje Raporu)."
    )

    out_path = REPORT_DIR / "Veri_Analizi_Final_Projesi_Mahmut_Durmaz.docx"
    doc.save(out_path)
    print(f"[TAMAMLANDI] Rapor kaydedildi: {out_path}")
    return out_path


if __name__ == "__main__":
    build_report()
