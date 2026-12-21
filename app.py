import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import klasik_model as km

# ==========================================
# SAYFA AYARLARI VE MODERN TASARIM (CSS)
# ==========================================
st.set_page_config(
    page_title="GES Kirlilik Analizi | Klasik Görüntü İşleme",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern, temiz ve sunuma uygun gorunum icin ozel CSS
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #f8fafc;
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(14, 165, 233, 0.14));
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
    }
    .karar-kutu-kirli {
        background: rgba(239, 68, 68, 0.16);
        border-left: 5px solid #ef4444;
        border-radius: 10px;
        padding: 14px 18px;
        color: #fecaca;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 14px;
    }
    .karar-kutu-temiz {
        background: rgba(34, 197, 94, 0.16);
        border-left: 5px solid #22c55e;
        border-radius: 10px;
        padding: 14px 18px;
        color: #bbf7d0;
        font-weight: 600;
        font-size: 1.05rem;
        margin-bottom: 14px;
    }
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.85rem !important;
        color: #cbd5e1 !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        color: #f8fafc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# KLASIK GORUNTU ISLEME FONKSIYONLARI
# ==========================================
def dosyadan_goruntu_oku(dosya_yolu):
    """Turkce karakterli klasor yollarinda hata vermeden OpenCV ile goruntu okur."""
    veri = np.fromfile(dosya_yolu, dtype=np.uint8)
    goruntu = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    return goruntu


def bayttan_goruntu_oku(yuklenen_dosya):
    """Kamera veya dosya yukleyiciden gelen baytlari OpenCV BGR goruntusune cevirir."""
    bayt_dizisi = np.asarray(bytearray(yuklenen_dosya.read()), dtype=np.uint8)
    goruntu = cv2.imdecode(bayt_dizisi, cv2.IMREAD_COLOR)
    return goruntu


def kir_analizi_yap(
    goruntu_bgr,
    b_esik=133,
    v_esik=175,
    s_esik=45,
    satir_sayisi=3,
    sutun_sayisi=4,
    genel_karar_esigi=12.0,
    bolge_karar_esigi=28.0,
    ust_arkaplan_ele=True,
    cerceve_temizle=True,
):
    """Gunes panelinde klasik goruntu isleme ile kir maskesi ve bolgesel analiz uretir."""
    # 1) Standart boyuta getir (600x400) ve gurultuyu azalt
    panel_bgr = cv2.resize(goruntu_bgr, (600, 400))
    bulanik = cv2.GaussianBlur(panel_bgr, (5, 5), 0)

    # 2) HSV ve LAB renk uzaylarina donustur
    hsv = cv2.cvtColor(bulanik, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bulanik, cv2.COLOR_BGR2LAB)
    h_kanali, s_kanali, v_kanali = cv2.split(hsv)
    l_kanali, a_kanali, b_kanali = cv2.split(lab)

    # 3) 3 Katmanli Kir Maskesi: Sari toz (LAB-b) + Mat gri toz (HSV/LAB) + Beyaz kus pisligi (HSV + Top-Hat)
    toz_sari = cv2.inRange(b_kanali, b_esik, 255)
    toz_gri = cv2.bitwise_and(
        cv2.inRange(v_kanali, 120, 255),
        cv2.bitwise_and(cv2.inRange(s_kanali, 0, 36), cv2.inRange(b_kanali, 124, 255)),
    )
    toz_maskesi = cv2.bitwise_or(toz_sari, toz_gri)

    parlak_maske = cv2.inRange(v_kanali, v_esik, 255)
    dusuk_doygunluk = cv2.inRange(s_kanali, 0, s_esik)
    beyaz_maske = cv2.bitwise_and(parlak_maske, dusuk_doygunluk)

    # White Top-Hat: koyu mavi hucre uzerindeki yari saydam yerel kus pisligini one cikarir
    tophat_cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    tophat = cv2.morphologyEx(v_kanali, cv2.MORPH_TOPHAT, tophat_cekirdek)
    yerel_parlak = cv2.bitwise_and(cv2.inRange(tophat, 50, 255), cv2.inRange(s_kanali, 0, 75))
    tum_beyaz = cv2.bitwise_or(beyaz_maske, yerel_parlak)

    # 4) Coklu paneldeki kalin beyaz aluminyum cerceveleri yonlu morfoloji ile otomatik bul ve cikar
    cerceve_maskesi = np.zeros_like(tum_beyaz)
    if cerceve_temizle:
        # Genis toz/bulut alanlarini (31x31) koru, sadece ince ve cok uzun (>=180px yatay / >=140px dikey) duz seritleri sil
        genis_alanlar = cv2.morphologyEx(tum_beyaz, cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
        ince_beyazlar = cv2.subtract(tum_beyaz, genis_alanlar)
        ince_genis = cv2.dilate(ince_beyazlar, np.ones((5, 5), np.uint8), iterations=1)
        yatay_cerceve = cv2.morphologyEx(ince_genis, cv2.MORPH_OPEN, np.ones((1, 180), np.uint8))
        dikey_cerceve = cv2.morphologyEx(ince_genis, cv2.MORPH_OPEN, np.ones((140, 1), np.uint8))
        cerceve_maskesi = cv2.bitwise_or(yatay_cerceve, dikey_cerceve)
        cerceve_maskesi = cv2.dilate(cerceve_maskesi, np.ones((13, 13), np.uint8), iterations=1)

    ham_maske = cv2.bitwise_or(toz_maskesi, tum_beyaz)
    if cerceve_temizle:
        ham_maske = cv2.bitwise_and(ham_maske, cv2.bitwise_not(cerceve_maskesi))

    # 5) Ust kenara degen genis gokyuzu/cati alanini (istenirse) ele
    if ust_arkaplan_ele:
        bilesen_sayisi, etiketler, istatistikler, _ = cv2.connectedComponentsWithStats(ham_maske, connectivity=8)
        temiz_maske = np.zeros_like(ham_maske)
        yukseklik, genislik = ham_maske.shape
        for i in range(1, bilesen_sayisi):
            x, y, w, h, alan = istatistikler[i]
            if y == 0 and alan > (yukseklik * genislik * 0.12) and h < (yukseklik * 0.65):
                continue
            temiz_maske[etiketler == i] = 255
    else:
        temiz_maske = ham_maske.copy()

    # 6) Otomatik panel alani maskesi (cati/beton/ray gibi panel disi alanlari cikarir)
    panel_maskesi = km.panel_alani_bul(panel_bgr)

    # 7) Morfolojik acma (hucre cizgilerini siler), kapama, panel alaniyla sinirlama ve hucre koselerini eleme
    cekirdek_acma = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cekirdek_kapama = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    acma_sonrasi = cv2.morphologyEx(temiz_maske, cv2.MORPH_OPEN, cekirdek_acma)
    son_maske = cv2.morphologyEx(acma_sonrasi, cv2.MORPH_CLOSE, cekirdek_kapama)
    son_maske = cv2.bitwise_and(son_maske, panel_maskesi)
    son_maske = km.hucre_koselerini_temizle(son_maske)

    # 8) Kenar payini disarida birakarak (ROI) 3x4 bolgesel analiz yap
    panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    roi_rgb = panel_rgb[30:370, 30:570].copy()
    roi_maske = son_maske[30:370, 30:570]
    roi_panel = panel_maskesi[30:370, 30:570]

    # Panel disi arka plani gorselde karart ki sadece panel caminin analiz edildigi net gorunsun
    gorsel_taban = roi_rgb.copy()
    gorsel_taban[roi_panel == 0] = (gorsel_taban[roi_panel == 0] * 0.25).astype(np.uint8)

    # Kir maskesini orijinal panel uzerine yari saydam kirmizi olarak bindir
    kirmizi_katman = gorsel_taban.copy()
    kirmizi_katman[roi_maske == 255] = [239, 68, 68]
    maske_bindirme = cv2.addWeighted(gorsel_taban, 0.65, kirmizi_katman, 0.35, 0)

    # Izgara hucrelerinin kirlilik yuzdelerini SADECE panel pikselleri uzerinden hesapla
    rh, rw = roi_maske.shape
    bh = rh // satir_sayisi
    bw = rw // sutun_sayisi

    oran_matrisi = np.zeros((satir_sayisi, sutun_sayisi), dtype=np.float32)
    renkli_katman = gorsel_taban.copy()
    bolge_listesi = []

    for r in range(satir_sayisi):
        for c in range(sutun_sayisi):
            y1 = r * bh
            y2 = (r + 1) * bh
            x1 = c * bw
            x2 = (c + 1) * bw

            hucre_kir = roi_maske[y1:y2, x1:x2]
            hucre_panel = roi_panel[y1:y2, x1:x2]
            panel_piksel = cv2.countNonZero(hucre_panel)
            if panel_piksel > (hucre_panel.size * 0.15):
                oran = (cv2.countNonZero(hucre_kir) / panel_piksel) * 100.0
            else:
                oran = 0.0
            oran_matrisi[r, c] = oran
            bolge_listesi.append((oran, r + 1, c + 1))

            if oran < 5.0:
                renk = (34, 197, 94)    # Yesil (Temiz)
            elif oran < 15.0:
                renk = (245, 158, 11)   # Sari (Hafif Kirli)
            else:
                renk = (239, 68, 68)    # Kirmizi (Yogun Kirli)

            # SADECE panel piksellerini renklendir; panel disindaki beton/cati asla boyanmaz!
            panel_ic_maske = (hucre_panel == 255)
            renkli_katman[y1:y2, x1:x2][panel_ic_maske] = renk

    bolgesel_gorsel = cv2.addWeighted(gorsel_taban, 0.65, renkli_katman, 0.35, 0)

    # Izgara cizgileri ve yuzde yazilarini ekle
    for r in range(satir_sayisi):
        for c in range(sutun_sayisi):
            y1 = r * bh
            y2 = (r + 1) * bh
            x1 = c * bw
            x2 = (c + 1) * bw
            oran = oran_matrisi[r, c]

            cv2.rectangle(bolgesel_gorsel, (x1, y1), (x2, y2), (255, 255, 255), 2)
            metin = f"%{oran:.1f}"
            cv2.putText(bolgesel_gorsel, metin, (x1 + 14, y1 + bh // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(bolgesel_gorsel, metin, (x1 + 14, y1 + bh // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Leke sayisi, en buyuk tekil leke alani ve genel metrikler (sadece panel alani uzerinden)
    konturlar, _ = cv2.findContours(roi_maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leke_sayisi = len(konturlar)
    en_buyuk_leke = max([cv2.contourArea(k) for k in konturlar], default=0.0)
    toplam_panel_piksel = max(1, cv2.countNonZero(roi_panel))
    genel_oran = (cv2.countNonZero(roi_maske) / toplam_panel_piksel) * 100.0
    max_bolge = float(np.max(oran_matrisi))
    bolge_listesi.sort(reverse=True)

    # Yerel kus pisligi kurali: coklu panelde genel yuzde dusuk kalsa bile belirgin tekil leke (>350px ve bolge>=%6) varsa uyar
    yerel_leke_var = (max_bolge >= 6.0) and (en_buyuk_leke >= 350.0) and (genel_oran < 5.0)
    temizlik_gerekli = (genel_oran >= genel_karar_esigi) or (max_bolge >= bolge_karar_esigi) or yerel_leke_var

    return {
        "roi_rgb": roi_rgb,
        "cerceve_maskesi": cerceve_maskesi[30:370, 30:570],
        "ham_maske": ham_maske[30:370, 30:570],
        "acma_sonrasi": acma_sonrasi[30:370, 30:570],
        "son_maske": roi_maske,
        "maske_bindirme": maske_bindirme,
        "bolgesel_gorsel": bolgesel_gorsel,
        "oran_matrisi": oran_matrisi,
        "genel_oran": genel_oran,
        "max_bolge": max_bolge,
        "leke_sayisi": leke_sayisi,
        "bolge_listesi": bolge_listesi,
        "temizlik_gerekli": temizlik_gerekli,
        "b_kanali": b_kanali,
        "v_kanali": v_kanali,
        "s_kanali": s_kanali,
    }


def isi_haritasi_figuru_uret(oran_matrisi):
    """Bolgesel kirlilik matrisi icin koyu temaya uyumlu isi haritasi cizer."""
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    gorsel = ax.imshow(oran_matrisi, cmap="YlOrRd", vmin=0, vmax=60)
    for r in range(oran_matrisi.shape[0]):
        for c in range(oran_matrisi.shape[1]):
            deger = oran_matrisi[r, c]
            yazi_rengi = "white" if deger > 35 else "black"
            ax.text(c, r, f"%{deger:.1f}", ha="center", va="center", color=yazi_rengi, fontsize=11, fontweight="bold")

    ax.set_xticks(range(oran_matrisi.shape[1]))
    ax.set_yticks(range(oran_matrisi.shape[0]))
    ax.set_xticklabels([f"Sütun {i+1}" for i in range(oran_matrisi.shape[1])], color="#e2e8f0")
    ax.set_yticklabels([f"Satır {i+1}" for i in range(oran_matrisi.shape[0])], color="#e2e8f0")
    ax.set_title("Bölgesel Kirlilik Isı Haritası (%)", color="#f8fafc", fontsize=12, pad=10)

    cbar = fig.colorbar(gorsel, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#e2e8f0")
    plt.tight_layout()
    return fig


# ==========================================
# UST BASLIK (HERO ALANI)
# ==========================================
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">☀️ Güneş Panellerinde Kirlenme Tespiti ve Bölgesel Analiz</div>
        <p class="hero-sub">
            Derin öğrenme kullanmadan, tamamen <b>klasik görüntü işleme</b> (LAB/HSV renk uzayları, eşikleme, morfolojik açma-kapama ve bölgesel ızgara analizi) ile canlı güneş paneli kirlilik tespiti.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# YAN MENU (GORUNTU KAYNAGI VE ESIK AYARLARI)
# ==========================================
st.sidebar.header("🎛️ Görüntü Kaynağı")
kaynak_secimi = st.sidebar.radio(
    "Analiz edilecek fotoğrafı seçin:",
    ["📁 Veri Setinden Örnek Seç", "📷 Kamera ile Fotoğraf Çek", "📤 Bilgisayardan Yükle"],
)

st.sidebar.divider()
st.sidebar.header("⚙️ Klasik CV Eşik Ayarları")
b_esik = st.sidebar.slider("LAB-b Eşiği (Toz / Çamur)", 115, 160, 131, help="128 nötrdür; 131 üstü sarı/kahverengi toz bölgelerini yakalar.")
v_esik = st.sidebar.slider("HSV-V Eşiği (Parlak Leke)", 120, 230, 175, help="Kuş pisliği gibi yüksek parlaklıktaki lekeler için alt sınır.")
s_esik = st.sidebar.slider("HSV-S Üst Sınırı (Düşük Doygunluk)", 15, 100, 45, help="Beyaz/gri lekelerin renk doygunluğu düşüktür.")

st.sidebar.divider()
st.sidebar.header("📐 Izgara ve Karar Eşikleri")
satir_sayisi = st.sidebar.selectbox("Izgara Satır Sayısı", [2, 3, 4], index=1)
sutun_sayisi = st.sidebar.selectbox("Izgara Sütun Sayısı", [3, 4, 5], index=1)
genel_karar_esigi = st.sidebar.slider("Genel Kirlilik Karar Eşiği (%)", 5.0, 30.0, 12.0, 1.0)
bolge_karar_esigi = st.sidebar.slider("Tek Bölge (Hot-Spot) Eşiği (%)", 10.0, 50.0, 28.0, 1.0)
ust_arkaplan_ele = st.sidebar.checkbox("Üst kenardaki gökyüzü/çatı arka planını ele", value=True)
cerceve_temizle = st.sidebar.checkbox("Çoklu panel beyaz çerçevelerini temizle (2+ panel)", value=True, help="Aynı fotoğrafta 2 veya daha fazla panel varsa aradaki kalın beyaz alüminyum şeritleri yönlü morfoloji ile eler.")

with st.sidebar.expander("✂️ Tek Panele Odaklan (Kırpma / ROI)"):
    st.caption("Fotoğrafta birden fazla panel varsa incelemek istediğin tek paneli seç:")
    kirp_yatay = st.slider("Yatay Aralık (%)", 0, 100, (0, 100))
    kirp_dikey = st.slider("Dikey Aralık (%)", 0, 100, (0, 100))

# ==========================================
# GORUNTUYU AL
# ==========================================
secili_bgr = None
goruntu_adi = ""

VERI_KLASORU = os.path.join("data", "raw")
ETIKET_DOSYASI = os.path.join("data", "labels.csv")

if kaynak_secimi == "📁 Veri Setinden Örnek Seç":
    if os.path.isdir(VERI_KLASORU):
        dosyalar = sorted([f for f in os.listdir(VERI_KLASORU) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        varsayilan_indeks = dosyalar.index("kus_pisligi_03.jpg") if "kus_pisligi_03.jpg" in dosyalar else 0
        secilen_dosya = st.sidebar.selectbox("Örnek panel fotoğrafı:", dosyalar, index=varsayilan_indeks)
        secili_bgr = dosyadan_goruntu_oku(os.path.join(VERI_KLASORU, secilen_dosya))
        goruntu_adi = secilen_dosya
    else:
        st.warning("`data/raw` klasörü bulunamadı.")

elif kaynak_secimi == "📷 Kamera ile Fotoğraf Çek":
    st.info("Tarayıcı kamera iznini onaylayıp güneş panelinin (veya test yüzeyinin) fotoğrafını çekin.")
    kamera_foto = st.camera_input("Canlı Kamera Çekimi")
    if kamera_foto is not None:
        secili_bgr = bayttan_goruntu_oku(kamera_foto)
        goruntu_adi = "Kamera_Cekimi.jpg"

elif kaynak_secimi == "📤 Bilgisayardan Yükle":
    yuklenen = st.file_uploader("Bir güneş paneli fotoğrafı yükleyin (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if yuklenen is not None:
        secili_bgr = bayttan_goruntu_oku(yuklenen)
        goruntu_adi = yuklenen.name

# ==========================================
# ANALIZ VE SONUC EKRANI
# ==========================================
if secili_bgr is not None:
    # Kullanici kirpma (ROI) sectiyse goruntuyu kirp
    h_orig, w_orig = secili_bgr.shape[:2]
    y1_k = int(h_orig * kirp_dikey[0] / 100.0)
    y2_k = max(y1_k + 20, int(h_orig * kirp_dikey[1] / 100.0))
    x1_k = int(w_orig * kirp_yatay[0] / 100.0)
    x2_k = max(x1_k + 20, int(w_orig * kirp_yatay[1] / 100.0))
    islenen_bgr = secili_bgr[y1_k:y2_k, x1_k:x2_k]

    sonuc = kir_analizi_yap(
        islenen_bgr,
        b_esik=b_esik,
        v_esik=v_esik,
        s_esik=s_esik,
        satir_sayisi=satir_sayisi,
        sutun_sayisi=sutun_sayisi,
        genel_karar_esigi=genel_karar_esigi,
        bolge_karar_esigi=bolge_karar_esigi,
        ust_arkaplan_ele=ust_arkaplan_ele,
        cerceve_temizle=cerceve_temizle,
    )

    # Egitilmis Klasik Karar Agaci tahmini (90 gercek goruntuyle egitilmis)
    model_paketi = km.modeli_yukle()
    agac_karar = None
    agac_guven = None
    ozellik_tablosu = None
    if model_paketi is not None:
        ozellik_vektor = km.ozellik_cikar(islenen_bgr, b_esik=b_esik, v_esik=v_esik, s_esik=s_esik)
        oz_df = pd.DataFrame([ozellik_vektor], columns=km.OZELLIK_ADLARI)
        agac = model_paketi["karar_agaci"]
        agac_tahmin = agac.predict(oz_df)[0]
        agac_olasilik = agac.predict_proba(oz_df)[0]
        agac_karar = (agac_tahmin == "Evet")
        agac_guven = float(np.max(agac_olasilik)) * 100.0
        ozellik_tablosu = pd.DataFrame({"Klasik OpenCV Özelliği": km.OZELLIK_ADLARI, "Ölçülen Değer": ozellik_vektor})

    # Karar Banneri (Kural + Egitilmis Karar Agaci birlikte gosterilir)
    en_kirli = sonuc["bolge_listesi"][0]
    model_notu = ""
    if agac_karar is not None:
        agac_etiket = "Kirli" if agac_karar else "Temiz"
        model_notu = f" | 🌳 Karar Ağacı: {agac_etiket} (%{agac_guven:.0f})"

    nihai_kirli = sonuc["temizlik_gerekli"] or (agac_karar is True)
    if nihai_kirli:
        st.markdown(
            f'<div class="karar-kutu-kirli">⚠️ TEMİZLİK GEREKLİ — {goruntu_adi} | Genel: %{sonuc["genel_oran"]:.1f} | En Kirli Bölge: %{en_kirli[0]:.1f}{model_notu}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="karar-kutu-temiz">✅ PANEL TEMİZ (BAKIM GEREKMİYOR) — {goruntu_adi} | Genel: %{sonuc["genel_oran"]:.1f} | En Kirli Bölge: %{en_kirli[0]:.1f}{model_notu}</div>',
            unsafe_allow_html=True,
        )

    # KPI Kartlari
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Genel Kirlilik", f"%{sonuc['genel_oran']:.2f}")
    k2.metric("En Kirli Bölge", f"%{sonuc['max_bolge']:.2f}")
    k3.metric("Leke Sayısı", f"{sonuc['leke_sayisi']} adet")
    if agac_karar is not None:
        k4.metric("Karar Ağacı", "Kirli" if agac_karar else "Temiz")
    else:
        k4.metric("Bakım Kararı", "Kirli" if sonuc["temizlik_gerekli"] else "Temiz")

    # Sekmeler
    sekme1, sekme2, sekme3, sekme4, sekme5 = st.tabs([
        "🗺️ Bölgesel Analiz",
        "🧪 Maske & Morfoloji",
        "🎨 Renk Kanalları",
        "🌳 Karar Ağacı (240)",
        "🎯 Piksel Doğrulama (IoU)",
    ])

    with sekme1:
        col1, col2 = st.columns(2)
        with col1:
            st.image(sonuc["bolgesel_gorsel"], caption="Bölgesel Kirlilik Izgarası (Yeşil < %5 | Sarı %5–%15 | Kırmızı > %15)", use_container_width=True)
        with col2:
            fig_isi = isi_haritasi_figuru_uret(sonuc["oran_matrisi"])
            st.pyplot(fig_isi)
            plt.close(fig_isi)

        st.subheader("En Kirli 3 Bölge Öncelik Sırası")
        en_kirli_3 = sonuc["bolge_listesi"][:3]
        tablo_verisi = []
        for sira, (oran, r_no, c_no) in enumerate(en_kirli_3, start=1):
            durum = "Acil Temizlik" if oran >= 15 else ("İzlenmeli" if oran >= 5 else "Temiz")
            tablo_verisi.append({"Öncelik": sira, "Bölge (Satır, Sütun)": f"({r_no}, {c_no})", "Kirlilik Oranı (%)": round(oran, 2), "Durum": durum})
        st.dataframe(pd.DataFrame(tablo_verisi), use_container_width=True, hide_index=True)

    with sekme2:
        st.caption("Sunumda adım adım göstermek için: Silinen Çerçeveler → Ham Eşikleme → Morfolojik Açma → Son Maske → Panel Üzerinde Gösterim")
        m0, m1, m2, m3, m4 = st.columns(5)
        m0.image(sonuc["cerceve_maskesi"], caption="0. Silinen Çerçeveler", use_container_width=True)
        m1.image(sonuc["ham_maske"], caption="1. Ham Kir Maskesi", use_container_width=True)
        m2.image(sonuc["acma_sonrasi"], caption="2. MORPH_OPEN Sonrası", use_container_width=True)
        m3.image(sonuc["son_maske"], caption="3. MORPH_CLOSE (Son)", use_container_width=True)
        m4.image(sonuc["maske_bindirme"], caption="4. Panel Üzerinde Kir", use_container_width=True)

    with sekme3:
        st.caption("Temiz güneş panelleri koyu mavi (düşük b), toz sarı/kahverengi (yüksek b), kuş pisliği ise parlak beyazdır (yüksek V, düşük S).")
        r1, r2, r3 = st.columns(3)
        r1.image(sonuc["b_kanali"], caption="LAB - b Kanalı (Mavi < 128 < Sarı/Toz)", use_container_width=True)
        r2.image(sonuc["v_kanali"], caption="HSV - V Kanalı (Parlaklık)", use_container_width=True)
        r3.image(sonuc["s_kanali"], caption="HSV - S Kanalı (Doygunluk)", use_container_width=True)

    with sekme4:
        if model_paketi is not None:
            st.success(
                f"{model_paketi['egitim_sayisi'] + model_paketi['test_sayisi']} gerçek güneş paneli görüntüsü ({model_paketi['egitim_sayisi']} Eğitim / {model_paketi['test_sayisi']} Test) ile eğitilen klasik **Karar Ağacı Test Doğruluğu: %{model_paketi['dogruluk_agac']}** | **3 Sınıf (Temiz/Tozlu/Kuş Pisliği): %{model_paketi['dogruluk_rf_sinif']}**"
            )
            c_sol, c_sag = st.columns(2)
            with c_sol:
                st.subheader("Bu Görüntüden Çıkarılan 10 Klasik Özellik")
                if ozellik_tablosu is not None:
                    st.dataframe(ozellik_tablosu, use_container_width=True, hide_index=True)
            with c_sag:
                st.subheader("Öğrenilen IF / ELSE Kuralları")
                st.code(model_paketi["agac_kurallari"], language="text")

            diyagram_yolu = os.path.join("outputs", "05_karar_agaci_diyagrami.png")
            if os.path.exists(diyagram_yolu):
                st.image(diyagram_yolu, caption="Klasik OpenCV Özellikleriyle Eğitilen Karar Ağacı Diyagramı", use_container_width=True)

        toplu_csv = os.path.join("outputs", "05_toplu_sonuclar.csv")
        if os.path.exists(toplu_csv):
            df_toplu = pd.read_csv(toplu_csv)
            st.subheader(f"Klasik Özellik Veri Seti ({len(df_toplu)} kayıt)")
            st.dataframe(df_toplu, use_container_width=True, hide_index=True)

    with sekme5:
        piksel_csv = os.path.join("outputs", "06_piksel_dogrulama_sonuclari.csv")
        piksel_img = os.path.join("outputs", "06_piksel_dogrulama_gorseller.png")
        if os.path.exists(piksel_csv):
            df_p = pd.read_csv(piksel_csv)
            kirli_p = df_p[df_p["sinif"] != "Temiz"]
            temiz_p = df_p[df_p["sinif"] == "Temiz"]

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Temiz Panel MAE", f"%{temiz_p['mutlak_hata_%'].mean():.2f}")
            p2.metric("Ort. Precision", f"{kirli_p['precision'].mean():.2f}")
            p3.metric("Ort. F1-Score", f"{kirli_p['f1_score'].mean():.2f}")
            p4.metric("Ort. IoU", f"{kirli_p['iou'].mean():.2f}")

            st.subheader("12 Farklı Panelde Manuel vs. Sistem Karşılaştırması")
            st.dataframe(df_p, use_container_width=True, hide_index=True)

        if os.path.exists(piksel_img):
            st.image(piksel_img, caption="Piksel Örtüşme Haritası: Yeşil (TP) | Kırmızı (FP) | Mavi (FN)", use_container_width=True)
else:
    st.info("Analize başlamak için soldan bir örnek seçin, kamerayla fotoğraf çekin veya bir fotoğraf yükleyin.")
