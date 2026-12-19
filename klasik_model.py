import os
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Ozellik isimleri (sunumda ve karar agacinda okunakli Turkce adlar)
OZELLIK_ADLARI = [
    "toz_orani",
    "beyaz_leke_orani",
    "genel_kir_orani",
    "max_bolge_orani",
    "ortalama_b",
    "ortalama_s",
    "mavi_panel_orani",
    "leke_sayisi",
    "en_buyuk_leke_alani",
    "doku_keskinligi",
]

MODEL_DOSYASI = os.path.join("outputs", "klasik_karar_agaci.joblib")


def dosyadan_oku(dosya_yolu):
    """Turkce karakterli yollarda guvenli OpenCV goruntu okuma."""
    veri = np.fromfile(dosya_yolu, dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def panel_alani_bul(panel_bgr):
    """Panelin mavi/siyah cam yuzeyini bulup dis cerceve ve beton golgesini iceri daraltarak (erode) eler."""
    blur = cv2.GaussianBlur(panel_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    _, _, v_k = cv2.split(hsv)
    _, _, b_k = cv2.split(lab)

    # Sadece gercek panel cami: soguk mavi (b <= 124) veya cok koyu siyah/notr cam (V <= 85 ve b <= 128)
    mavi_cam = cv2.inRange(b_k, 0, 124)
    siyah_cam = cv2.bitwise_and(cv2.inRange(v_k, 0, 85), cv2.inRange(b_k, 0, 128))
    ham_panel = cv2.bitwise_or(mavi_cam, siyah_cam)

    ham_panel = cv2.morphologyEx(ham_panel, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    ham_panel = cv2.morphologyEx(ham_panel, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    konturlar, _ = cv2.findContours(ham_panel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panel_maskesi = np.zeros_like(ham_panel)
    min_alan = panel_bgr.shape[0] * panel_bgr.shape[1] * 0.08
    for k in konturlar:
        if cv2.contourArea(k) >= min_alan:
            cv2.drawContours(panel_maskesi, [k], -1, 255, -1)

    if cv2.countNonZero(panel_maskesi) < (panel_bgr.shape[0] * panel_bgr.shape[1] * 0.15):
        panel_maskesi[:] = 255
    else:
        # Dis kenardaki egik/duz beyaz aluminyum cerceveyi soymak icin iceri dogru daralt (erode)
        pad = cv2.copyMakeBorder(panel_maskesi, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
        pad = cv2.erode(pad, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)), iterations=1)
        panel_maskesi = pad[20:-20, 20:-20]
    return panel_maskesi


def hucre_koselerini_temizle(maske):
    """Kucuk ve geometrik olarak cok duzgun beyaz hucre koselerini (baklava kesisimleri) eler."""
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    yeni_maske = np.zeros_like(maske)
    for k in konturlar:
        alan = cv2.contourArea(k)
        if alan < 45:
            continue  # Cok kucuk piksel gurultusu
        hull = cv2.convexHull(k)
        hull_alani = cv2.contourArea(hull)
        doluluk = (alan / hull_alani) if hull_alani > 0 else 1.0
        # Kucuk/orta boy ve geometrik olarak kusursuz baklava/kare kose ise atla
        if alan < 420 and doluluk > 0.82:
            continue
        cv2.drawContours(yeni_maske, [k], -1, 255, -1)
    return yeni_maske


def cerceve_maskesi_bul(beyaz_maske):
    """Coklu paneldeki cok uzun ve ince beyaz aluminyum cerceveleri yonlu morfoloji ile bulur."""
    genis_alanlar = cv2.morphologyEx(beyaz_maske, cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
    ince_beyazlar = cv2.subtract(beyaz_maske, genis_alanlar)
    ince_genis = cv2.dilate(ince_beyazlar, np.ones((5, 5), np.uint8), iterations=1)

    yatay_cerceve = cv2.morphologyEx(ince_genis, cv2.MORPH_OPEN, np.ones((1, 180), np.uint8))
    dikey_cerceve = cv2.morphologyEx(ince_genis, cv2.MORPH_OPEN, np.ones((140, 1), np.uint8))
    cerceve = cv2.bitwise_or(yatay_cerceve, dikey_cerceve)
    cerceve = cv2.dilate(cerceve, np.ones((13, 13), np.uint8), iterations=1)
    return cerceve


def ozellik_cikar(goruntu_bgr, b_esik=133, v_esik=175, s_esik=45):
    """Bir gunes paneli goruntusunden 10 adet klasik OpenCV ozelligi cikarir."""
    panel = cv2.resize(goruntu_bgr, (600, 400))
    bulanik = cv2.GaussianBlur(panel, (5, 5), 0)

    hsv = cv2.cvtColor(bulanik, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bulanik, cv2.COLOR_BGR2LAB)
    gri = cv2.cvtColor(bulanik, cv2.COLOR_BGR2GRAY)

    h_k, s_k, v_k = cv2.split(hsv)
    l_k, a_k, b_k = cv2.split(lab)

    # 1) 3 Katmanli Kir Maskesi: Sari toz (LAB-b) + Mat gri toz (HSV/LAB) + Beyaz kus pisligi (HSV + Top-Hat)
    toz_sari = cv2.inRange(b_k, b_esik, 255)
    toz_gri = cv2.bitwise_and(
        cv2.inRange(v_k, 120, 255),
        cv2.bitwise_and(cv2.inRange(s_k, 0, 36), cv2.inRange(b_k, 124, 255))
    )
    toz_maskesi = cv2.bitwise_or(toz_sari, toz_gri)

    beyaz_maske = cv2.bitwise_and(cv2.inRange(v_k, v_esik, 255), cv2.inRange(s_k, 0, s_esik))
    tophat = cv2.morphologyEx(v_k, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    yerel_parlak = cv2.bitwise_and(cv2.inRange(tophat, 50, 255), cv2.inRange(s_k, 0, 75))
    tum_beyaz = cv2.bitwise_or(beyaz_maske, yerel_parlak)

    # 2) Kalin panel cercevelerini yonlu morfoloji ile temizle
    cerceve = cerceve_maskesi_bul(tum_beyaz)
    toz_temiz = cv2.bitwise_and(toz_maskesi, cv2.bitwise_not(cerceve))
    beyaz_temiz = cv2.bitwise_and(tum_beyaz, cv2.bitwise_not(cerceve))
    birlesik = cv2.bitwise_or(toz_temiz, beyaz_temiz)

    # 3) Ust kenardaki genis gokyuzu/cati arka planini ele
    bilesen_sayisi, etiketler, istatistikler, _ = cv2.connectedComponentsWithStats(birlesik, connectivity=8)
    temiz_maske = np.zeros_like(birlesik)
    h_img, w_img = birlesik.shape
    for i in range(1, bilesen_sayisi):
        x, y, w, h, alan = istatistikler[i]
        if y == 0 and alan > (h_img * w_img * 0.12) and h < (h_img * 0.65):
            continue
        temiz_maske[etiketler == i] = 255

    # 4) Morfolojik acma (hucre cizgilerini sil), kapama, panel alani sinirlama ve beyaz hucre koselerini eleme
    panel_maskesi = panel_alani_bul(panel)
    cekirdek_acma = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cekirdek_kapama = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    son_maske = cv2.morphologyEx(temiz_maske, cv2.MORPH_OPEN, cekirdek_acma)
    son_maske = cv2.morphologyEx(son_maske, cv2.MORPH_CLOSE, cekirdek_kapama)
    son_maske = cv2.bitwise_and(son_maske, panel_maskesi)
    son_maske = hucre_koselerini_temizle(son_maske)

    # 5) Kenar payini birakarak (ROI) olcumleri yap
    roi_maske = son_maske[30:370, 30:570]
    roi_toz = toz_temiz[30:370, 30:570]
    roi_beyaz = beyaz_temiz[30:370, 30:570]
    roi_b = b_k[30:370, 30:570]
    roi_s = s_k[30:370, 30:570]
    roi_hsv = hsv[30:370, 30:570]
    roi_gri = gri[30:370, 30:570]

    toz_orani = (cv2.countNonZero(roi_toz) / roi_toz.size) * 100.0
    beyaz_leke_orani = (cv2.countNonZero(roi_beyaz) / roi_beyaz.size) * 100.0
    genel_kir_orani = (cv2.countNonZero(roi_maske) / roi_maske.size) * 100.0

    # 3x4 bolgesel maksimum kirlilik
    rh, rw = roi_maske.shape
    bh, bw = rh // 3, rw // 4
    max_bolge_orani = 0.0
    for r in range(3):
        for c in range(4):
            hucre = roi_maske[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            oran = (cv2.countNonZero(hucre) / hucre.size) * 100.0
            if oran > max_bolge_orani:
                max_bolge_orani = oran

    ortalama_b = float(np.mean(roi_b))
    ortalama_s = float(np.mean(roi_s))

    # Saglam koyu mavi gunes hucresi orani
    mavi_maske = cv2.inRange(roi_hsv, np.array([95, 45, 30]), np.array([135, 255, 195]))
    mavi_panel_orani = (cv2.countNonZero(mavi_maske) / mavi_maske.size) * 100.0

    # Kontur (leke) sayisi ve en buyuk leke alani
    konturlar, _ = cv2.findContours(roi_maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leke_sayisi = len(konturlar)
    en_buyuk_leke_alani = 0.0
    for k in konturlar:
        alan = cv2.contourArea(k)
        if alan > en_buyuk_leke_alani:
            en_buyuk_leke_alani = alan

    # Doku keskinligi (Laplacian varyansi)
    doku_keskinligi = float(cv2.Laplacian(roi_gri, cv2.CV_64F).var())

    return [
        round(toz_orani, 3),
        round(beyaz_leke_orani, 3),
        round(genel_kir_orani, 3),
        round(max_bolge_orani, 3),
        round(ortalama_b, 3),
        round(ortalama_s, 3),
        round(mavi_panel_orani, 3),
        int(leke_sayisi),
        round(en_buyuk_leke_alani, 2),
        round(doku_keskinligi, 2),
    ]


def modeli_egit_ve_kaydet(veri_klasoru="data/raw", etiket_csv="data/labels.csv", model_yolu=MODEL_DOSYASI):
    """Veri setinden klasik ozellikleri cikarir, Karar Agaci ve Random Forest egitip kaydeder."""
    df = pd.read_csv(etiket_csv)
    X_listesi = []
    y_ikili = []    # Hayir (Temiz) / Evet (Kirli)
    y_sinif = []    # Temiz / Tozlu / Kus_Pisligi

    for i in range(len(df)):
        satir = df.iloc[i]
        yol = os.path.join(veri_klasoru, satir["dosya_adi"])
        bgr = dosyadan_oku(yol)
        if bgr is None:
            continue
        ozellikler = ozellik_cikar(bgr)
        X_listesi.append(ozellikler)
        y_ikili.append(satir["temizlik_gerekli"])
        y_sinif.append(satir["gercek_sinif"])

    X = pd.DataFrame(X_listesi, columns=OZELLIK_ADLARI)
    y_ikili = np.array(y_ikili)
    y_sinif = np.array(y_sinif)

    # %75 Egitim, %25 Test ayrımı (sinif oranlarini koruyarak)
    X_egit, X_test, y_egit_i, y_test_i, y_egit_s, y_test_s = train_test_split(
        X, y_ikili, y_sinif, test_size=0.25, random_state=42, stratify=y_sinif
    )

    # 1) Yorumlanabilir Karar Agaci (Temiz / Kirli)
    karar_agaci = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, random_state=42)
    karar_agaci.fit(X_egit, y_egit_i)
    tahmin_agac = karar_agaci.predict(X_test)
    dogruluk_agac = accuracy_score(y_test_i, tahmin_agac) * 100.0

    # 2) Coklu Sinif (Temiz / Tozlu / Kus_Pisligi) icin Klasik Random Forest (50 kucuk karar agaci)
    rf_sinif = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=42)
    rf_sinif.fit(X_egit, y_egit_s)
    tahmin_rf_sinif = rf_sinif.predict(X_test)
    dogruluk_rf_sinif = accuracy_score(y_test_s, tahmin_rf_sinif) * 100.0

    # 3) Ikili (Temiz / Kirli) icin Random Forest
    rf_ikili = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=42)
    rf_ikili.fit(X_egit, y_egit_i)
    tahmin_rf_ikili = rf_ikili.predict(X_test)
    dogruluk_rf_ikili = accuracy_score(y_test_i, tahmin_rf_ikili) * 100.0

    paket = {
        "karar_agaci": karar_agaci,
        "rf_ikili": rf_ikili,
        "rf_sinif": rf_sinif,
        "ozellik_adlari": OZELLIK_ADLARI,
        "dogruluk_agac": round(dogruluk_agac, 1),
        "dogruluk_rf_ikili": round(dogruluk_rf_ikili, 1),
        "dogruluk_rf_sinif": round(dogruluk_rf_sinif, 1),
        "egitim_sayisi": len(X_egit),
        "test_sayisi": len(X_test),
        "agac_kurallari": export_text(karar_agaci, feature_names=OZELLIK_ADLARI),
    }

    os.makedirs(os.path.dirname(model_yolu), exist_ok=True)
    joblib.dump(paket, model_yolu)
    return paket, X_test, y_test_i, tahmin_rf_ikili, y_test_s, tahmin_rf_sinif


def modeli_yukle(model_yolu=MODEL_DOSYASI):
    """Kaydedilmis klasik modeli yukler."""
    if not os.path.exists(model_yolu):
        return None
    return joblib.load(model_yolu)


if __name__ == "__main__":
    paket, X_test, y_test_i, tahmin_i, y_test_s, tahmin_s = modeli_egit_ve_kaydet()
    print(f"Egitim: {paket['egitim_sayisi']} goruntu | Test: {paket['test_sayisi']} goruntu")
    print(f"Karar Agaci (Temiz/Kirli) Test Dogrulugu : %{paket['dogruluk_agac']}")
    print(f"Random Forest (Temiz/Kirli) Test Dogrulugu: %{paket['dogruluk_rf_ikili']}")
    print(f"Random Forest (3 Sinif) Test Dogrulugu    : %{paket['dogruluk_rf_sinif']}")
    print("\n--- Karar Agacinin Ogrendigi Kurallar ---")
    print(paket["agac_kurallari"])
