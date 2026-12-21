# Klasik Görüntü İşleme Yöntemleriyle Güneş Panellerinde Kirlenme Tespiti ve Bölgesel Kirlilik Analizi

> **Ders:** Dijital Görüntü Çözümleme — Dönem Projesi  
> **Yaklaşım:** Derin öğrenme modeli eğitmeden, tamamen **klasik görüntü işleme** (OpenCV + NumPy) teknikleriyle güneş panellerindeki toz ve kuş pisliği birikimini tespit eden ve paneli 3×4 bölgelere ayırarak temizlik öncelik raporu üreten analiz sistemi.

---

## 1. Gerçek Hayat Problemi

Türkiye'de güneş enerjisi santralleri (GES) başta İç Anadolu ve Güneydoğu Anadolu olmak üzere kurak ve tozlu bölgelerde hızla yaygınlaşmaktadır. Panel yüzeyinde biriken toz, çamur ve kuş pisliği:
- Işık geçirgenliğini azaltarak enerji verimini **%5–%25** oranında düşürür.
- Özellikle **kuş pisliği** gibi tek bir hücrede yoğunlaşan lekeler yerel aşırı ısınmaya (*hot-spot*) yol açarak panel ömrünü kısaltır.

Bu proje, derin öğrenme modelleri gerektirmeden sade ve açıklanabilir klasik yöntemlerle **panelin hangi bölgesinin ne oranda kirlendiğini** sayısal ve görsel olarak raporlar.

---

## 2. Kullanılan Klasik Görüntü İşleme Yöntemleri

- **Ön İşleme ve Renk Uzayları:** `cv2.GaussianBlur`, `cv2.createCLAHE`, **HSV** ve **LAB** renk uzayı dönüşümleri, kanal histogram analizi (`cv2.calcHist`).
- **Panel Tespiti ve Perspektif Düzeltme:** HSV mavi panel segmentasyonu, `cv2.Canny`, `cv2.findContours`, `cv2.approxPolyDP`, `cv2.getPerspectiveTransform`, `cv2.warpPerspective`.
- **Kirlilik Maskesi ve Morfoloji:**
  - Toz/çamur tespiti için **LAB-b** eşikleme (`b >= 133`)
  - Beyaz kuş pisliği tespiti için **HSV** eşikleme (`V >= 175` ve `S <= 45`)
  - İnce beyaz güneş hücresi çizgilerini silip gerçek lekeleri korumak için **Morfolojik Açma (`MORPH_OPEN`)** ve **Kapama (`MORPH_CLOSE`)**
  - Üst kenardaki geniş arka plan (gökyüzü/çatı) bileşenlerini elemek için `cv2.connectedComponentsWithStats`
- **Bölgesel Analiz ve Karar Mekanizması:** 3×4 (12 hücre) ızgara bazlı kirlilik yüzdesi (`cv2.countNonZero`), renk kodlu görselleştirme (`cv2.addWeighted`), ısı haritası (heatmap) ve `cv2.findContours` ile leke sayımı.

---

## 3. Veri Seti

Projede açık kaynaklı gerçek güneş paneli fotoğraflarından (`djdhairya/Solar-Panel-Fault-Detection`) seçilen **240 adet gerçek görüntü** kullanılmıştır:
- **80 Temiz Panel** (`temiz_01.jpg` – `temiz_80.jpg`)
- **80 Tozlu Panel** (`tozlu_01.jpg` – `tozlu_80.jpg`)
- **80 Kuş Pisliği İçeren Panel** (`kus_pisligi_01.jpg` – `kus_pisligi_80.jpg`)

Tüm görüntülerin gerçek sınıf ve bakım etiketleri [`data/labels.csv`](data/labels.csv) dosyasında yer almaktadır.

---

## 4. Proje Yapısı ve Notebook Sırası

```text
├── data/
│   ├── raw/                  # 24 gerçek güneş paneli fotoğrafı
│   └── labels.csv            # Görüntü etiketleri (Temiz / Tozlu / Kus_Pisligi)
├── notebooks/
│   ├── 01_veri_inceleme_ve_on_isleme.ipynb
│   ├── 02_panel_tespiti_ve_perspektif_duzeltme.ipynb
│   ├── 03_kirlilik_maskesi_ve_esik_deneyi.ipynb
│   ├── 04_bolgesel_kirlilik_ve_isi_haritasi.ipynb
│   └── 05_toplu_test_dogruluk_ve_sinirlamalar.ipynb
├── outputs/                  # Ara sonuç görselleri, ısı haritaları ve CSV raporu
├── requirements.txt
└── README.md
```

| Sıra | Notebook | Amaç |
|---|---|---|
| 01 | `01_veri_inceleme_ve_on_isleme.ipynb` | Veri inceleme, HSV/LAB kanalları, Gaussian Blur, CLAHE ve renk histogramları |
| 02 | `02_panel_tespiti_ve_perspektif_duzeltme.ipynb` | Eğik panelin 4 köşesini bulma ve kuş bakışı düzleştirme (`warpPerspective`) |
| 03 | `03_kirlilik_maskesi_ve_esik_deneyi.ipynb` | LAB-b / HSV-V / Otsu eşik deneyi ve morfolojik temizleme |
| 04 | `04_bolgesel_kirlilik_ve_isi_haritasi.ipynb` | 3×4 bölgesel kirlilik yüzdesi, ısı haritası ve bakım öneri raporu |
| 05 | `05_toplu_test_dogruluk_ve_sinirlamalar.ipynb` | 240 görüntüde toplu test, klasik Karar Ağacı ve sınırlamalar |
| 06 | `06_piksel_bazli_dogrulama_iou_mae.ipynb` | 12 farklı panelde referans maskelerle piksel bazlı Precision, Recall, F1, IoU ve MAE doğrulaması |

---

## 5. Örnek Çıktılar

### Perspektif Düzeltme (`02`)
![Perspektif Düzeltme](outputs/02_perspektif_duzeltme.png)

### Morfoloji ile Hücre Çizgilerini Temizleme (`03`)
![Morfoloji ve Maske](outputs/03_morfoloji_ve_maske.png)

### Bölgesel Kirlilik Analizi ve Isı Haritası (`04`)
![Bölgesel Analiz ve Isı Haritası](outputs/04_bolgesel_analiz_ve_isi_haritasi.png)

---

## 6. Doğruluk Sonuçları (`05` — 240 Görüntü & Klasik Karar Ağacı)

Derin öğrenme kullanmadan, 240 gerçek görüntüden çıkarılan **10 klasik OpenCV özelliği** (White Top-Hat, yönlü morfoloji çerçeve temizleme, toz/beyaz leke oranları, bölgesel maksimum kirlilik, ortalama `LAB-b`, ortalama `HSV-S`, mavi hücre oranı, leke sayısı, en büyük leke alanı ve `Laplacian` doku keskinliği) ile eğitilen klasik modeller (**180 Eğitim / 60 Test**):

| Metrik | Sonuç |
|---|---|
| **Veri Seti Büyüklüğü** | **240 Gerçek Fotoğraf** (80 Temiz, 80 Tozlu, 80 Kuş Pisliği) |
| **Karar Ağacı Test Doğruluğu (Temiz / Kirli)** | **48 / 60 (%80.0)** |
| **Random Forest Test Doğruluğu (Temiz / Kirli)** | **49 / 60 (%81.7)** |
| **Random Forest 3 Sınıf Ayrımı (Temiz / Tozlu / Kuş Pisliği)** | **43 / 60 (%71.7)** |

![Doğruluk ve Grafikler](outputs/05_dogruluk_ve_grafikler.png)

### Öğrenilen Karar Ağacı Diyagramı
![Karar Ağacı Diyagramı](outputs/05_karar_agaci_diyagrami.png)

### Piksel Bazlı Doğrulama (`06` — Referans Maskelerle IoU, F1 ve MAE)
12 birbirinden farklı panelde (`data/masks/`) **3 Katmanlı Klasik Kir Maskesi** (Sarı Toz + Mat Gri Toz + Beyaz Kuş Pisliği / White Top-Hat) ile yapılan piksel bazlı doğrulamada:
- **12 Panel Genel Alan Tahmin Hatası (MAE):** **%13.05** *(önceki %20.4'ten düşürüldü)*
- **Temiz Panellerde Ortalama Hata:** **%7.10** (`temiz_02`: %0.2)
- **Kirli Panellerde Ortalama Recall:** **0.653**, **F1-Score:** **0.554**, **IoU:** **0.430** *(ör. `tozlu_02`: IoU **0.98**, `kus_pisligi_01`: IoU **0.61**, `tozlu_01`: IoU **0.44**, `kus_pisligi_06`: alan hatası **%2.4**)*

![Piksel Bazlı Doğrulama](outputs/06_piksel_dogrulama_gorseller.png)

---

## 7. Yöntemin Sınırlamaları

1. **Kırpılmamış Arka Plan:** Panel dışında geniş çatı, duvar veya zemin içeren fotoğraflarda renk eşiklemesi arka planı kir olarak işaretleyebilmektedir (4 yanlış pozitifin temel nedeni).
2. **İnce Homojen Toz:** Tüm panele soluk mavi-gri tabaka halinde yayılan çok ince tozda sabit `LAB-b` eşiği düşük kalabilmektedir.
3. **Güneş Parlaması (Glare) ve Sert Gölge:** Doğrudan güneş yansıması parlak beyaz leke gibi görünebilir; çekimlerin güneşin dik gelmediği saatlerde yapılması önerilir.
4. **Panel Tipi Farklılıkları:** Monokristal (siyah) ve polikristal (mavi) paneller için kurulum başında temiz bir referans panelden eşik kalibrasyonu yapılması doğruluğu artırır.

---

## 8. Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
```

### Jupyter Notebook'ları Çalıştırma
```bash
jupyter notebook
```
`notebooks/` klasöründeki dosyaları `01`'den `05`'e sırayla çalıştırabilirsiniz.

### Modern Web Arayüzünü Çalıştırma (Kamera + Canlı Analiz)
```bash
streamlit run app.py
```
Tarayıcıda açılan arayüzden **kamerayla canlı fotoğraf çekebilir**, bilgisayardan fotoğraf yükleyebilir veya 24 örnek panel üzerinde eşik değerlerini anlık değiştirerek bölgesel ısı haritasını görebilirsiniz.
