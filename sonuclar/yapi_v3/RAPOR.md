# EuroSAT gri çatı / açık asfalt iyileştirme denemesi (4 Aralık 2026)

**Sonuç: v2 varsayılan kaldı.** Hiçbir aday, daha önce görülmemiş görüntülerde v2'ye göre tutarlı biçimde daha iyi bir denge kurmadı. En iyi aday (v3 = `C_oz_eski`) koda ve `agirliklar/yapi_ayirici_v3/` altına isteğe bağlı olarak eklendi (`analiz_et(..., yapi_surumu='v3')`). Uygulamanın "Rastgele EuroSAT" akışı v2 ile çalışmaya devam ediyor.

Bütün referanslar **kısmi görsel etikettir**: kullanıcı/uzman onayı yoktur, gerçek erişim doğruluğu değildir. Komşu pikseller bağımsız örnek sayılmaz.

## 1. Başlangıç sürümünün yeniden üretimi

`python karsilastir_yapi.py` → 5 görüntü, 1.108 piksel: v2 **FP 95, FN 51**, F1 0,849, IoU 0,738. Bu değerler `DEVIR_NOTU.md` ile birebir aynı. 57 mevcut test geçti. v2'yi `egit_yapi.py --surum v2` ile yeniden eğitmek aynı SHA256'yı (`371533d6…`) verdi.

## 2. Teşhis (`deney/teshis.py`)

| Hata | Piksel | Ayırıcı puanı < 0,57 | Ayırıcı ≥ 0,57 ama CNN kapısı bastırdı | Ort. ayırıcı | Ort. CNN yapı kanıtı |
|---|---:|---:|---:|---:|---:|
| Kaçırılan çatı (FN), hepsi Industrial_1430 | 51 | 49 | 0 | 0,33 | 0,97 |
| Yanlış kapatılan açık (FP) | 95 | 0 (hepsi ≥ 0,57) | – | 0,60–0,79 | 0,86–1,00 |

**Bulgu:** CNN'in bölgesel kanıtı puanı bastırmıyor. Gri çatıda CNN neredeyse 1 diyor; düşük puan **yapı ayırıcısının kendisinden** geliyor. FP'ler de orta parlaklıktaki gri açık zeminde ayırıcının yüksek puanından kaynaklanıyor. Sorunun kaynağı birleştirme değil; yerel 31 özniteliğin gri çatıyı gri asfalttan ayıramaması.

## 3. Adaylar (`deney/adaylar.py`). Hepsinde aynı CNN, aynı 0,57 eşik, aynı hiperparametreler

| Aday | Değişiklik | Teşhis FP | Teşhis FN | F1 | IoU |
|---|---|---:|---:|---:|---:|
| v2 | – | 95 | 51 | 0,849 | 0,738 |
| A_yumusak | birleştirme: ayırıcı × (0,5 + 0,5·CNN kapısı) | 95 | 51 | 0,849 | 0,738 |
| K_esik050 | **kontrol**: etkin eşik 0,50 (başarı sayılmaz) | 134 | 42 | 0,827 | 0,705 |
| B_veri | +8 yeni eğitim görüntüsü (gri çatı/açık asfalt) | 114 | 26 | 0,862 | 0,757 |
| **C_oz_eski (v3)** | +7 geniş ölçek/şekil özniteliği, eski veri | **67** | **47** | **0,879** | **0,784** |
| C_oz_veri | yeni öznitelik + yeni veri | 150 | 22 | 0,837 | 0,719 |
| D_dengeli | C_oz_veri + görüntü×sınıf eşit ağırlık | 154 | 18 | 0,838 | 0,721 |

- A hiçbir pikseli değiştirmedi; teşhisle tutarlı.
- Eşiği indirmek 9 çatı pikseli kazandırıp 39 açık pikseli kapattı.
- Yeni veri kaçırılan çatıyı yarıya indirdi ama yanlış kapatmayı artırdı. Yeni etiketler çatı ağırlıklıydı (~1.300 engel / ~290 açık piksel), ağırlık dengelemesi de düzeltmedi. Olası neden: Industrial_1504'te çatı diye işaretlediğim büyük koyu gri bloklar otopark olabilir.
- Seçim kuralı sonuçlardan önce sabitlendi: FP ≤ v2 ve FN ≤ v2 olan adaylardan en yüksek F1. Buna göre **C_oz_eski** seçildi.

## 4. Nihai test (seçimden sonra bir kez; `karsilastir_v3.py`)

17 görüntü, sınıf başına sabit tohumla (20261204) rastgele seçildi (`deney/bolme.json`). Etiketler model çıktısı görülmeden çizildi (`ornekler/yapi_referanslari_v3/`).

| Grup | Piksel (engel / açık) | v2 FP | v3 FP | v2 FN | v3 FN | v2 F1 | v3 F1 | v2 IoU | v3 IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Yapı (6 Industrial, 3 Residential, 3 Highway) | 1.111 / 970 | 32 | 26 | 375 | 372 | 0,758 | 0,763 | 0,610 | 0,616 |
| Su / yoğun orman (2 River, 1 SeaLake, 2 Forest) | 10.246 / 494 | 0 | 0 | 573 | 573 | 0,971 | 0,971 | 0,944 | 0,944 |

Görüntü bazında v3, 12 yapı görüntüsünün **3'ünde daha iyi, 7'sinde daha kötü**. Toplamdaki kazancın neredeyse tamamı Industrial_72'den geliyor (FN 91→69). README'deki "sınıf başına ilk iki geliştirme görüntüsü" sayısal sıra anlamına geliyorsa Industrial_72 ve Residential_22 geliştirme görüntüsü olabilir. Bu ikisi çıkarılınca v3 daha kötü: FN 216→235, F1 0,831→0,813. **Karar: v2 varsayılan.**

Su ve yoğun bitki örtüsünde gerileme yok: referanslı 5 görüntüde sayılar birebir aynı. 200 görüntülük havuzda sınıf başına su ve bitki piksel oranları v2 ile v3'te aynı. Toplam engel oranı Industrial'da %27,2→%25,5, Residential'da %7,2→%8,0. B_veri ise Residential'ı %25,9 kapatıyor.

**Sınırlamalar:**
- Nihai testteki açık pikseller çoğunlukla tarla, çimen ve otoyol. Gri avlu yalnızca Industrial_72'de (63 px) ve Industrial_2423'te (35 px) var, bu yüzden FP ölçümü zayıf.
- Yeni veri adayları (B, C_oz_veri, D) nihai testte çok daha iyi görünüyor (yapı FN 142–187, FP 0–11). Ancak ek eğitim ve nihai test etiketlerini aynı kişi çizdi (etiketleyici yanlılığı); teşhis setinde ise kötüydüler. Test sonucuna bakıp onları seçmek testi geçersiz kılacağı için seçilmediler.

## 5. A–B rota ve elle düzeltme (`rota_*_v2.png`, `rota_*_v3.png`)

Industrial_1430, Industrial_72 ve Highway_2279'da hem v2 hem v3 maskesinde ölçüldü:
- Açık koridorda rota bulunuyor (`rota_hazir`).
- Referansta çatı olan ve kapalı tahmin edilen hedef reddediliyor (`nokta_kapali`).
- Rotanın ortasına 25 piksel engel çizilince rota değişiyor ve engelden geçmiyor.
- Hedef çevresindeki engel silinince (sil/aç) aynı hedefe rota açılıyor.

Bunlar `tests/test_yapi_v3.py` içinde de test ediliyor.

## 6. Hâlâ hata veren örnekler

- **Industrial_1430** (`zor_ornek_1430.png`): gri çatılar. v2 FN 51, v3 FN 47.
- **Industrial_72** (`zor_ornek_72_nihai.png`): büyük açık gri çatıların yalnızca kenarı kapanıyor, iç kısımlar açık kalıyor. Yerelde düz zemin gibi görünüyorlar. v2 FN 91, v3 FN 69.
- **Forest_2842**: 411 yoğun orman pikseli açık kalıyor (bitki kuralı; yapı adaylarından bağımsız).

## 7. Sonraki adım için gerekenler

Kullanıcı veya uzman onaylı, gri avlu/otopark/asfalt ve gri çatıyı **birlikte** içeren bağımsız referanslar gerekiyor. İki etiketleyici (Codex ve Claude) arasındaki tutarsızlık, bu verideki en büyük belirsizlik. Böyle bir set olmadan B/C_oz_veri/D gibi yeni veri adaylarının gerçekten daha iyi olup olmadığı ölçülemez.
