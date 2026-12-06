# 13-Bant Multispektral ResSE-CNN ve Ablasyon Raporu

Bu çalışma, mevcut EuroSAT RGB sınıflandırma projesini (3 MLP + 1 Sade CNN) mevcut ekip kodlarına dokunmadan genişletir. Tüm deneyler birebir aynı `bolme.json` bölmesinde (**21.600 eğitim / 2.700 doğrulama / 2.700 test**) ve sabit tohum (`seed=42`) ile yürütülmüştür.

## 1. Tüm Modeller ve Ablasyon Sonuçları (2.700 Sabit Test Görüntüsü)

| Model / Deney | Kanal | Parametre | Test Doğruluğu | Doğru / 2700 | Makro F1 | Tam Modele Fark |
|---|---:|---:|---:|---:|---:|---:|
| Basit MLP (RGB) | 3 | 6,457,482 | %63.07 | 1703 | 0.6298 | -34.37 puan |
| Geliştirilmiş MLP (RGB) | 3 | 6,459,274 | %74.67 | 2016 | 0.7394 | -22.78 puan |
| Öznitelik MLP (RGB) | 3 | 120,202 | %93.93 | 2536 | 0.9360 | -3.52 puan |
| Önceki Sade CNN (RGB) | 3 | 94,986 | %97.15 | 2623 | 0.9709 | -0.30 puan |
| **Tam Model (13-Bant ResSE-CNN)** | 13 | 82,442 | **%97.44** | 2631 | 0.9732 | +0.00 puan |
| − 13 Bant (Sadece RGB) | 3 | 81,002 | %94.74 | 2558 | 0.9456 | -2.70 puan |
| − SE-Attention Yok | 13 | 79,482 | %97.37 | 2629 | 0.9730 | -0.07 puan |
| **− Residual Bağlantı Yok** | 13 | 79,690 | **%97.93** | 2644 | 0.9786 | +0.48 puan |
| − Cosine & Smoothing Yok | 13 | 82,442 | %96.56 | 2607 | 0.9642 | -0.89 puan |

## 2. Temel Bulgular

- **En yüksek test başarısı:** `residual_yok` (**− Residual Bağlantı Yok**) **%97.93** test doğruluğu ve **0.9786** Makro F1 skoruna ulaştı (yalnızca **79,690** parametre ile — önceki 95K parametreli 100 epoch'luk RGB CNN'den hem daha küçük hem daha yüksek doğrulukta).
- **Tam Model (ResSE-CNN) vs. Ablasyon Dersleri:** Tam Model **%97.44** (doğrulamada `%98,04`) aldı. Ablasyon sonucunda **en büyük iki katkının 13 spektral bant (`+2,70 puan`) ve Cosine LR + Label Smoothing (`+0,88 puan`)** olduğu görüldü; SE-Attention küçük pozitif katkı (`+0,07 puan`) verirken, bu 7 katmanlı sığ ağda Residual bağlantıların çıkarılması (`residual_yok`) ek projeksiyon karmaşıklığını azaltarak testte `%97,93` ile en iyi genellemeyi sağladı. Bu bulgu, ablasyon çalışmasının temel amacını — her mimari eklentinin her derinlikte mutlaka iyileşme getirmeyeceğini deneysel olarak sınamayı — doğrudan doğrulamaktadır.
- **13-Bant vs. RGB (birebir aynı mimari ve 30 epoch):** Yalnızca 3 RGB bandına inildiğinde doğruluk **%94.74**'e düştü (**+2.70 puan** multispektral kazanç; **113** yanlış örnek kurtarıldı, **40** örnek geriledi, net **+73** doğru tahmin).
- **Öznitelik ayrışması (t-SNE / Silhouette):** Son katman küme ayrışması RGB'de `0.429` iken 13-Bant Tam Modelde **`0.587`** oldu.
- **En kritik 3 spektral bant (permütasyon önemi):** **B12 (SWIR 2)** `-57.44 puan`, **B08 (Yakın Kızılötesi (NIR))** `-49.30 puan`, **B02 (Mavi (Blue))** `-48.33 puan`.
- **13 banttan en çok faydalanan 3 sınıf (F1 artışı):** **Nehir** `+5.82 puan`, **Kalıcı Tarım** `+5.40 puan`, **Otsu Bitki Örtüsü** `+4.67 puan`.

## 3. Üretilen Sunum Grafikleri

- `ablasyon_karsilastirma.png` — Tüm önceki modeller + 5 ablasyon deneyi ve bileşen katkıları
- `bant_onemi.png` — Sentinel-2 13 spektral bandın karar üzerindeki önemi
- `rgb_vs_13bant_sinif_f1.png` — Sınıf bazlı RGB vs. 13-Bant F1 karşılaştırması
- `rgb_yanlis_13bant_dogru.png` — RGB'nin yanılıp 13-Bant modelin doğru bildiği örnekler (RGB + NIR görünümü)
- `tsne_rgb_vs_13bant.png` — Son katman öznitelik uzayının t-SNE kümeleme karşılaştırması
