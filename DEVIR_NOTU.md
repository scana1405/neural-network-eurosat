# Proje devir notu - 4 Aralık 2026

## Güncel durum

- Üç MLP deneyi ve CNN’in 2700 örneklik EuroSAT test sonuçları korunur; ana CNN %97,15 doğruluk verir.
- Yüksek çözünürlüklü fotoğraflarda hazır OpenEarthMap modeliyle arazi analizi vardır.
- Rastgele EuroSAT artık `eurosat_analizi.py` üzerinden mevcut CNN’in CAM kanıtı, küçük ExtraTrees yapı ayırıcı ve RGB kurallarıyla **otomatik engel tahmini** yapar; alanlar kırmızı gösterilir.
- A* aktif geçiş maskesinde rota arar. Engel çiz ile eksik engel eklenir; Engeli sil yalnızca elle çizileni kaldırır (otomatik tahmini açmaz). 4 Aralık'ta arayüzden Ek kısıt, Analiz et ve Sonucu kaydet düğmeleri kaldırıldı; EuroSAT'ta fırça tek piksel.
- Analiz başarısızsa bütün alan açık kabul edilmez. Kapalı hedef ve bağlantısız maske reddedilir. Piksel boyutu değiştirilmez.
- 57 yazılım testi geçti; ayrıca 200 demo görüntüsünde maske/rota tutarlılığı denetlendi. Bunlar gerçek engel tespiti doğruluğu değildir.

## Son sanayi iyileştirmesi ve kalan değerlendirme

v2, geniş sanayi sınıf kanıtını doğrudan engel saymak yerine 31 yerel öznitelikli ExtraTrees yapı/açık zemin ayırıcı kullanır. 4 görüntüde 1.017 kısmi piksel referansıyla eğitildi; referanslar Codex görsel incelemesiyle üretildi, kullanıcı/uzman onayı yok. Ayrı 5 sanayi fotoğrafında 1.108 işaretli piksel üzerinde yanlış kapatma 481’den 95’e, kaçırılan yapı 0’dan 51’e değişti. Bu, kısıtlı ön doğrulamadır; bağımsız nihai test veya tüm EuroSAT doğruluğu değildir. Koyu çatılardaki hata sürer.

`egit_yapi.py` eğitimi, `karsilastir_yapi.py` v1/v2 karşılaştırmasını tekrarlar. Model salt sayısal NPZ ve doğrulama SHA256 ile saklanır. Referanslar `ornekler/yapi_referanslari/`, bütün görüntü bazındaki sonuçlar `sonuclar/sanayi_iyilestirme/` içindedir. Yeni tam ve uzman/kullanıcı onaylı referans seti gerekir. `engel_degerlendir.py` 0=açık, 255=engel, 128=etiketsiz maskelerle ölçüm yapar. Geliştirme/doğrulamada görülen görüntüleri nihai testten ayırın.

## Gri çatı denemesi v3 (4 Aralık 2026) — v2 varsayılan kaldı

Teşhis: Industrial_1430'da kaçırılan çatılarda CNN kanıtı yüksek, ayırıcı puanı düşük; FP'lerde ayırıcı puanı yüksek. Yani CNN kapısı sorunun kaynağı değil. Altı aday denendi (`deney/adaylar.py`). Birleştirme değişikliği hiçbir pikseli değiştirmedi. Eşiği indirmek kötü bir takas verdi. Yeni veri FN'yi düşürüp FP'yi artırdı. 7 geniş ölçek özniteliği (v3) teşhis setinde FP 95→67, FN 51→47 verdi; ancak daha önce görülmemiş 17 görüntülük nihai testte tutarlı iyileşme yok. v3 isteğe bağlı olarak `agirliklar/yapi_ayirici_v3/` altında duruyor. Yeni referanslar Claude'un geçici görsel etiketleri (`ornekler/yapi_referanslari_v3/`); nihai test artık kullanıldı. 63 test geçiyor. Ayrıntılar: `sonuclar/yapi_v3/RAPOR.md`. Sonraki adım: gri avlu ve gri çatıyı birlikte içeren, onaylı bağımsız referanslar.

4 mevcut EuroSAT sınıflandırma deneyi + hazır OpenEarthMap + yeni küçük ExtraTrees yapı ayırıcı toplam 6 yaklaşım eder. Sınıflandırma doğruluklarını engel başarısı olarak sunmayın. Yeni ağaç topluluğu CNN değildir; özgün dört EuroSAT ağırlığı korunur.

Kurulum README.md içinde; BASLAT.cmd proje içindeki .venv ortamını kullanır. `python arayuz.py --eurosat` doğrudan EuroSAT açar. `python eurosat_demo.py` tekrarlanabilir CLI çıktısı verir. Özgün model ağırlıkları yeniden eğitilmemiştir.
