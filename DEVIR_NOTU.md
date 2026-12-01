# Proje devir notu

1 Aralık 2026 tarihinde gönderilen mevcut sürüm.

## Hazır olanlar

- Dino Atlas masaüstü arayüzü; pembe tema ve beş ayrı dinozor stickerı.
- Rastgele EuroSAT düğmesi: on sınıftan toplam 200 özgün test görüntüsü; her seçimde CNN tahmini.
- Kayıtlı CNN/MLP modellerinin yeniden test sonuçları. CNN: 2623/2700 doğru, %97,15.
- Yüksek çözünürlüklü şehir, park ve su fotoğraflarında hazır OpenEarthMap modeliyle otomatik geçiş tahmini.
- Tek geçiş kuralı, arazi maliyetli A*, ek engel çizme/silme ve PNG/JSON kaydı.
- Kurulum adımları README.md içinde; BASLAT.cmd proje içindeki .venv ortamını kullanır.
- Proje raporu ve gösterim kılavuzu PDF olarak bu depoda bulunur.

## Grubun devam edeceği iş

64×64 EuroSAT fotoğraflarında **ayrı ve yaklaşık bir geçiş/engel analizi henüz eklenmedi**. Rastgele EuroSAT şu anda yalnızca CNN görüntü sınıflandırmasını çalıştırır. Bu özellik grubun sonraki geliştirmesi olarak bırakılmıştır.

İlgili noktalar:

- arayuz.py: `_otomatik_analiz`, `_hesapla` ve kuyruktaki `sinif` sonucu.
- arazi_analizi.py: `analiz_et` şu anda her kenarı 256–2048 piksel olan fotoğrafları kabul eder. OpenEarthMap hava fotoğrafı modeli EuroSAT'a doğrulanmış bir yöntem olarak uygulanmış değildir.
- rota.py: A* zaten bir geçiş maskesi ve isteğe bağlı arazi maliyeti matrisi alır. Yeni EuroSAT geçiş modülünün çıktısı bu yapıya bağlanabilir.

EuroSAT CNN sınıflandırmasının %97,15 doğruluğu, yeni engel/geçiş analizinin doğruluğu olarak kullanılmamalıdır. Yeni analizin farklı arazi örneklerinde kontrol edilmesi, ardından rapor ve kılavuzun güncellenmesi gerekir.

## Son kontrol

`python -m unittest discover -s tests -v` komutuyla 29 test başarılıdır. Bu testler henüz yazılmamış EuroSAT geçiş analizini kapsamaz. İkili A* 150, maliyetli A* 40 haritada bağımsız Dijkstra ile karşılaştırılır.

Tam EuroSAT veri seti ve çalışma önbellekleri Git'e dahil değildir. Veri seti yeniden değerlendirme/eğitim için `python hazirla_veri.py` ile indirilebilir. Arayüzün örnekleri ve gerekli kayıtlı model ağırlıkları depoda bulunur.
