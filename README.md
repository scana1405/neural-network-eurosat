# Dino Atlas: EuroSAT CNN ve otomatik yaya arazi analizi

Şeker pembe masaüstü arayüzünde beş ayrı dinozor karakteri, görüntüden arazi tahmini ve A* yaya rotası bulunur. Program yol, sert zemin, çimen, açık toprak ve tarım alanlarını kullanabilir. Bina, su, ağaç ve belirsiz bölgeler otomatik kapatılır; engel çizmek zorunlu değildir.

Ana bileşenler:

- **EuroSAT CNN:** Projedeki üç bloklu, 10 sınıflı ağ; 64×64 görüntünün tamamına tek sınıf verir. Sabit EuroSAT testinde %97,15 doğruluk yeniden doğrulanmıştır.
- **Arazi segmentasyonu:** OpenEarthMap projesinin hazır U-Net EfficientNet-B4 scSE modeli; yüksek çözünürlüklü görüntüde her pikselin sınıfını tahmin eder. Bu modeli biz eğitmedik. EuroSAT doğruluğu bu modele veya rota doğruluğuna ait değildir.
- **Yapı/açık zemin ayırıcı (v2):** 31 yerel renk/doku özniteliği kullanan 160 ağaçlı ExtraTrees modeli. Dört görüntüde görsel incelemeyle işaretlenen 1.017 pikselde eğitildi. Yapı tahmini, sanayi görüntüsünün tamamını kapatan eski kuralın yerine kullanılır. Referanslar kullanıcı/uzman tarafından doğrulanmış değildir.

Başlangıçta 1280×1280 Phoenix hava fotoğrafı otomatik analiz edilir. Tam veri seti ve internet bağlantısı gösterim için gerekmez; model ağırlıkları pakette bulunur. İlk kurulum internet gerektirir. Ayrı dinozor stickerları `assets/dinolar/` içindedir; kaynak ve üretim kaydı korunmuştur.

## Doğrulanan sonuç

29 Kasım 2026 tarihinde resmî EuroSAT RGB arşivi indirilerek mevcut model ağırlıkları sabit 2.700 görüntülük test bölmesinde yeniden değerlendirildi. Dört sonuç da başlangıç deposundaki raporlarla iki ondalık basamakta eşleşti. Özgün dört EuroSAT sınıflandırıcısı yeniden eğitilmedi; ağırlıkları korundu. Sonradan eklenen küçük yapı/açık zemin ayırıcısının eğitimi aşağıda ayrı açıklanır.

| Deney | Test doğruluğu | Doğru / 2700 | Makro F1 | Parametre | Kayıtlı eğitim süresi | Seçilen epoch |
|---|---:|---:|---:|---:|---:|---:|
| Basit MLP | %63,07 | 1703 | 0,6298 | 6.457.482 | 16 epoch | 6 |
| Geliştirilmiş MLP | %74,67 | 2016 | 0,7394 | 6.459.274 | 127 epoch | 117 |
| Öznitelik MLP | %93,93 | 2536 | 0,9360 | 120.202 | 33 epoch | 23 |
| **CNN** | **%97,15** | **2623** | **0,9709** | **94.986** | **100 epoch** | **95** |

Kanıtlar: `sonuclar/yeniden_dogrulama/ozet.json`, deney klasörlerindeki `tahminler.csv` ve `metrikler.json`. Model ve bölme dosyalarının SHA256 değerleri metriklere kaydedilir. 27.000 görüntüde dosya yolları ve birebir piksel eşitliği kontrol edildi; bölmeler arası çakışma bulunmadı. Yakın kopya veya coğrafi örtüşme kontrolü yapılmadı.

## Kurulum

Doğrulanan ortam Windows, Python 3.13 ve PyTorch 2.9.1 CPU sürümüdür. Komutları bu klasörde PowerShell ile çalıştırın. `python --version` çıktısında Python 3.13 bulunduğunu kontrol edin.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements-kilit.txt`, doğrulama ortamının bütün paket sürümlerini saklar; Windows CPU ortamında tam kopya için ikinci komutta bu dosya da kullanılabilir. CUDA ile eğitim için PyTorch'un resmî kurulum sayfasından donanıma uygun sürüm seçilir. Kod CUDA, Apple MPS ve CPU seçimini destekler; bu teslimde yalnızca CPU sınanmıştır.

Linux ve macOS'ta Python 3.13 sanal ortamı kullanın; `.venv/Scripts/python.exe` yerine `.venv/bin/python` yazın. Masaüstü arayüzü Tk gerektirir; Linux'ta dağıtımın `python3-tk` paketi gerekebilir. Linux/macOS bu çalışmada sınanmadı.

## HTML sunum ve canlı tahmin

Python bağımlılıklarını bir kez kurduktan sonra Windows'ta sunum klasöründeki **SUNUMU_BASLAT.cmd**, macOS'ta **SUNUMU_BASLAT.command** dosyasını açın. Linux'ta depo kökünde `sh sunum/SUNUMU_BASLAT.command` çalıştırın. Başlatıcı, varsa depodaki sanal ortamı kullanır ve sunumu http://localhost:8088 adresinde açar. Sunumun 21. slaydında canlı demo bulunur.

**Rastgele 13-Bant Test** düğmesi, depoyla gelen 30 özgün EuroSAT GeoTIFF örneğinden birini seçip kayıtlı modeli çalıştırır. Örnekler 10 sınıfın her birinden üç test görüntüsü içerir. İlk kurulumdan sonra tam veri setini indirmek, arşiv çıkarmak veya dosya yolu ayarlamak gerekmez. Örneklerin kaynağı ve SHA256 özetleri `sunum/demo_ornekleri/kaynak.json` dosyasındadır.

Sunumun 25. slaydındaki canlı rota demosu, gösterim için seçilmiş 10 EuroSAT görüntüsünde mevcut RGB CNN ve v2 engel tahminini çalıştırır. **Rastgele örnek** düğmesi örnekleri karışık sırayla dolaşır. A veya B değişince A* tahmini maske üzerinde yeniden rota arar. **İşaretli hataları göster** seçeneği, kısmi görsel referansa göre yanlış kapatılan ve kaçırılan pikselleri renklendirir. Ekrandaki uyum oranı yalnızca o örnekte işaretli piksellere aittir.

## Hocanın önünde hızlı gösterim

Kurulumdan sonra `BASLAT.cmd` dosyasına çift tıklayın veya `.\.venv\Scripts\python.exe arayuz.py` çalıştırın. Sağ panel sığmazsa panelin üzerinde kaydırın. Ayrıntılı akış `SUNUM_KILAVUZU.txt` ve paketteki `Dino_Atlas_Gosterim_Kilavuzu.pdf` içindedir. PDF, `kilavuz_uret.py` ile yeniden üretilir (`pip install reportlab` gerekir); arayüz değişince betikteki metin güncellenip yeniden çalıştırılır.

1. **Şehir haritası:** Analiz hazır mesajını bekleyin. **Arazi** modelin sınıflarını, **Geçiş** yeşil geçilebilir ve kırmızı kapalı alanları gösterir. Başlangıç A=(430,160), B=(1170,790). **Rotayı keşfet** ile yaklaşık 1232,9 piksel rota üretilir. Elle eklenen engel sayısı sıfırdır.
2. **Bina hedefi:** Aynı görüntüde A'yı koruyun, B x=600 ve B y=400 yazıp **Rotayı keşfet** seçin. Program bina tahmininden dolayı hedefi reddeder; düz çizgiyle engelden geçmez.
3. **Park alanı:** Örnek menüsünden seçin, analizi bekleyin ve **Rotayı keşfet** seçin. Hazır A=(900,600), B=(1000,600) çimendedir. Yaklaşık 106,6 piksel rotanın tüm pikselleri çimen tahminidir.
4. **Su kıyısı:** Hazır A=(1000,1000) geçilebilir yol, B=(700,100) su tahminidir. Hesaplama hedefi otomatik reddeder. **Engel çiz** kullanmayın; amaç görüntüden kapanmayı göstermektir.
5. **Rastgele EuroSAT:** 200 özgün 64×64 test örneğinden biri gelir. CNN sınıfının yanında, ayrı **CNN CAM + yerel yapı ayırıcı** modülü tahmini engelleri otomatik kırmızı boyar. Açık bileşende iki nokta önerilir; **Rotayı keşfet** aynı maskede rota arar. **Engel çiz** ek alan kapatır (EuroSAT'ta tek piksel fırça). **Engeli sil** yalnızca elle çizilen engeli siler; otomatik tahmini açmaz. Yeni görüntü düzeltmeleri sıfırlar. Başarısız analizde açık ızgaraya geri dönülmez. Tamamen kapalı görüntüde rota uydurulmaz.

Haritaya tıklamak için **A noktası** veya **B noktası** seçin. Sol üst (0,0), x sağa, y aşağı artar; koordinatlar özgün görüntü pikselidir. Tıklanan noktanın tahmini ve geçiş kararı haritanın altında açıklanır. Her iki modda da **Engeli sil** yalnızca elle eklenen engeli siler; otomatik engeli açmaz. Örnek görüntüyü yeniden seçmek elle çizilen engelleri sıfırlar. Arayüzde dış kısıt yükleme, ayrı "Analiz et" ve "Sonucu kaydet" düğmeleri yoktur; analiz örnek seçilince otomatik başlar. Tekrarlanabilir çıktılar için `eurosat_demo.py` ve `otomatik_demo.py` kullanılır.

## Otomatik analizin yöntemi ve sınırları

`arazi_analizi.py`, resmî OpenEarthMap RGB modelini 512 piksel parçalar ve örtüşmeli birleştirme ile çalıştırır. Model mimarisi ve RGB/255 dönüşümü resmî örnek defterine uygundur. Ağırlık SHA256 özeti yüklemede denetlenir; yalnızca güvenli ağırlık yükleme kullanılır. Aynı görüntü/model/sürüm sonucu yerel önbellekten okunabilir. Önceki elle yol çizilmiş Phoenix maskesi yeni arayüzde kullanılmaz.

Geçiş maliyetleri: yol 1, diğer sert zemin 1,15, çimen 1,4, çıplak toprak 1,7, tarım 2 maliyetlidir. Modelin en yüksek sınıf skoru 0,50 altındaysa alan kapatılır; bina/su etrafına 2 piksel pay eklenir. Ağaç, bina, su ve belirsiz sınıf kapalıdır. Tarım/açık alan görsel olarak geçilebilir kabul edilse de özel mülk, çit, yamaç, kaldırım ve yasal erişim bilgisi yoktur. Görüntü tahmini hatalı olabilir; gerçek yaya navigasyonu değildir.

A*, sekiz komşuluk ve engel köşesini kesmeden çalışır. Kenar maliyeti adım uzunluğu ile iki pikselin ortalama arazi maliyetinin çarpımıdır. En düşük arazi maliyetli rota seçilir; bunun geometrik olarak en kısa rota olması gerekmez. Mesafe piksel, arazi maliyeti ayrı birimsiz değerdir; metre veya seyahat süresi gösterilmez. Uç nokta kapalıysa ya da bağlantı yoksa rota üretilmez. Başarısız analizin ardından bütün alanı açık kabul eden bir geri dönüş yoktur.

Görüntü girişi: EuroSAT için 64×64; segmentasyon için her kenarı 256–2048 piksel. Phoenix, Sacramento parkı ve Tempe su kıyısı [USGS/USDA NAIP hava fotoğraflarıdır](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer); uydu veya EuroSAT test görüntüsü değildir. Kaynak URL/bbox bilgileri `ornekler/*_kaynak.json` dosyalarındadır.

## Komut satırından gösterim

```powershell
.\.venv\Scripts\python.exe otomatik_demo.py
.\.venv\Scripts\python.exe otomatik_demo.py --bitis 600 400 --cikti sonuclar/bina
.\.venv\Scripts\python.exe otomatik_demo.py --goruntu ornekler/park_1280.png --baslangic 900 600 --bitis 1000 600 --cikti sonuclar/park
.\.venv\Scripts\python.exe tahmin.py ornekler/cnn/Highway_2366.jpg
```

`otomatik_demo.py` arayüzle aynı `rota_hesapla` fonksiyonunu kullanır ve elle maske olmadan arazi/otomatik geçiş/rota panellerini üretir. Kanıtlar `sonuclar/otomatik_demo`, `otomatik_bina_engeli`, `otomatik_park`, `otomatik_su_engeli` klasörlerindedir. Yalnızca birkaç örneğin görsel kontrolü yapılmıştır; segmentasyon için yerel piksel etiketli doğruluk ölçümü yapılmamıştır.

Eski `demo.py` ve `rota_goster.py`, verilen elle maskede en kısa yol karşılaştırmaları olarak korunmuştur. Bunlarda maske verilmezse açık ızgara kullanılır; otomatik analiz gösterimi için `otomatik_demo.py` kullanın.

## Veri setini indirme ve test

```powershell
.\.venv\Scripts\python.exe hazirla_veri.py
.\.venv\Scripts\python.exe degerlendir.py cnn --cikti sonuclar/yeni_test
.\.venv\Scripts\python.exe dogrula.py --cikti sonuclar/yeni_dogrulama
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

İndirme yaklaşık 95 MB'dır. Zenodo'nun yayımladığı MD5 değeri `f46e308c4d50d4bf32fedad2d3d62f3b` doğrulanır. Veri `EuroSAT_RGB/<sinif>/*.jpg` biçiminde açılır. İstenirse `EUROSAT_VERI` ortam değişkeni başka veri klasörüne yönlendirir. `bolme.json` bütün modeller için aynı 21.600 eğitim / 2.700 doğrulama / 2.700 test örneğini korur.

Test sonuçlarına göre model ayarı yapmayın; ayarları doğrulama bölmesinde seçin. Buradaki yeniden test mevcut raporların tekrarlanabilirlik kontrolüdür; yeni bir bağımsız test seti değildir.

57 test başarılıdır. EuroSAT’ta gerçek arayüz çizim/silme geri çağrıları, kesintisiz fırça, duvarda rota bulunamaması, silgiyle geçit açılması ve elle sonucun kaydı da sınanır. A* optimalitesi 150 ikili haritada, arazi maliyetli A* ise 40 haritada bağımsız NetworkX Dijkstra ile eşleşmiştir. Otomatik bina/su engeli, çimen geçişi, düşük skor, ek maskenin bina açamaması, köşe kesmeme ve kopuk haritada rota üretmeme sınanır. Gerçek görüntü kontrolleri, şehirde maskesiz rota ve bina reddi ile su fotoğrafındaki beş su noktasını içerir. Bunlar kapsamlı segmentasyon doğruluk testi değildir.

## Yeniden eğitim

```powershell
.\.venv\Scripts\python.exe egit.py cnn --epoch 100 --cihaz auto --cikti sonuclar/cnn_yeni
.\.venv\Scripts\python.exe egit.py sade --epoch 60 --cikti sonuclar/sade_yeni
.\.venv\Scripts\python.exe egit.py gelismis --epoch 200 --cikti sonuclar/gelismis_yeni
.\.venv\Scripts\python.exe egit.py oznitelik --epoch 60 --cikti sonuclar/oznitelik_yeni
.\.venv\Scripts\python.exe degerlendir.py cnn --model sonuclar/cnn_yeni/en_iyi_model.pt --cikti sonuclar/cnn_yeni/test
```

Yeni eğitimde varsayılanlar Adam, öğrenme oranı 0,001, batch 128, tohum 42 ve erken durdurma sabrı 10'dur. Kayıp CrossEntropyLoss'tur. En iyi ağırlık doğrulama kaybına göre seçilir. CNN için weight decay 0,0001 ve rastgele yatay/dikey çevirme ile 90 derece yönelim artırması kullanılır. Yeni koşullar `deney_ayarlari.json` dosyasına kaydedilir. Başlangıç deposundaki özgün çalıştırma komutları ve ortam sürümleri kaydedilmediği için tarihî eğitimlerin bütün koşulları kesin olarak bilinmez; aynı doğruluğun her eğitimde oluşacağı garanti edilmez.

`--cikti` mevcut sonuçların üzerine yazmamak için yeni klasör seçer. `--model` yeni eğitimin ağırlığını doğrudan değerlendirir. `grafik.py` başlangıç deney klasörlerindeki CSV'lerden karşılaştırma grafiklerini yeniden üretir.

## Dosyalar

| Dosya | Görev |
|---|---|
| `model.py`, `ozellik.py` | CNN/MLP mimarileri, normalizasyon, 332 öznitelik |
| `veri.py`, `bolme.json`, `hazirla_veri.py` | Veri indirme, sabit bölme, yükleme |
| `egit.py`, `grafik.py` | Eğitim, model kaydı ve eğitim grafikleri |
| `cikarim.py`, `tahmin.py` | Veri klasörü olmadan model yükleme ve tek görüntü tahmini |
| `degerlendir.py`, `dogrula.py` | Test raporu, CSV, matris ve veri denetimi |
| `rota.py`, `arazi_analizi.py`, `otomatik_demo.py`, `arayuz.py` | Maliyetli A*, otomatik segmentasyon, CLI ve masaüstü gösterimi |
| `sonuclar/` | Özgün eğitim kayıtları, ağırlıklar ve yeni doğrulama kanıtları |
| `tests/` | Optimalite ve çıkarım kontrolleri |

## Kaynak ve katkı

Başlangıç kodu ve dört eğitilmiş model: [scana1405/neural-network-eurosat](https://github.com/scana1405/neural-network-eurosat), temel commit `7728f647bac8807f529e5c0444729631c6146a34`. CNN bu sürümde zaten mevcuttu. Bu teslimde yeniden değerlendirme, tek görüntü tahmini, CPU/CUDA/MPS seçimi, veri indirme/doğrulama, deney metadata kaydı, A* rota, yerel arayüz, testler ve kullanım belgeleri eklendi. Başlangıç deposunda lisans dosyası yoktur; kodun lisansına ilişkin yeni bir varsayım yapılmamıştır.

- [EuroSAT resmî deposu](https://github.com/phelber/EuroSAT)
- [EuroSAT RGB veri kaydı ve lisansı](https://zenodo.org/records/7711810)
- Helber, Bischke, Dengel ve Borth (2019), *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, DOI: [10.1109/JSTARS.2019.2918242](https://doi.org/10.1109/JSTARS.2019.2918242).
- [PyTorch kurulum rehberi](https://pytorch.org/get-started/locally/)

Otomatik arazi modülü için [OpenEarthMap resmî kod/model sayfası](https://open-earth-map.org/code.html) ve WACV 2023 OpenEarthMap çalışması kullanılmıştır. Özgün ağırlık adı, indirme kimliği, SHA256 ve örnek defteri `agirliklar/openearthmap/` içindedir. Bu hazır model projeye entegre edilmiştir; bizim eğitimimiz olarak sunulmaz. Eksik ağırlık için `python hazirla_analiz_modeli.py` resmî indirmeyi ve özeti denetler.

Rastgele örnek havuzunda on sınıftan 20’şer görüntü vardır. Görüntüler başarıya göre seçilmemiştir; yanlış tahmin de görülebilir. Kaynak/test bölmesi ve her dosyanın SHA256 özeti `ornekler/eurosat_rastgele/kaynak.json` içindedir. Tam veri seti ve internet gerekmez.



## 64×64 EuroSAT engel analizi: v2

`eurosat_analizi.py`, mevcut CNN’in 8×8 CAM sınıf kanıtını kullanır. Su ve yoğun bitki örtüsü kuralları korunur. Sanayi/yerleşim sınıfı, tek başına pikseli engel saydırmaz: `yapi_ayirici.py` içindeki 31 yerel RGB/doku özniteliği kullanan ExtraTrees modelinin yapı kanıtı da gerekir. Yapı maskesi ayrıca bir piksel şişirilmez; dar yol ve avluları yanlış kapatma azaltılır. Su/bitki/belirsiz bölgelerde 1 piksel sınır payı sürer. Puanlar kalibre edilmiş olasılık değildir.

Yapı ayırıcı, dört görüntünün yapı/çatı ve açık yol/zemin **iç bölgelerindeki 1.017 etiketli piksel** üzerinde eğitildi. Referanslar Codex’in görsel incelemesiyle oluşturuldu; kullanıcı/uzman onayı yoktur. Belirsiz kenarlar 128 ile ölçüm dışıdır. Modelin 160 ağacı salt sayısal NPZ dizilerinde saklanır; pickle/joblib yüklenmez. SHA256 özeti yüklemede denetlenir.

```powershell
.\.venv\Scripts\python.exe egit_yapi.py
.\.venv\Scripts\python.exe karsilastir_yapi.py
.\.venv\Scripts\python.exe arayuz.py --eurosat-ornek Industrial_173.jpg
.\.venv\Scripts\python.exe eurosat_demo.py
```

## Sınırlı yapı/açık zemin ön doğrulaması

Eğitimde kullanılmayan **5 sanayi görüntüsündeki 1.108 işaretli iç piksel** üzerinde eski ve yeni tam engel maskeleri karşılaştırıldı. Bu görüntüler geliştirme/karşılaştırma sırasında kullanılan doğrulama setidir; bağımsız nihai test değildir. Komşu pikseller bağımsız örnek sayılmaz. Sonuçlar yalnızca bu kısmi, uzman onaysız referanslara aittir; tüm görüntü, tüm EuroSAT veya gerçek erişim doğruluğu olarak sunulamaz.

| Ölçüm | v1 | v2 |
|---|---:|---:|
| Yanlış kapatılan açık piksel | 481 | 95 |
| Kaçırılan yapı pikseli | 0 | 51 |
| İşaretli piksellerde doğruluk | %56,59 | %86,82 |
| Yapı/engel precision | %48,99 | %81,23 |
| Yapı/engel recall | %100,00 | %88,96 |
| F1 | %65,77 | %84,92 |
| IoU | %48,99 | %73,79 |

Yanlış kapatma azalırken bazı koyu/gri çatılar kaçırılır; özellikle Industrial_1430 zor örnektir. Bu başarısız örnek ve görüntü bazındaki tüm sonuçlar `sonuclar/sanayi_iyilestirme/` içinde bulunur. Industrial_173, kullanıcı geri bildirimi sonrası eğitim örneğidir; bu görüntünün iyileşmesi bağımsız test başarısı diye sunulmaz. Referans PNG’leri, seçilen bölgeler, eğitim/doğrulama ayrımı ve dosya özetleri `ornekler/yapi_referanslari/` içindedir.

57 yazılım testi ve 200 görüntüde maske/rota tutarlılığı kontrolü yapılmıştır. Bunlar engel tespiti doğruluğu değildir. Yeni ayırıcıyla birlikte mevcut projede 4 EuroSAT sınıflandırma deneyi, hazır OpenEarthMap ve küçük ExtraTrees yapı ayırıcı olmak üzere **6 model yaklaşımı** vardır; gelismis_60 ayrı bir mimari değildir.

## Gri çatı denemesi (v3, deneysel; varsayılan değil)

Teşhis: Industrial_1430'da kaçırılan 51 çatı pikselinin 49'unda CNN yapı kanıtı yüksek (~0,97), yapı ayırıcı puanı ise düşük (~0,33). Yani sorun birleştirmede değil, ayırıcının gri çatıyı gri asfalttan ayıramamasında. Altı aday denendi: birleştirme değişikliği, eşik kontrolü, yeni veri, yeni öznitelik ve bunların birleşimleri. En iyisi v3 oldu: 7 geniş ölçek/şekil özniteliği, aynı eğitim verisi. v3 teşhis setinde FP 95→67 ve FN 51→47 verdi. Ancak seçimden önce görülmemiş 17 görüntülük nihai testte tutarlı iyileşme göstermedi (12 yapı görüntüsünün 3'ünde daha iyi, 7'sinde daha kötü). **Bu yüzden uygulama v2 ile çalışır.** v3 `analiz_et(..., yapi_surumu='v3')` ile kullanılabilir. Nihai test referansları Claude'un geçici görsel etiketleridir (`ornekler/yapi_referanslari_v3/`). Bütün sayılar, aday tablosu ve hâlâ hata veren örnekler `sonuclar/yapi_v3/RAPOR.md` içindedir.

```powershell
.\.venv\Scripts\python.exe deney\teshis.py            # hata kaynağı ayrıştırma
.\.venv\Scripts\python.exe deney\adaylar.py teshis    # aday karşılaştırması (seçim)
.\.venv\Scripts\python.exe karsilastir_v3.py          # v2/v3 teşhis + nihai test, önce/sonra ve A–B rota görselleri
.\.venv\Scripts\python.exe -m pytest -q               # 63 test
```

## Bağımsız engel değerlendirmesi

Üç MLP ve CNN’in %63,07 / %74,67 / %93,93 / %97,15 sonuçları görüntü sınıflandırmasına aittir. Engel/rota doğruluğu olarak kullanılamaz. Bağımsız, kullanıcı/uzman onaylı ve tercihen tam piksel maskeleriyle yeni test hâlâ gereklidir.

`engel_degerlendir.py`, referans maskeleri verildiğinde doğruluk, precision, recall, F1 ve IoU ölçer. Tek kanallı 64×64 PNG’de **0 açık**, **255 engel**, **128 etiketsiz/belirsiz** demektir. 128 pikseller ölçüme katılmaz. Yanlış boyut, etiketsiz maske ve yinelenen görüntü reddedilir. JSON yolları referans dosyasına göre çözülür:

```json
[{"goruntu":"test_01.jpg","maske":"test_01_referans.png"}]
```

```powershell
.\.venv\Scripts\python.exe engel_degerlendir.py --referans referanslar/test.json --cikti sonuclar/engel_test.json
```

Yeni nihai test için `ornekler/yapi_referanslari/` içindeki 9 görüntüyü, `ornekler/yapi_referanslari_v3/` içindeki 25 görüntüyü (v3 deneyinin nihai testi artık kullanılmıştır) ve önceki CAM eşiklerini ayarlarken kullanılan sınıf başına ilk iki demo fotoğrafını kullanmayın. Tam referans yokken sistemin kırmızı boyadığı yerleri doğru etiket kabul ederek başarı hesaplamayın.

Kaynaklar: [Zhou ve ark., CAM, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Zhou_Learning_Deep_Features_CVPR_2016_paper.html), [scikit-learn ExtraTreesClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html). Bölgesel CNN kanıtı, piksel etiketi değildir. Yapı ayırıcı, referans işaretlemeleri ve geçiş birleştirmesi bu projenin deneysel katkısıdır.
