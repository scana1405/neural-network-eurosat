"""13 bantlı Sentinel-2 EuroSAT (.tif) veri yükleyici ve normalizasyon yardımcıları.

Mevcut projedeki bolme.json dosyasını birebir kullanır (21.600 eğitim /
2.700 doğrulama / 2.700 test). Normalizasyon istatistikleri yalnızca
eğitim bölmesinden hesaplanır.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import tifffile

KOK = Path(__file__).resolve().parent.parent
BOLME_DOSYASI = KOK / "bolme.json"
MS_VERI_KLASORU = KOK / "archive" / "EuroSATallBands"
RGB_VERI_KLASORU = KOK / "archive" / "EuroSAT"
ONBELLEK_KLASORU = KOK / "sonuclar" / "multispektral" / "onbellek"
TOHUM = 42

SINIFLAR = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
SINIF_ADLARI = {
    "AnnualCrop": "Yıllık Tarım",
    "Forest": "Orman",
    "HerbaceousVegetation": "Otsu Bitki Örtüsü",
    "Highway": "Karayolu",
    "Industrial": "Sanayi",
    "Pasture": "Mera",
    "PermanentCrop": "Kalıcı Tarım",
    "Residential": "Yerleşim",
    "River": "Nehir",
    "SeaLake": "Deniz / Göl",
}

# EuroSATallBands .tif dosyalarındaki doğrulanmış Sentinel-2 bant sırası
BANTLAR = (
    {"indeks": 0,  "kod": "B01", "nm": "443 nm",  "ad": "Kıyı / Aerosol"},
    {"indeks": 1,  "kod": "B02", "nm": "490 nm",  "ad": "Mavi (Blue)"},
    {"indeks": 2,  "kod": "B03", "nm": "560 nm",  "ad": "Yeşil (Green)"},
    {"indeks": 3,  "kod": "B04", "nm": "665 nm",  "ad": "Kırmızı (Red)"},
    {"indeks": 4,  "kod": "B05", "nm": "705 nm",  "ad": "Red Edge 1"},
    {"indeks": 5,  "kod": "B06", "nm": "740 nm",  "ad": "Red Edge 2"},
    {"indeks": 6,  "kod": "B07", "nm": "783 nm",  "ad": "Red Edge 3"},
    {"indeks": 7,  "kod": "B08", "nm": "842 nm",  "ad": "Yakın Kızılötesi (NIR)"},
    {"indeks": 8,  "kod": "B09", "nm": "945 nm",  "ad": "Su Buharı"},
    {"indeks": 9,  "kod": "B10", "nm": "1375 nm", "ad": "Sirüs (SWIR)"},
    {"indeks": 10, "kod": "B11", "nm": "1610 nm", "ad": "SWIR 1"},
    {"indeks": 11, "kod": "B12", "nm": "2190 nm", "ad": "SWIR 2"},
    {"indeks": 12, "kod": "B8A", "nm": "865 nm",  "ad": "Dar NIR (Red Edge 4)"},
)

RGB_INDEKSLERI = (3, 2, 1)  # B04 (R), B03 (G), B02 (B)
NIR_RG_INDEKSLERI = (7, 3, 2)  # Sahte renkli kızılötesi görünüm: B08 (NIR), B04 (R), B03 (G)


def bolme_oku():
    if not BOLME_DOSYASI.is_file():
        raise FileNotFoundError(f"Bölme dosyası bulunamadı: {BOLME_DOSYASI}")
    return json.loads(BOLME_DOSYASI.read_text(encoding="utf-8"))


def _tek_tif_oku(yol):
    # (64, 64, 13) uint16 -> (13, 64, 64) uint16
    arr = tifffile.imread(yol)
    if arr.shape != (64, 64, 13):
        raise ValueError(f"Beklenmeyen görüntü boyutu ({yol}): {arr.shape}")
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def yukle_ms(parca, onbellek_kullan=True):
    """Belirtilen bölmenin ('egitim', 'dogrulama', 'test') 13 bantlı verisini yükler.

    Dönüş:
        goruntuler: (N, 13, 64, 64) uint16
        etiketler:  (N,) int64
        dosyalar:   list[str]
    """
    if parca not in ("egitim", "dogrulama", "test"):
        raise ValueError(f"Geçersiz bölme: {parca}")
    bolme = bolme_oku()
    dosyalar = bolme[parca]
    sinif_indeks = {ad: i for i, ad in enumerate(SINIFLAR)}
    etiketler = np.array([sinif_indeks[d.split("/")[0]] for d in dosyalar], dtype=np.int64)

    ONBELLEK_KLASORU.mkdir(parents=True, exist_ok=True)
    cache_yolu = ONBELLEK_KLASORU / f"{parca}_13bant.npy"
    if onbellek_kullan and cache_yolu.is_file():
        goruntuler = np.load(cache_yolu, mmap_mode=None)
        if goruntuler.shape == (len(dosyalar), 13, 64, 64) and goruntuler.dtype == np.uint16:
            return goruntuler, etiketler, dosyalar

    if not MS_VERI_KLASORU.is_dir():
        raise FileNotFoundError(f"13 bantlı EuroSAT klasörü bulunamadı: {MS_VERI_KLASORU}")

    yollar = [MS_VERI_KLASORU / d.replace(".jpg", ".tif") for d in dosyalar]
    goruntuler = np.empty((len(yollar), 13, 64, 64), dtype=np.uint16)
    with ThreadPoolExecutor(max_workers=8) as havuz:
        for i, arr in enumerate(havuz.map(_tek_tif_oku, yollar)):
            goruntuler[i] = arr

    if onbellek_kullan:
        gecici = cache_yolu.with_suffix(".tmp.npy")
        np.save(gecici, goruntuler)
        gecici.replace(cache_yolu)

    return goruntuler, etiketler, dosyalar


def kanal_istatistikleri_ms(egitim_goruntuler, bant_indeksleri=None):
    """Yalnızca eğitim verisinden her bant için ortalama ve standart sapma hesaplar."""
    secili = egitim_goruntuler if bant_indeksleri is None else egitim_goruntuler[:, list(bant_indeksleri)]
    n = secili.shape[0]
    c = secili.shape[1]
    toplam = np.zeros(c, dtype=np.float64)
    kare_toplam = np.zeros(c, dtype=np.float64)
    piksel_sayisi = n * 64 * 64
    for bas in range(0, n, 1024):
        parca = secili[bas:bas + 1024].astype(np.float64)
        toplam += parca.sum(axis=(0, 2, 3))
        kare_toplam += (parca * parca).sum(axis=(0, 2, 3))
    ortalama = toplam / piksel_sayisi
    varyans = np.maximum(kare_toplam / piksel_sayisi - ortalama * ortalama, 1e-8)
    sapma = np.sqrt(varyans)
    return ortalama.tolist(), sapma.tolist()


def gorsel_hazirla(ms_goruntu, bantlar=RGB_INDEKSLERI):
    """(13, 64, 64) uint16 multispektral görüntüden görselleştirme için [0, 1] RGB üretir."""
    secili = ms_goruntu[list(bantlar)].astype(np.float32).transpose(1, 2, 0)
    # 2. ve 98. yüzdelik ile kontrast germe (uydu görüntüsü standart görselleştirme)
    alt = np.percentile(secili, 2, axis=(0, 1), keepdims=True)
    ust = np.percentile(secili, 98, axis=(0, 1), keepdims=True)
    norm = (secili - alt) / np.maximum(ust - alt, 1.0)
    return np.clip(norm, 0.0, 1.0)
