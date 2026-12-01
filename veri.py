"""EuroSAT RGB verisini yükler ve %80 / %10 / %10 olarak böler."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

KOK = Path(__file__).resolve().parent
VERI_KLASORU = Path(os.environ.get("EUROSAT_VERI", str(KOK / "EuroSAT_RGB")))
BOLME_DOSYASI = KOK / "bolme.json"
TOHUM = 42
SINIFLAR = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
SINIF_ADLARI = dict(zip(SINIFLAR, (
    "Yıllık tarım", "Orman", "Otsu bitki örtüsü", "Karayolu", "Sanayi",
    "Mera", "Kalıcı tarım", "Yerleşim", "Nehir", "Deniz ve göl",
)))


def siniflari_bul():
    if not VERI_KLASORU.is_dir():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {VERI_KLASORU}. Önce python hazirla_veri.py çalıştırın."
        )
    bulunan = sorted(k.name for k in VERI_KLASORU.iterdir() if k.is_dir() and not k.name.startswith('.'))
    if bulunan != list(SINIFLAR):
        raise ValueError(f"Beklenen 10 sınıf klasörü bulunamadı: {bulunan}")
    return bulunan


def bolmeyi_hazirla():
    """Bölmeyi bir kez oluşturup bolme.json dosyasına kaydeder.

    Sonraki çalıştırmalarda aynı dosya okunur; böylece bütün modeller
    birebir aynı eğitim / doğrulama / test görüntüleriyle karşılaştırılır.
    """
    if BOLME_DOSYASI.exists():
        return json.loads(BOLME_DOSYASI.read_text())

    dosyalar, etiketler = [], []
    for sinif in siniflari_bul():
        for yol in sorted((VERI_KLASORU / sinif).glob("*.jpg")):
            dosyalar.append(f"{sinif}/{yol.name}")
            etiketler.append(sinif)

    # Önce %80 eğitim ayrılır, kalan %20 ikiye bölünür (stratified).
    egitim, kalan, _, kalan_etiket = train_test_split(
        dosyalar, etiketler, test_size=0.2, stratify=etiketler, random_state=TOHUM
    )
    dogrulama, test = train_test_split(
        kalan, test_size=0.5, stratify=kalan_etiket, random_state=TOHUM
    )

    bolme = {"egitim": egitim, "dogrulama": dogrulama, "test": test}
    BOLME_DOSYASI.write_text(json.dumps(bolme, indent=1))
    return bolme


def yukle(parca):
    """parca: 'egitim', 'dogrulama' veya 'test'.

    Dönüş: görüntüler (N, 3, 64, 64) uint8 ve etiketler (N,) int64.
    """
    siniflar = siniflari_bul()
    dosyalar = bolmeyi_hazirla()[parca]

    goruntuler = np.empty((len(dosyalar), 3, 64, 64), dtype=np.uint8)
    etiketler = np.empty(len(dosyalar), dtype=np.int64)
    for i, ad in enumerate(dosyalar):
        resim = np.asarray(Image.open(VERI_KLASORU / ad).convert("RGB"))
        goruntuler[i] = resim.transpose(2, 0, 1)
        etiketler[i] = siniflar.index(ad.split("/")[0])
    return goruntuler, etiketler


def kanal_istatistikleri(goruntuler):
    """Her renk kanalı için ortalama ve standart sapma (0-1 ölçeğinde).

    Yalnızca eğitim verisiyle çağrılmalıdır.
    """
    ortalama = goruntuler.mean(axis=(0, 2, 3), dtype=np.float64) / 255.0
    sapma = goruntuler.std(axis=(0, 2, 3), dtype=np.float64) / 255.0
    return ortalama.tolist(), sapma.tolist()
