"""Resmî EuroSAT RGB arşivini indirir, sağlama toplamını doğrular ve açar."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile

URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
SAYILAR = {"AnnualCrop": 3000, "Forest": 3000, "HerbaceousVegetation": 3000,
           "Highway": 2500, "Industrial": 2500, "Pasture": 2000,
           "PermanentCrop": 2500, "Residential": 3000, "River": 2500, "SeaLake": 3000}


def hazirla(arsiv, hedef):
    if hedef.exists():
        if all(len(list((hedef / s).glob("*.jpg"))) == n for s, n in SAYILAR.items()):
            print(f"27.000 görüntü zaten mevcut: {hedef}")
            return
        raise ValueError(f"Hedef var ama eksik veya farklı. Başka bir --hedef seçin: {hedef}")
    arsiv.parent.mkdir(parents=True, exist_ok=True)
    if not arsiv.exists():
        print("EuroSAT RGB indiriliyor (yaklaşık 95 MB)...", flush=True)
        gecici = arsiv.with_suffix(arsiv.suffix + ".part")
        with urllib.request.urlopen(URL, timeout=90) as kaynak, gecici.open("wb") as cikti:
            while parca := kaynak.read(1024 * 1024):
                cikti.write(parca)
        gecici.replace(arsiv)
    with arsiv.open("rb") as f:
        ozet = hashlib.file_digest(f, "md5").hexdigest()
    if ozet != MD5:
        raise ValueError(f"Arşiv sağlama toplamı uyuşmuyor: {ozet}")
    with zipfile.ZipFile(arsiv) as z:
        kayitlar = []
        sayilar = dict.fromkeys(SAYILAR, 0)
        adlar = set()
        for bilgi in z.infolist():
            parcalar = Path(bilgi.filename).parts
            if len(parcalar) < 2 or parcalar[-2] not in SAYILAR or not parcalar[-1].endswith('.jpg'):
                continue
            sinif, ad = parcalar[-2:]
            if (sinif, ad) in adlar:
                raise ValueError("Arşivde yinelenen dosya adı var.")
            adlar.add((sinif, ad))
            sayilar[sinif] += 1
            kayitlar.append((bilgi, sinif, ad))
        if sayilar != SAYILAR:
            raise ValueError(f"Beklenen sınıf sayıları uyuşmuyor: {sayilar}")
        for bilgi, sinif, ad in kayitlar:
            klasor = hedef / sinif
            klasor.mkdir(parents=True, exist_ok=True)
            (klasor / ad).write_bytes(z.read(bilgi))
    print(f"MD5 doğrulandı. 27.000 görüntü hazır: {hedef}")


def main():
    kok = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arsiv", type=Path, default=kok / "veri_arsivi/EuroSAT_RGB.zip")
    p.add_argument("--hedef", type=Path, default=kok / "EuroSAT_RGB")
    a = p.parse_args()
    try:
        hazirla(a.arsiv.resolve(), a.hedef.resolve())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        p.exit(2, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
